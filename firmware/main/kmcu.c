/* ================================================================
 * kmcu.c - KMCU 权重格式读取 + 标量 Transformer decode 前向
 *
 * 两条权重路径：
 *   A) 慢路径：直接从 q4 原图逐元素反量化（保留为正确性基准）
 *   B) 快路径：装载时把 q4 展开为 int8 + 独立 fp16 scale 数组（默认使用）
 * 全程 fp32 累加；快路径不引入新的量化近似（q/d 完全来自原 q4 数据）。
 *
 * 与 tools/ref_forward.py 使用同一份量化权重，二者差异应仅来自浮点累加顺序。
 * ================================================================ */
#include "kmcu.h"

/* ---- GEMV 计时钩子（仅测量构建开启：-DKM_BENCH） ---- */
#ifdef KM_BENCH
#include "esp_cpu.h"
uint64_t g_km_gemv_cycles = 0;
#define KM_BENCH_T0()  uint32_t _bench_t0 = (uint32_t)esp_cpu_get_cycle_count()
#define KM_BENCH_ADD() do { g_km_gemv_cycles += (uint32_t)((uint32_t)esp_cpu_get_cycle_count() - _bench_t0); } while (0)
#else
#define KM_BENCH_T0()
#define KM_BENCH_ADD()
#endif

/* ---- CE 探针（-DKM_CE_PROBE）：对 lm_head 全词表在线 logsumexp ---- */
#ifdef KM_CE_PROBE
int   g_ce_enable = 0;
int   g_ce_target = 0;
float g_ce_target_logit = 0.0f;
float g_ce_max = -1e30f;
float g_ce_lse = 0.0f;
#define KM_CE_ACC(acc, vid) do {                                  \
    float _a = (acc);                                             \
    if (g_ce_enable) {                                            \
        if (_a > g_ce_max) {                                      \
            g_ce_lse = g_ce_lse * expf(g_ce_max - _a) + 1.0f;     \
            g_ce_max = _a;                                        \
        } else {                                                  \
            g_ce_lse += expf(_a - g_ce_max);                      \
        }                                                         \
        if ((int)(vid) == g_ce_target) g_ce_target_logit = _a;    \
    } } while (0)
#else
#define KM_CE_ACC(acc, vid) do { } while (0)
#endif

#include <math.h>

#if defined(KM_PIE_GEMV)
/* 来自 pie_dotprod.S（Apache-2.0，Espressif esp-dl 移植）：int8 权重 × int16 激活 -> int32 */
extern int32_t pie_dotprod_s8s16(const int8_t *w, const int16_t *x, int shift, int n);

/* 32 元素的内联版（省掉每块一次函数调用；与上面同一条指令序列）。
 * 汇编写法要求地址/移位量落在固定寄存器上，所以用寄存器变量钉住 a0/a1/a2。 */
static inline int32_t pie_dot32_inline(const int8_t *w, const int16_t *x)
{
    register const int8_t *pa0 asm("a0") = w;
    register const int16_t *pa1 asm("a1") = x;
    register int32_t zero asm("a2") = 0;
    int32_t r;
    __asm__ volatile(
        "esp.zero.xacc\n\t"
        "esp.vldext.s8.ip q0, q1, a0, 16\n\t"
        "esp.vld.128.ip q2, a1, 16\n\t"
        "esp.vld.128.ip q3, a1, 16\n\t"
        "esp.vmulas.s16.xacc q0, q2\n\t"
        "esp.vmulas.s16.xacc q1, q3\n\t"
        "esp.vldext.s8.ip q0, q1, a0, 16\n\t"
        "esp.vld.128.ip q2, a1, 16\n\t"
        "esp.vld.128.ip q3, a1, 16\n\t"
        "esp.vmulas.s16.xacc q0, q2\n\t"
        "esp.vmulas.s16.xacc q1, q3\n\t"
        "esp.srs.s.xacc %0, a2\n\t"
        : "=r"(r) : "r"(pa0), "r"(pa1), "r"(zero) : "memory");
    return r;
}
#endif
#include <stdio.h>
#include <string.h>
#include <stdbool.h>

/* PIE（xespv）定点内核，见 pie_dotprod.S */
extern float pie_gemv_row(const int8_t *q, const int16_t *x, const int16_t *d, int nblk, int shift);

/* ---------------- 重复惩罚（repetition penalty） ----------------
 * 可选开关，默认关闭。对已出现在上下文中的 token 打压 logit，抑制
 * 「big, strong lion / the cat and the little cat」类重复。
 * 语义与 tools/ref_forward.py 的 generate(rep_penalty=...) 严格一致：
 *   正 logit 除以系数，负 logit 乘以系数（HuggingFace repetition_penalty 口径）。
 * 单线程嵌入式固件：用静态 seen 位图，st->pos==0（新会话首步）时自动清零。
 * ---------------------------------------------------------------- */
#define REP_PENALTY 0          /* 0=关；非 0 开启 */
#if REP_PENALTY
#define REP_PENALTY_COEF 1.2f
#define KM_REP_VOCAB_MAX 32768
static uint8_t s_rep_seen[KM_REP_VOCAB_MAX >> 3];

static void rep_clear(void) { memset(s_rep_seen, 0, sizeof(s_rep_seen)); }
static void rep_mark(int tok) {
    if (tok >= 0 && tok < KM_REP_VOCAB_MAX)
        s_rep_seen[tok >> 3] |= (uint8_t)(1u << (tok & 7));
}
static float rep_apply(float acc, int v) {
    if (v < 0 || v >= KM_REP_VOCAB_MAX) return acc;
    if (s_rep_seen[v >> 3] & (uint8_t)(1u << (v & 7)))
        return acc >= 0.0f ? acc / REP_PENALTY_COEF : acc * REP_PENALTY_COEF;
    return acc;
}
#endif

/* ---------------- 基础工具 ---------------- */

float km_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t man  = (uint32_t)h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            int e = 0;
            while (!(man & 0x400u)) { man <<= 1; e++; }
            man &= 0x3FFu;
            f = (sign << 31) | ((uint32_t)(127 - 14 - e) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint32_t rd_u32(const uint8_t *p, size_t off) {
    uint32_t v;
    memcpy(&v, p + off, 4);
    return v;
}
static inline float rd_f32(const uint8_t *p, size_t off) {
    float v;
    memcpy(&v, p + off, 4);
    return v;
}
static inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

/* 行对齐到 32：q4 权重每行补齐成整数个 32 元素块 */
#define KM_ALIGN32(v) (((v) + 31u) & ~31u)
#define KM_NBLK(cols) (KM_ALIGN32(cols) / 32u)

/* ---------------- 打开模型 ---------------- */

int km_open(km_model_t *m, const uint8_t *base, km_err_t *err) {
    if (!m || !base) return -1;
    if (memcmp(base, KM_MAGIC, 4) != 0) {
        if (err) snprintf(err->buf, sizeof(err->buf), "bad magic (expect KMCU)");
        return -1;
    }
    km_arch_t *a = &m->arch;
    a->version      = rd_u32(base, 4);
    a->n_layers     = rd_u32(base, 8);
    a->dim          = rd_u32(base, 12);
    a->n_heads      = rd_u32(base, 16);
    a->n_kv_heads   = rd_u32(base, 20);
    a->head_dim     = rd_u32(base, 24);
    a->ffn_dim      = rd_u32(base, 28);
    a->vocab_size   = rd_u32(base, 32);
    a->max_seq      = rd_u32(base, 36);
    a->bos_id       = rd_u32(base, 40);
    a->eos_id       = rd_u32(base, 44);
    a->tied_embed   = rd_u32(base, 48);
    a->n_tensors    = rd_u32(base, 52);
    a->dir_offset   = rd_u32(base, 56);
    a->data_offset  = rd_u32(base, 60);
    a->rope_theta   = rd_f32(base, 64);
    a->norm_eps     = rd_f32(base, 68);
    a->total_params = rd_u32(base, 72);
    a->n_expert     = rd_u32(base, 76);
    a->top_k        = rd_u32(base, 80);
    a->ple_dim      = rd_u32(base, 84);
    a->ple_gamma    = rd_f32(base, 88);
    a->n_cls        = rd_u32(base, 92);

    if (a->version != 1) {
        if (err) snprintf(err->buf, sizeof(err->buf), "bad version %u",
                          (unsigned)a->version);
        return -1;
    }
    if (a->n_heads == 0 || a->n_kv_heads == 0 || a->head_dim == 0 ||
        a->n_heads % a->n_kv_heads != 0) {
        if (err) snprintf(err->buf, sizeof(err->buf), "bad head config %u/%u/%u",
                          (unsigned)a->n_heads, (unsigned)a->n_kv_heads,
                          (unsigned)a->head_dim);
        return -1;
    }

    m->base = base;
    for (uint32_t i = 0; i < a->n_tensors; i++) {
        size_t b = a->dir_offset + (size_t)i * KM_DIR_ENTRY_BYTES;
        km_tensor_t *t = &m->tensors[i];
        memcpy(t->name, base + b, 24);
        t->name[24] = '\0';
        t->dtype   = base[b + 24];
        t->n_rows  = rd_u32(base, b + 28);
        t->n_cols  = rd_u32(base, b + 32);
        t->offset  = rd_u32(base, b + 36);
        t->nbytes  = rd_u32(base, b + 40);
    }
    return 0;
}

int km_find(const km_model_t *m, const char *name) {
    for (uint32_t i = 0; i < m->arch.n_tensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0) return (int)i;
    }
    return -1;
}

/* ---------------- 快路径：打包权重零拷贝（P4 内存方案） ----------------
 * 与原版 Kestrel 不同：不再把 q4 展开为 int8（展开后约为镜像 2 倍，64M 模型
 * 会到 68MB，超出 32MB PSRAM）。q4/q3/q2 权重保持打包，km_ft_t.pk 直接指向
 * PSRAM 镜像，GEMV/行读取时按块现场反量化。速度换内存，符合 1 token/s 目标。
 * 只有 f32 的 norm 张量复制进 arena（~0.1MB）。 */

size_t km_fast_bytes(const km_model_t *m) {
    size_t off = 0;
    for (uint32_t i = 0; i < m->arch.n_tensors; i++) {
        const km_tensor_t *t = &m->tensors[i];
        if (t->dtype == KM_DT_Q4 || t->dtype == KM_DT_Q3 || t->dtype == KM_DT_Q2)
            continue;                       /* 零拷贝，不占 arena */
        if (t->dtype == KM_DT_TERNARY)
            continue;                       /* 三值查表留在 flash */
        off = align_up(off, 64);
        off += align_up((size_t)t->n_rows * t->n_cols * 4, 64);
    }
    return off;
}

/* m->base 直读的默认读取器 */
typedef struct { const uint8_t *base; } km_mem_ctx_t;
static int km_mem_read(void *ctx, uint32_t off, void *dst, uint32_t len) {
    memcpy(dst, ((km_mem_ctx_t *)ctx)->base + off, len);
    return 0;
}

void km_fast_build_ex(const km_model_t *m, km_fast_t *f,
                      uint8_t *arena, size_t cap,
                      km_read_fn read_fn, void *ctx,
                      uint8_t *stage, size_t stage_cap) {
    (void)read_fn; (void)ctx; (void)stage; (void)stage_cap;
    size_t off = 0;
    for (uint32_t i = 0; i < m->arch.n_tensors; i++) {
        const km_tensor_t *t = &m->tensors[i];
        f->t[i].q = NULL;
        f->t[i].d = NULL;
        f->t[i].d_scale = 1.0f;
        f->t[i].f32 = NULL;
        f->t[i].n = 0;
        f->t[i].is_q4 = 0;
        f->t[i].pk = NULL;
        f->t[i].pk_bits = 0;

        if (t->dtype == KM_DT_Q4 || t->dtype == KM_DT_Q3 || t->dtype == KM_DT_Q2) {
            f->t[i].pk = m->base + t->offset;
            f->t[i].pk_bits = (t->dtype == KM_DT_Q4) ? 4u
                            : (t->dtype == KM_DT_Q3) ? 3u : 2u;
            f->t[i].n = t->n_rows * t->n_cols;
            continue;
        }
        if (t->dtype == KM_DT_TERNARY)
            continue;

        uint32_t n = t->n_rows * t->n_cols;
        off = align_up(off, 64);
        if (off + align_up((size_t)n * 4, 64) > cap) return;
        float *dst = (float *)(arena + off);
        off += align_up((size_t)n * 4, 64);
        memcpy(dst, m->base + t->offset, (size_t)n * 4);
        f->t[i].f32 = dst;
        f->t[i].n = n;
    }
}

void km_fast_build(const km_model_t *m, km_fast_t *f, uint8_t *arena, size_t cap) {
    static uint8_t stage[4096];
    km_fast_build_ex(m, f, arena, cap, NULL, NULL, stage, sizeof(stage));
}

/* ---------------- 算子 ---------------- */

/* ---- 打包权重（q4_0/q3_0/q2_0）现场反量化 ----
 * 布局（小端，按 32 个权重一块，行对齐）：
 *   q4: 18B = fp16 scale + 16B nibbles（低半字节=偶数位，高半字节=奇数位），w=(q-8)*d
 *   q3: 14B = fp16 scale + 12B，每 8 个权重 3 字节（LSB-first），w=(q-4)*d
 *   q2: 10B = fp16 scale +  8B，每 4 个权重 1 字节（LSB-first），w=(q-2)*d */
static inline int pk_payload(uint32_t bits) {
    return bits == 4 ? 18 : (bits == 3 ? 14 : 10);
}
static inline float pk_scale(const uint8_t *blk) {
    return km_f16_to_f32((uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)));
}
static inline int pk_w(const uint8_t *body, uint32_t bits, int j) {
    if (bits == 4) {
        uint8_t b = body[j >> 1];
        return ((j & 1) ? (b >> 4) : (b & 0x0F)) - 8;
    }
    if (bits == 3) {
        const uint8_t *c = body + (j >> 3) * 3;
        uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
        return (int)((v >> (3 * (j & 7))) & 7u) - 4;
    }
    uint8_t b = body[j >> 2];
    return (int)((b >> (2 * (j & 3))) & 3u) - 2;
}

/* 取打包张量第 row 行的 n_cols 个元素，现场反量化为 fp32。 */
static void pk_row_get(const km_ft_t *ft, int n_cols, int row, float *out) {
    const uint32_t bits = ft->pk_bits;
    const int payload = pk_payload(bits);
    const int nblk = (n_cols + 31) >> 5;
    const uint8_t *rp = ft->pk + (size_t)row * (size_t)nblk * (size_t)payload;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *blk = rp + (size_t)b * (size_t)payload;
        const float d = pk_scale(blk);
        const uint8_t *body = blk + 2;
        const int base = b << 5;
        int cnt = n_cols - base;
        if (cnt > 32) cnt = 32;
        for (int j = 0; j < cnt; j++)
            out[base + j] = (float)pk_w(body, bits, j) * d;
        for (int j = cnt; j < 32; j++)
            out[base + j] = 0.0f;
    }
}

/* 一块 32 权重的整数点积（权重解包成 int8，激活量化为 int16）。 */
static int pk_blk_dot(const uint8_t *body, uint32_t bits, const int16_t *x) {
    int32_t s = 0;
    if (bits == 4) {
        for (int j = 0; j < 16; j++) {
            uint8_t b = body[j];
            s += (int)((b & 0x0F) - 8) * x[2 * j];
            s += (int)((b >> 4) - 8) * x[2 * j + 1];
        }
    } else if (bits == 3) {
        for (int g = 0; g < 4; g++) {
            const uint8_t *c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            for (int j = 0; j < 8; j++)
                s += ((int)((v >> (3 * j)) & 7u) - 4) * x[g * 8 + j];
        }
    } else {
        for (int j = 0; j < 8; j++) {
            uint8_t b = body[j];
            s += ((int)(b & 3u) - 2) * x[4 * j];
            s += ((int)((b >> 2) & 3u) - 2) * x[4 * j + 1];
            s += ((int)((b >> 4) & 3u) - 2) * x[4 * j + 2];
            s += ((int)((b >> 6) & 3u) - 2) * x[4 * j + 3];
        }
    }
    return s;
}

/* 无符号量化权重（0..levels-1）的整数点积：Σ q_j * x_j（不含 offset）。 */
static inline int pk_levels(uint32_t bits) {
    return bits == 4 ? 8 : (bits == 3 ? 4 : 2);
}
/* 12 位查找表：一次出 4 个 3-bit 权重（写成 1 个 uint32）。
 * 在 boot 期由 km_lut_init() 填好，避免双核同时懒初始化读到半成品。 */
static uint32_t s_lut12[4096];
static volatile int s_lut12_ready;

void km_lut_init(void)
{
    if (s_lut12_ready) return;
    for (int i = 0; i < 4096; i++)
        s_lut12[i] = (uint32_t)((i & 7u) | (((i >> 3) & 7u) << 8) |
                                (((i >> 6) & 7u) << 16) | (((i >> 9) & 7u) << 24));
    s_lut12_ready = 1;
}

static inline int32_t pk_blk_raw(const uint8_t *body, uint32_t bits, const int16_t *__restrict x, int slot) {
#if defined(KM_PIE_GEMV)
    if (bits == 3) {
        if (!s_lut12_ready) km_lut_init();
        /* 解包成 int8（每 3 字节 = 2 次查表）后交给 PIE 做 32 元素点积 */
        /* 每核一个解包缓冲：调用方与双核 worker 可能在不同核上并发调用。 */
        static int8_t qbuf_all[2][32] __attribute__((aligned(16)));
        int8_t *qbuf = qbuf_all[slot & 1];
#if !defined(KM_PIE_NOUNPACK)
        for (int g = 0; g < 4; g++) {
            const uint8_t *c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            uint32_t *o = (uint32_t *)(qbuf + g * 8);
            o[0] = s_lut12[v & 0xFFFu];
            o[1] = s_lut12[(v >> 12) & 0xFFFu];
        }
#endif
        return pie_dot32_inline(qbuf, x);
    }
#endif
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (bits == 4) {
        /* 16 bytes -> 32 nibbles in four independent accumulators. */
        for (int j = 0; j < 8; j++) {
            uint8_t b0 = body[2 * j];
            uint8_t b1 = body[2 * j + 1];
            a0 += (int)(b0 & 0x0F) * x[4 * j];
            a1 += (int)(b0 >> 4)   * x[4 * j + 1];
            a2 += (int)(b1 & 0x0F) * x[4 * j + 2];
            a3 += (int)(b1 >> 4)   * x[4 * j + 3];
        }
    } else if (bits == 3) {
        /* 12 bytes -> 32 3-bit fields, four independent accumulators. */
        for (int g = 0; g < 4; g++) {
            const uint8_t *__restrict c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            const int16_t *__restrict xg = x + g * 8;
            a0 += (int)(v & 7u) * xg[0];
            a1 += (int)((v >> 3) & 7u) * xg[1];
            a2 += (int)((v >> 6) & 7u) * xg[2];
            a3 += (int)((v >> 9) & 7u) * xg[3];
            a0 += (int)((v >> 12) & 7u) * xg[4];
            a1 += (int)((v >> 15) & 7u) * xg[5];
            a2 += (int)((v >> 18) & 7u) * xg[6];
            a3 += (int)((v >> 21) & 7u) * xg[7];
        }
    } else {
        /* 8 bytes -> 32 2-bit fields. */
        for (int j = 0; j < 8; j++) {
            uint8_t b = body[j];
            const int16_t *__restrict xb = x + 4 * j;
            a0 += (int)(b & 3u) * xb[0];
            a1 += (int)((b >> 2) & 3u) * xb[1];
            a2 += (int)((b >> 4) & 3u) * xb[2];
            a3 += (int)((b >> 6) & 3u) * xb[3];
        }
    }
    return (a0 + a1) + (a2 + a3);
}

/* 已量化激活 + 预计算块和的单行点积（输出头热路径）。 */
static float pk_dot_row_pre(const km_ft_t *ft, int n_cols, int row,
                            const int16_t *xq, const int32_t *bsum, float sx) {
    KM_BENCH_T0();  /* pk_dot_row_pre_instrumented */
    const uint32_t bits = ft->pk_bits;
    const int payload = pk_payload(bits);
    const int nblk = (n_cols + 31) >> 5;
    const int levels = pk_levels(bits);
    const uint8_t *rp = ft->pk + (size_t)row * (size_t)nblk * (size_t)payload;
    float acc0 = 0.0f, acc1 = 0.0f;
    int b = 0;
    for (; b + 1 < nblk; b += 2) {
        const uint8_t *blk0 = rp + (size_t)b * (size_t)payload;
        const uint8_t *blk1 = blk0 + payload;
        float d0 = pk_scale(blk0);
        float d1 = pk_scale(blk1);
        acc0 += d0 * (float)(pk_blk_raw(blk0 + 2, bits, xq + (b << 5), 0) - levels * bsum[b]);
        acc1 += d1 * (float)(pk_blk_raw(blk1 + 2, bits, xq + ((b + 1) << 5), 0) - levels * bsum[b + 1]);
    }
    if (b < nblk) {
        const uint8_t *blk = rp + (size_t)b * (size_t)payload;
        acc0 += pk_scale(blk) * (float)(pk_blk_raw(blk + 2, bits, xq + (b << 5), 0) - levels * bsum[b]);
    }
    KM_BENCH_ADD();
    return (acc0 + acc1) / sx;
}
/* 把打包权重第 row 行与 x 做点积（x 按全局 int16 量化，避免每权重浮点运算）。 */
static void pk_quant_x(const float *x, int n, int16_t *xq, float *sx_out) {
    float xmax = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > xmax) xmax = a;
    }
    float sx = (xmax > 1e-12f) ? (32767.0f / xmax) : 1.0f;
    for (int i = 0; i < n; i++) xq[i] = (int16_t)lrintf(x[i] * sx);
    *sx_out = sx;
}

/* Slow baseline path: packed weights, per-weight float dequantization.
 * This reproduces the pre-int16 build used for the 5,622 ms/token baseline. */
#ifdef KM_SLOW_BASELINE
static float pk_dot_row_float(const km_ft_t *ft, int n_cols, int row, const float *x) {
    KM_BENCH_T0();
    const uint32_t bits = ft->pk_bits;
    const int payload = pk_payload(bits);
    const int nblk = (n_cols + 31) >> 5;
    const uint8_t *rp = ft->pk + (size_t)row * (size_t)nblk * (size_t)payload;
    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *blk = rp + (size_t)b * (size_t)payload;
        float d = pk_scale(blk);
        const uint8_t *body = blk + 2;
        const int base = b << 5;
        int cnt = n_cols - base;
        if (cnt > 32) cnt = 32;
        float s = 0.0f;
        for (int j = 0; j < cnt; j++)
            s += (float)pk_w(body, bits, j) * x[base + j];
        acc += d * s;
    }
    KM_BENCH_ADD();
    return acc;
}
#endif

static void pk_rows_full(const km_ft_t *ft, int nblk, int payload, uint32_t bits,
                         int levels, const int16_t *xq, const int32_t *bsum,
                         float sx, int r0, int r1, float *y, int slot);
#if defined(KM_PIE_PIPELINE)
static void pk_rows_pie(const km_ft_t *ft, int nblk, int payload, int levels,
                        const int16_t *xq, const int32_t *bsum, float sx,
                        int r0, int r1, float *y, int slot);
#endif

static void pk_rows_dispatch(const km_ft_t *ft, int nblk, int payload, uint32_t bits,
                            int levels, const int16_t *xq, const int32_t *bsum,
                            float sx, int r0, int r1, float *y, int slot)
{
#if defined(KM_PIE_PIPELINE)
    if (bits == 3 && esp_cpu_get_core_id() == 1) {
        pk_rows_pie(ft, nblk, payload, levels, xq, bsum, sx, r0, r1, y, slot);
        return;
    }
#endif
    pk_rows_full(ft, nblk, payload, bits, levels, xq, bsum, sx, r0, r1, y, slot);
}

/* y[r] = dot(W[r,:], x)，W 为打包权重（整数点积，fp32 收尾）。 */
/* ---------------- 软件流水（只在 core1 启用） ----------------
 * PIE 的 xacc 是每核一个：core1 上只有调用方，独占累加器；
 * core0 上还有双核 worker，两者会被抢占交错，所以 core0 走非流水路径。 */
#if defined(KM_PIE_PIPELINE)
static inline void pie_dot_start(const int8_t *w, const int16_t *x)
{
    register const int8_t *pa0 asm("a0") = w;
    register const int16_t *pa1 asm("a1") = x;
    __asm__ volatile(
        "esp.zero.xacc\n\t"
        "esp.vldext.s8.ip q0, q1, a0, 16\n\t"
        "esp.vld.128.ip q2, a1, 16\n\t"
        "esp.vld.128.ip q3, a1, 16\n\t"
        "esp.vmulas.s16.xacc q0, q2\n\t"
        "esp.vmulas.s16.xacc q1, q3\n\t"
        "esp.vldext.s8.ip q0, q1, a0, 16\n\t"
        "esp.vld.128.ip q2, a1, 16\n\t"
        "esp.vld.128.ip q3, a1, 16\n\t"
        "esp.vmulas.s16.xacc q0, q2\n\t"
        "esp.vmulas.s16.xacc q1, q3\n\t"
        : "+r"(pa0), "+r"(pa1) : : "memory");
}

static inline int32_t pie_dot_finish(void)
{
    register int32_t r asm("a3");
    register int32_t zero asm("a2") = 0;
    __asm__ volatile("esp.srs.s.xacc a3, a2\n\t" : : "r"(zero) : "a3", "memory");
    return r;
}

static inline void pk_unpack_3bit(const uint8_t *body, int8_t *dst)
{
    for (int g = 0; g < 4; g++) {
        const uint8_t *c = body + g * 3;
        uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
        uint32_t *o = (uint32_t *)(dst + g * 8);
        o[0] = s_lut12[v & 0xFFFu];
        o[1] = s_lut12[(v >> 12) & 0xFFFu];
    }
}

static void pk_rows_pie(const km_ft_t *ft, int nblk, int payload, int levels,
                        const int16_t *xq, const int32_t *bsum, float sx,
                        int r0, int r1, float *y, int slot)
{
    static int8_t bufs[2][2][32] __attribute__((aligned(16)));
    int8_t *buf0 = bufs[slot & 1][0];
    int8_t *buf1 = bufs[slot & 1][1];

    for (int r = r0; r < r1; r++) {
        const uint8_t *rp = ft->pk + (size_t)r * (size_t)nblk * (size_t)payload;
        float acc = 0.0f;
        int prev = 0;
        pk_unpack_3bit(rp + 2, buf0);
        pie_dot_start(buf0, xq);
        for (int b = 1; b < nblk; b++) {
            int8_t *nb = (b & 1) ? buf1 : buf0;
            pk_unpack_3bit(rp + (size_t)b * payload + 2, nb);
            int32_t raw = pie_dot_finish();
            const uint8_t *pb = rp + (size_t)prev * payload;
            acc += pk_scale(pb) * (float)(raw - levels * bsum[prev]);
            pie_dot_start(nb, xq + (b << 5));
            prev = b;
        }
        int32_t raw = pie_dot_finish();
        const uint8_t *pb = rp + (size_t)prev * payload;
        acc += pk_scale(pb) * (float)(raw - levels * bsum[prev]);
        y[r] = acc / sx;
    }
}
#endif

/* 打包权重的"整块行循环"，从 pk_gemv 抽出（数学与原实现逐字一致）。
 * 抽出目的：双核时按行区间分半，两段各自调用本函数。 */
static void pk_rows_full(const km_ft_t *ft, int nblk, int payload, uint32_t bits,
                         int levels, const int16_t *xq, const int32_t *bsum,
                         float sx, int r0, int r1, float *y, int slot)
{
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t *rp0 = ft->pk + (size_t)r * (size_t)nblk * (size_t)payload;
        const uint8_t *rp1 = rp0 + (size_t)nblk * (size_t)payload;
        float a0 = 0.0f, a1 = 0.0f;
        int b = 0;
        for (; b + 1 < nblk; b += 2) {
            const uint8_t *b00 = rp0 + (size_t)b * (size_t)payload;
            const uint8_t *b01 = b00 + payload;
            const uint8_t *b10 = rp1 + (size_t)b * (size_t)payload;
            const uint8_t *b11 = b10 + payload;
            a0 += pk_scale(b00) * (float)(pk_blk_raw(b00 + 2, bits, xq + (b << 5), slot) - levels * bsum[b]);
            a0 += pk_scale(b01) * (float)(pk_blk_raw(b01 + 2, bits, xq + ((b + 1) << 5), slot) - levels * bsum[b + 1]);
            a1 += pk_scale(b10) * (float)(pk_blk_raw(b10 + 2, bits, xq + (b << 5), slot) - levels * bsum[b]);
            a1 += pk_scale(b11) * (float)(pk_blk_raw(b11 + 2, bits, xq + ((b + 1) << 5), slot) - levels * bsum[b + 1]);
        }
        if (b < nblk) {
            const uint8_t *b00 = rp0 + (size_t)b * (size_t)payload;
            const uint8_t *b10 = rp1 + (size_t)b * (size_t)payload;
            a0 += pk_scale(b00) * (float)(pk_blk_raw(b00 + 2, bits, xq + (b << 5), slot) - levels * bsum[b]);
            a1 += pk_scale(b10) * (float)(pk_blk_raw(b10 + 2, bits, xq + (b << 5), slot) - levels * bsum[b]);
        }
        y[r] = a0 / sx;
        y[r + 1] = a1 / sx;
    }
    if (r < r1) {
        const uint8_t *rp = ft->pk + (size_t)r * (size_t)nblk * (size_t)payload;
        float acc = 0.0f;
        for (int b = 0; b < nblk; b++) {
            const uint8_t *blk = rp + (size_t)b * (size_t)payload;
            acc += pk_scale(blk) * (float)(pk_blk_raw(blk + 2, bits, xq + (b << 5), slot) - levels * bsum[b]);
        }
        y[r] = acc / sx;
    }
}

#ifdef KM_DUAL_GEMV
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"

#ifndef KM_DUAL_GEMV_MIN_ROWS
#define KM_DUAL_GEMV_MIN_ROWS 256
#endif

typedef struct {
    const km_ft_t *ft;
    int nblk, payload, levels, r0, r1;
    uint32_t bits;
    const int16_t *xq;
    const int32_t *bsum;
    float sx;
    float *y;
} pk_job_t;

static pk_job_t s_job;
static TaskHandle_t s_worker;
static SemaphoreHandle_t s_done;
static StaticTask_t s_worker_tcb;
static StackType_t s_worker_stack[4096 / sizeof(StackType_t)];

static void pk_worker(void *arg)
{
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        pk_rows_dispatch(s_job.ft, s_job.nblk, s_job.payload, s_job.bits, s_job.levels,
                     s_job.xq, s_job.bsum, s_job.sx, s_job.r0, s_job.r1, s_job.y, 1);
        xSemaphoreGive(s_done);
    }
}

/* 返回 true 表示已经把 [0,n_rows) 全部算完（调用方做前半、core0 的 worker 做后半）。 */
static bool pk_split_run(const km_ft_t *ft, int n_rows, int nblk, int payload, uint32_t bits,
                         int levels, const int16_t *xq, const int32_t *bsum, float sx, float *y)
{
    if (n_rows < KM_DUAL_GEMV_MIN_ROWS) return false;
    if (!s_worker) {
        s_done = xSemaphoreCreateBinary();
        if (!s_done) return false;
        s_worker = xTaskCreateStaticPinnedToCore(pk_worker, "km_gemv1", sizeof(s_worker_stack),
                                                 NULL, 5, s_worker_stack, &s_worker_tcb, 0);
        if (!s_worker) return false;
    }
    int half = (n_rows / 2) & ~1;
    if (half <= 0) return false;

    s_job.ft = ft; s_job.nblk = nblk; s_job.payload = payload; s_job.bits = bits;
    s_job.levels = levels; s_job.xq = xq; s_job.bsum = bsum; s_job.sx = sx; s_job.y = y;
    s_job.r0 = half; s_job.r1 = n_rows;

    (void)xSemaphoreTake(s_done, 0);          /* 清残留信号（正常不应有） */
    xTaskNotifyGive(s_worker);
    pk_rows_dispatch(ft, nblk, payload, bits, levels, xq, bsum, sx, 0, half, y, 0);
    xSemaphoreTake(s_done, portMAX_DELAY);
    return true;
}
#endif /* KM_DUAL_GEMV */

static void pk_gemv(const km_ft_t *ft, int n_rows, int n_cols,
                    const float *x, float *y) {
    KM_BENCH_T0();
#ifdef KM_SLOW_BASELINE
    for (int r = 0; r < n_rows; r++) y[r] = pk_dot_row_float(ft, n_cols, r, x);
    KM_BENCH_ADD();
    return;
#endif
#ifdef KM_ROWEXP_BASELINE
    static float rowexp_buf[4096];
    for (int r = 0; r < n_rows; r++) {
        pk_row_get(ft, n_cols, r, rowexp_buf);
        float s = 0.0f;
        for (int j = 0; j < n_cols; j++) s += rowexp_buf[j] * x[j];
        y[r] = s;
    }
    KM_BENCH_ADD();
    return;
#endif
#ifdef KM_READONLY_BENCH
    static volatile uint32_t ro_sink;
    const uint32_t rbits = ft->pk_bits;
    const int rpayload = pk_payload(rbits);
    const int rnblk = (n_cols + 31) >> 5;
    uint32_t racc = 0;
    for (int r = 0; r < n_rows; r++) {
        const uint8_t *rp = ft->pk + (size_t)r * (size_t)rnblk * (size_t)rpayload;
        for (int b = 0; b < rnblk; b++) {
            const uint8_t *blk = rp + (size_t)b * (size_t)rpayload;
            for (int j = 0; j < rpayload; j++) racc += (uint32_t)blk[j];
        }
    }
    ro_sink = racc;
    for (int r = 0; r < n_rows; r++) y[r] = 0.0f;
    KM_BENCH_ADD();
    return;
#endif
    static int16_t xq[8192] __attribute__((aligned(16)));
    const uint32_t bits = ft->pk_bits;
    const int payload = pk_payload(bits);
    const int nblk = (n_cols + 31) >> 5;
    if (n_cols > 8192) {  /* 防御：回退到逐权重标量路径 */
        for (int r = 0; r < n_rows; r++) {
            const uint8_t *rp = ft->pk + (size_t)r * (size_t)nblk * (size_t)payload;
            float acc = 0.0f;
            for (int b = 0; b < nblk; b++) {
                const uint8_t *blk = rp + (size_t)b * (size_t)payload;
                float d = pk_scale(blk);
                const uint8_t *body = blk + 2;
                int base = b << 5;
                int cnt = n_cols - base;
                if (cnt > 32) cnt = 32;
                float s = 0.0f;
                for (int j = 0; j < cnt; j++) s += (float)pk_w(body, bits, j) * x[base + j];
                acc += d * s;
            }
            y[r] = acc;
        }
        KM_BENCH_ADD();
        return;
    }
    float sx = 1.0f;
    pk_quant_x(x, n_cols, xq, &sx);
    const bool full_blocks = ((n_cols & 31) == 0);
    static int32_t bsum[256];
    const int levels = pk_levels(bits);
    if (full_blocks) {
        for (int b = 0; b < nblk; b++) {
            const int16_t *xp = xq + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 32; j++) s += xp[j];
            bsum[b] = s;
        }
    }
    if (full_blocks) {
#ifdef KM_DUAL_GEMV
        if (pk_split_run(ft, n_rows, nblk, payload, bits, levels, xq, bsum, sx, y)) {
            KM_BENCH_ADD();
            return;
        }
#endif
        pk_rows_dispatch(ft, nblk, payload, bits, levels, xq, bsum, sx, 0, n_rows, y, 0);
    } else {
        for (int r = 0; r < n_rows; r++) {
            const uint8_t *rp = ft->pk + (size_t)r * (size_t)nblk * (size_t)payload;
            float acc = 0.0f;
            for (int b = 0; b < nblk; b++) {
                const uint8_t *blk = rp + (size_t)b * (size_t)payload;
                float d = pk_scale(blk);
                const uint8_t *body = blk + 2;
                int base = b << 5;
                int cnt = n_cols - base;
                if (cnt > 32) cnt = 32;
                float s = 0.0f;
                for (int j = 0; j < cnt; j++)
                    s += (float)pk_w(body, bits, j) * ((float)xq[base + j] / sx);
                acc += d * s;
            }
            y[r] = acc / sx;
        }
    }
    KM_BENCH_ADD();
}
/* 打包权重单行点积（输出头 / 调试用）。 */
static float pk_dot_row(const km_ft_t *ft, int n_cols, int row, const float *x) {
    KM_BENCH_T0();
    static int16_t xq[8192] __attribute__((aligned(16)));
    const uint32_t bits = ft->pk_bits;
    const int payload = pk_payload(bits);
    const int nblk = (n_cols + 31) >> 5;
    const uint8_t *rp = ft->pk + (size_t)row * (size_t)nblk * (size_t)payload;
    if (n_cols > 8192 || (n_cols & 31)) {
        float acc = 0.0f;
        for (int b = 0; b < nblk; b++) {
            const uint8_t *blk = rp + (size_t)b * (size_t)payload;
            float d = pk_scale(blk);
            const uint8_t *body = blk + 2;
            int base = b << 5;
            int cnt = n_cols - base;
            if (cnt > 32) cnt = 32;
            float s = 0.0f;
            for (int j = 0; j < cnt; j++)
                s += (float)pk_w(body, bits, j) * x[base + j];
            acc += d * s;
        }
        KM_BENCH_ADD();
        return acc;
    }
    float sx = 1.0f;
    pk_quant_x(x, n_cols, xq, &sx);
    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *blk = rp + (size_t)b * (size_t)payload;
        float d = pk_scale(blk);
        acc += d * (float)pk_blk_dot(blk + 2, bits, xq + (b << 5));
    }
    KM_BENCH_ADD();
    return acc / sx;
}

/* 取快路径张量第 row 行的 n_cols 个元素，反量化为 fp32。
 * 行对齐后每块属于同一行；尾部填充块写 0（保证 x 的 padding 区恒为 0）。 */
static void q8_row_get(const km_ft_t *ft, int n_cols, int row, float *out) {
    if (ft->pk) { pk_row_get(ft, n_cols, row, out); return; }
    const int nblk = (n_cols + 31) >> 5;
    const int8_t   *qr = ft->q + (size_t)row * (size_t)(nblk << 5);
    const int16_t  *dr = ft->d + (size_t)row * nblk;
    for (int b = 0; b < nblk; b++) {
        float dsc = (float)dr[b] * ft->d_scale;
        const int8_t *qq = qr + (b << 5);
        float *oo = out + (b << 5);
        int cnt = n_cols - (b << 5);
        if (cnt > 32) cnt = 32;
        for (int j = 0; j < cnt; j++) oo[j] = (float)qq[j] * dsc;
        for (int j = cnt; j < 32; j++) oo[j] = 0.0f;
    }
}

/* 三值查表行解码（base-3 打包，5 trit/字节）已内联进 PLE 底部合并循环，
 * 避免暂存 nl*pd 个 float（可能超过 dim_p 的 scratch 缓冲）。 */

/* y[r] = dot(W[r,:], x)，W 为展开后的 int8 + int16 定点 scale（d_int16 * d_scale）。
 * PIE 定点路径（w8a16）：先把 fp32 激活 x 量化成 int16（per-vector scale S），
 * 每行用 PIE 分块点积 + int16 scale 累加，最后乘 1/S * d_scale 还原。
 * xq 为调用方提供的 int16 缓冲（长度 ≥ align32(n_cols)，16 字节对齐）。 */
static void gemv_q8(const km_ft_t *ft, int n_rows, int n_cols,
                    const float *x, int16_t *xq, float *y) {
    if (ft->pk) { pk_gemv(ft, n_rows, n_cols, x, y); return; }
    const int nblk  = (n_cols + 31) >> 5;
    const int align = nblk << 5;
    const int8_t   *q = ft->q;
    const int16_t  *d = ft->d;

    /* 量化 x → xq（per-vector scale，round-half-away-from-zero） */
    float maxa = 0.0f;
    for (int j = 0; j < n_cols; j++) {
        float ax = x[j] < 0.0f ? -x[j] : x[j];
        if (ax > maxa) maxa = ax;
    }
    float S = maxa > 1e-6f ? 32767.0f / maxa : 1.0f;
    for (int j = 0; j < n_cols; j++) {
        xq[j] = (int16_t)(x[j] * S + (x[j] >= 0.0f ? 0.5f : -0.5f));
    }
    for (int j = n_cols; j < align; j++) xq[j] = 0;

    const float coeff = (1.0f / S) * ft->d_scale;
    for (int r = 0; r < n_rows; r++) {
        y[r] = pie_gemv_row(q + (size_t)r * align, xq,
                            d + (size_t)r * nblk, nblk, 0) * coeff;
    }
}

static void rms_norm(const float *x, const float *w, int n, float eps, float *out) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss /= (float)n;
    float inv = 1.0f / sqrtf(ss + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

/* 与 HF 一致：out1 = x1*cos - x2*sin ; out2 = x2*cos + x1*sin */
static void rope_apply(float *vec, int n_heads, int hd, int pos, float theta) {
    int half = hd / 2;
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            float inv = 1.0f / powf(theta, (float)(2 * i) / (float)hd);
            float ang = (float)pos * inv;
            float cv = cosf(ang), sv = sinf(ang);
            float a = v[i], b = v[i + half];
            v[i]        = a * cv - b * sv;
            v[i + half] = b * cv + a * sv;
        }
    }
}

/* ---------------- state ---------------- */

/* scratch 布局：
 *   [float 区] x[dim_p] h[dim_p] q[dim_p] kk[kvw] vv[kvw] ao[dim_p] g[ffn] u[ffn] act[ffn_p]
 *   [int16 区] xq[align32(max(dim,ffn))]  ← PIE GEMV 的激活量化缓冲（16 字节对齐）
 * 其中 dim_p/ffn_p 为 align32，供 GEMV 读取尾部 padding（权重侧为 0）。 */
static size_t scratch_floats(const km_arch_t *a) {
    uint32_t dim_p = KM_ALIGN32(a->dim);
    uint32_t ffn_p = KM_ALIGN32(a->ffn_dim);
    uint32_t kvw   = a->n_kv_heads * a->head_dim;
    uint32_t pd    = a->ple_dim;
    uint32_t pd_p  = KM_ALIGN32(pd > 0 ? pd : 1u);
    size_t ple_n   = (size_t)a->n_layers * pd;
    /* 追加 PLE 分支缓冲：ple[nl*pd] + pleg[pd_p] + pleo[dim_p]（pd=0 时退化为常量小缓冲） */
    return (size_t)dim_p * 4 + (size_t)kvw * 2 + (size_t)a->ffn_dim * 2 + ffn_p
         + ple_n + (size_t)pd_p + (size_t)dim_p;
}

size_t km_scratch_bytes(const km_arch_t *a) {
    size_t fbytes = scratch_floats(a) * sizeof(float);
    uint32_t xq_n = KM_ALIGN32(a->ffn_dim > a->dim ? a->ffn_dim : a->dim);
    fbytes = (fbytes + 15u) & ~(size_t)15u;          /* xq 需 16 字节对齐 */
    return fbytes + (size_t)xq_n * sizeof(int16_t);
}

/* fp32 -> fp16 (round-to-nearest-even, enough for K/V cache). */
static inline uint16_t km_f32_to_f16_bits(float f) {
    uint32_t x; memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127;
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -24) return (uint16_t)sign;
    if (exp < -14) {
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(-14 - exp);
        mant >>= shift;
        return (uint16_t)(sign | (mant >> 13));
    }
    uint32_t e = (uint32_t)(exp + 15);
    return (uint16_t)(sign | (e << 10) | (mant >> 13));
}
size_t km_state_bytes(const km_arch_t *a, uint32_t n_ctx) {
    size_t kv = (size_t)a->n_layers * n_ctx * a->n_kv_heads * a->head_dim;
#ifdef KM_KV_FP32
    return kv * 2 * sizeof(float) + km_scratch_bytes(a);
#else
    /* KM_FP16_KV: K/V caches are stored as fp16 (2 B) to double the context at the
     * same PSRAM budget. Dense decode converts on read/write. */
    return kv * 2 * sizeof(uint16_t) + km_scratch_bytes(a);
#endif
}

void km_state_init(km_state_t *st, const km_arch_t *a, uint32_t n_ctx,
                   float *k_cache, float *v_cache, float *scratch) {
    st->n_ctx = n_ctx;
    st->k_cache = k_cache;
    st->v_cache = v_cache;
    st->scratch = scratch;
    st->pos = 0;
    size_t kv = (size_t)a->n_layers * n_ctx * a->n_kv_heads * a->head_dim;
#ifdef KM_KV_FP32
    memset(k_cache, 0, kv * sizeof(float));
    memset(v_cache, 0, kv * sizeof(float));
#else
    memset(k_cache, 0, kv * sizeof(uint16_t));
    memset(v_cache, 0, kv * sizeof(uint16_t));
#endif
    /* 清零工作区：其中对齐 padding 区此后不会被写入（rms_norm/gemv 只写逻辑长度），
     * 保持为 0 才能让 GEMV 的尾部整块读取保持数值正确。 */
    memset(scratch, 0, km_scratch_bytes(a));
}

/* ---------------- decode 单步 ---------------- */

int km_decode_step(const km_model_t *m, const km_fast_t *f, km_state_t *st,
                   int token, float *out_logit,
                   int *out_ids, float *out_vals, int topk,
                   km_read_fn read_fn, void *ctx,
                   uint8_t *stage, size_t stage_cap) {
    const km_arch_t *a = &m->arch;
    const int dim = (int)a->dim;
    const int nh = (int)a->n_heads;
    const int nkv = (int)a->n_kv_heads;
    const int hd = (int)a->head_dim;
    const int ffn = (int)a->ffn_dim;
    const int kvw = nkv * hd;
    const int kv_rep = nh / nkv;
    const uint32_t pos = st->pos;

#if REP_PENALTY
    if (pos == 0) rep_clear();
    rep_mark(token);
#endif

    const int dim_p = (dim + 31) & ~31;   /* 与 km_scratch_bytes 布局一致 */
    uint8_t *sb = (uint8_t *)st->scratch;

    float *x  = (float *)sb;
    float *h  = x + dim_p;
    float *q  = h + dim_p;
    float *kk = q + dim_p;
    float *vv = kk + kvw;
    float *ao = vv + kvw;
    float *g  = ao + dim_p;
    float *u  = g + ffn;
    float *act= u + ffn;                  /* 尾部长度 = align32(ffn)，由 scratch 分配保证 */

    const uint32_t ffn_p = KM_ALIGN32(ffn);
    const uint32_t pd    = a->ple_dim;
    const uint32_t pd_p  = KM_ALIGN32(pd > 0 ? pd : 1u);
    float *ple  = act + ffn_p;                            /* [nl*pd] 每 token PLE 输入 */
    float *pleg = ple + (size_t)a->n_layers * pd;         /* [pd_p] gelu/乘积缓冲 */
    float *pleo = pleg + pd_p;                            /* [dim_p] ple_proj 输出 */

    size_t fbytes = scratch_floats(a) * sizeof(float);
    int16_t *xq = (int16_t *)(sb + ((fbytes + 15u) & ~(size_t)15u));

    int idx = km_find(m, "tok_embed");
    if (idx < 0) return -1;
    const km_ft_t *emb = &f->t[idx];
    char nm[32];

    /* 输入嵌入：打包直读（pk）或展开路径都走 q8_row_get；MoE/流式才用 read_fn */
    if (emb->q != NULL || emb->pk != NULL) {
        q8_row_get(emb, dim, token, x);
    } else {
        if (!read_fn) return -1;
        if (km_embed_row(m, &m->tensors[idx], token, dim, x,
                         read_fn, ctx, stage, stage_cap) != 0) return -1;
    }

    /* --- PLE 底部：ple = (RMSNorm(ple_model_proj(x)·dim^-0.5) + table·pd^0.5) · 2^-0.5 --- */
    if (pd > 0) {
        const int ple_rows = (int)a->n_layers * (int)pd;
        snprintf(nm, sizeof(nm), "ple_model_proj");
        idx = km_find(m, nm);
        if (idx < 0) return -1;
        gemv_q8(&f->t[idx], ple_rows, dim, x, xq, ple);

        const float inv_dim = 1.0f / sqrtf((float)dim);
        for (int i = 0; i < ple_rows; i++) ple[i] *= inv_dim;

        snprintf(nm, sizeof(nm), "ple_proj_norm");
        idx = km_find(m, nm);
        if (idx < 0 || !f->t[idx].f32) return -1;
        const float *pn = f->t[idx].f32;
        for (int l = 0; l < (int)a->n_layers; l++)
            rms_norm(ple + (size_t)l * pd, pn, (int)pd, a->norm_eps, ple + (size_t)l * pd);

        snprintf(nm, sizeof(nm), "ple_table");
        idx = km_find(m, nm);
        if (idx < 0) return -1;
        const km_tensor_t *pt = &m->tensors[idx];
        const int row_bytes = ((int)pt->n_cols + 4) / 5;
        if (!read_fn || row_bytes > (int)stage_cap) return -1;
        if (read_fn(ctx, pt->offset + (size_t)token * row_bytes, stage,
                    (uint32_t)row_bytes) != 0) return -1;
        const float spd = sqrtf((float)pd);
        const float inv2 = 0.7071067811865475f;   /* 2^-0.5 */
        /* 逐 trit 解码并就地合并（table_width=nl*pd 可能 > dim_p，不能暂存到 pleo） */
        for (int b = 0, oi = 0; b < row_bytes && oi < ple_rows; b++) {
            uint32_t v = stage[b];
            for (int k = 0; k < 5 && oi < ple_rows; k++, v /= 3u) {
                float tv = (float)((int)(v % 3u) - 1) * a->ple_gamma;
                ple[oi] = (ple[oi] + tv * spd) * inv2;
                oi++;
            }
        }
    }
    for (unsigned L = 0; L < (unsigned)a->n_layers; L++) {
        /* --- attention --- */
        snprintf(nm, sizeof(nm), "L%u.in_ln", L);
        idx = km_find(m, nm);
        if (idx < 0 || !f->t[idx].f32) return -1;
        rms_norm(x, f->t[idx].f32, dim, a->norm_eps, h);

        snprintf(nm, sizeof(nm), "L%u.q", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        gemv_q8(&f->t[idx], dim, dim, h, xq, q);

        snprintf(nm, sizeof(nm), "L%u.k", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        gemv_q8(&f->t[idx], kvw, dim, h, xq, kk);

        snprintf(nm, sizeof(nm), "L%u.v", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        gemv_q8(&f->t[idx], kvw, dim, h, xq, vv);

        /* MiniMind-3 / Qwen3 QK-norm：RoPE 之前对每个 head 的 q/k 做 RMSNorm。
         * 仅当镜像中存在对应张量时启用（KMCU 镜像也可表示无 QK-norm 的模型）。 */
        snprintf(nm, sizeof(nm), "L%u.q_norm", L);
        idx = km_find(m, nm);
        if (idx >= 0 && f->t[idx].f32) {
            const float *qn = f->t[idx].f32;
            for (int hh = 0; hh < nh; hh++)
                rms_norm(q + (size_t)hh * hd, qn, hd, a->norm_eps,
                         q + (size_t)hh * hd);
        }
        snprintf(nm, sizeof(nm), "L%u.k_norm", L);
        idx = km_find(m, nm);
        if (idx >= 0 && f->t[idx].f32) {
            const float *kn = f->t[idx].f32;
            for (int hh = 0; hh < nkv; hh++)
                rms_norm(kk + (size_t)hh * hd, kn, hd, a->norm_eps,
                         kk + (size_t)hh * hd);
        }

        rope_apply(q, nh, hd, (int)pos, a->rope_theta);
        rope_apply(kk, nkv, hd, (int)pos, a->rope_theta);

#ifdef KM_KV_FP32
        float *kc = st->k_cache + ((size_t)L * st->n_ctx + pos) * kvw;
        float *vc = st->v_cache + ((size_t)L * st->n_ctx + pos) * kvw;
        memcpy(kc, kk, sizeof(float) * kvw);
        memcpy(vc, vv, sizeof(float) * kvw);
#else
        uint16_t *kc = (uint16_t *)st->k_cache + ((size_t)L * st->n_ctx + pos) * kvw;
        uint16_t *vc = (uint16_t *)st->v_cache + ((size_t)L * st->n_ctx + pos) * kvw;
        for (int d = 0; d < kvw; d++) { kc[d] = km_f32_to_f16_bits(kk[d]); vc[d] = km_f32_to_f16_bits(vv[d]); }
#endif

        const float scale = 1.0f / sqrtf((float)hd);
        const uint32_t npos = pos + 1;
        for (int hh = 0; hh < nh; hh++) {
            const float *qh = q + (size_t)hh * hd;
            const int kvh = hh / kv_rep;
            float mx = -1e30f;
            for (uint32_t t = 0; t < npos; t++) {
#ifdef KM_KV_FP32
                const float *kt = st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
#else
                const uint16_t *kt = (const uint16_t *)st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += qh[d] * km_f16_to_f32(kt[d]);
#endif
                s *= scale;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            float *oph = ao + (size_t)hh * hd;
            for (int d = 0; d < hd; d++) oph[d] = 0.0f;
            for (uint32_t t = 0; t < npos; t++) {
#ifdef KM_KV_FP32
                const float *kt = st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
#else
                const uint16_t *kt = (const uint16_t *)st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += qh[d] * km_f16_to_f32(kt[d]);
#endif
                s = expf(s * scale - mx);
                sum += s;
#ifdef KM_KV_FP32
                const float *vt = st->v_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                for (int d = 0; d < hd; d++) oph[d] += s * vt[d];
#else
                const uint16_t *vt = (const uint16_t *)st->v_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                for (int d = 0; d < hd; d++) oph[d] += s * km_f16_to_f32(vt[d]);
#endif
            }
            float inv = 1.0f / sum;
            for (int d = 0; d < hd; d++) oph[d] *= inv;
        }

        snprintf(nm, sizeof(nm), "L%u.o", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        gemv_q8(&f->t[idx], dim, dim, ao, xq, h);   /* 复用 h 作输出 */

        for (int i = 0; i < dim; i++) x[i] += h[i];

        /* --- MLP (SwiGLU / MoE) --- */
        snprintf(nm, sizeof(nm), "L%u.post_ln", L);
        idx = km_find(m, nm); if (idx < 0 || !f->t[idx].f32) return -1;
        rms_norm(x, f->t[idx].f32, dim, a->norm_eps, h);

        if (a->n_expert > 0) {
            /* MoE：router(f32) → softmax → top-k 硬选择 → 专家加权累加 */
            const int ne = (int)a->n_expert;
            if (ne > 8) return -1;   /* 栈上固定缓冲上限，防御畸形文件 */
            int tk = (int)a->top_k;
            if (tk > ne) tk = ne;
            float rlog[8], p[8];
            snprintf(nm, sizeof(nm), "L%u.router", L);
            idx = km_find(m, nm); if (idx < 0 || !f->t[idx].f32) return -1;
            const float *rw = f->t[idx].f32;
            float mx = -1e30f;
            for (int e = 0; e < ne; e++) {
                const float *row = rw + (size_t)e * dim;
                float s = 0.0f;
                for (int j = 0; j < dim; j++) s += row[j] * h[j];
                rlog[e] = s;
                if (s > mx) mx = s;
            }
            float psum = 0.0f;
            for (int e = 0; e < ne; e++) { p[e] = expf(rlog[e] - mx); psum += p[e]; }
            for (int e = 0; e < ne; e++) p[e] /= psum;

            /* top-k 选择（n_expert 小，直接逐个挑最大） */
            int sel[8]; float wsel[8]; int chosen[8] = {0};
            for (int k = 0; k < tk; k++) {
                int bi = -1; float bv = -1e30f;
                for (int e = 0; e < ne; e++) {
                    if (chosen[e]) continue;
                    if (p[e] > bv) { bv = p[e]; bi = e; }
                }
                chosen[bi] = 1; sel[k] = bi; wsel[k] = p[bi];
            }
            float wsum = 0.0f;
            for (int k = 0; k < tk; k++) wsum += wsel[k];
            for (int k = 0; k < tk; k++) wsel[k] /= wsum;

            float *moe_out = ao;   /* 复用 attention 已用完的 ao 作累加缓冲 */
            float *eout = q;       /* 复用 q 作单专家 down 输出 */
            for (int i = 0; i < dim; i++) moe_out[i] = 0.0f;

            for (int k = 0; k < tk; k++) {
                const int e = sel[k];
                snprintf(nm, sizeof(nm), "L%u.e%d.gate", L, e);
                idx = km_find(m, nm); if (idx < 0) return -1;
                gemv_q8(&f->t[idx], ffn, dim, h, xq, g);

                snprintf(nm, sizeof(nm), "L%u.e%d.up", L, e);
                idx = km_find(m, nm); if (idx < 0) return -1;
                gemv_q8(&f->t[idx], ffn, dim, h, xq, u);

                for (int i = 0; i < ffn; i++) {
                    float sg = g[i] / (1.0f + expf(-g[i]));
                    act[i] = sg * u[i];
                }

                snprintf(nm, sizeof(nm), "L%u.e%d.down", L, e);
                idx = km_find(m, nm); if (idx < 0) return -1;
                gemv_q8(&f->t[idx], dim, ffn, act, xq, eout);
                for (int i = 0; i < dim; i++) moe_out[i] += wsel[k] * eout[i];
            }
            for (int i = 0; i < dim; i++) x[i] += moe_out[i];
        } else {
            snprintf(nm, sizeof(nm), "L%u.gate", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            gemv_q8(&f->t[idx], ffn, dim, h, xq, g);

            snprintf(nm, sizeof(nm), "L%u.up", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            gemv_q8(&f->t[idx], ffn, dim, h, xq, u);

            for (int i = 0; i < ffn; i++) {
                float sg = g[i] / (1.0f + expf(-g[i]));
                act[i] = sg * u[i];
            }

            snprintf(nm, sizeof(nm), "L%u.down", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            gemv_q8(&f->t[idx], dim, ffn, act, xq, h);

            for (int i = 0; i < dim; i++) x[i] += h[i];
        }

        /* --- PLE 分支（attention + ffn 之后） --- */
        if (pd > 0) {
            snprintf(nm, sizeof(nm), "L%u.ple_gate", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            gemv_q8(&f->t[idx], (int)pd, dim, x, xq, pleg);
            for (int i = 0; i < (int)pd; i++) {
                float v = pleg[i];
                pleg[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
            }
            float *pslice = ple + (size_t)L * pd;
            for (int i = 0; i < (int)pd; i++) pleg[i] *= pslice[i];

            snprintf(nm, sizeof(nm), "L%u.ple_proj", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            gemv_q8(&f->t[idx], dim, (int)pd, pleg, xq, pleo);

            snprintf(nm, sizeof(nm), "L%u.ple_norm", L);
            idx = km_find(m, nm); if (idx < 0 || !f->t[idx].f32) return -1;
            rms_norm(pleo, f->t[idx].f32, dim, a->norm_eps, pleo);
            for (int i = 0; i < dim; i++) x[i] += pleo[i];
        }
    }

    idx = km_find(m, "final_norm");
    if (idx < 0 || !f->t[idx].f32) return -1;
    rms_norm(x, f->t[idx].f32, dim, a->norm_eps, h);

    /* lm_head（tied=1 复用 tok_embed；tied=0 用独立 lm_head）→ 流式 argmax */
    const int vocab = (int)a->vocab_size;
    float best = -1e30f;
    int best_id = 0;
    if (topk > 8) topk = 8;
    for (int j = 0; j < topk; j++) { out_vals[j] = -1e30f; out_ids[j] = -1; }
    {
        const km_ft_t *oh = emb;   /* 输出头权重：默认 tied 复用 embed */
        if (!a->tied_embed) {
            idx = km_find(m, "lm_head");
            if (idx < 0) return -1;
            oh = &f->t[idx];
        }
        if (oh->pk) {
            /* 打包直读输出头：激活只量化一次 + 块和预计算，再逐 vocab 行点积 */
            static int16_t xqo[8192];
            static int32_t bsumo[256];
            float sxo = 1.0f;
            pk_quant_x(h, dim, xqo, &sxo);
            const int nblk_o = (dim + 31) >> 5;
            const int levels_o = pk_levels(oh->pk_bits);
            for (int b = 0; b < nblk_o; b++) {
                const int16_t *xp = xqo + (b << 5);
                int32_t s = 0;
                for (int j = 0; j < 32; j++) s += xp[j];
                bsumo[b] = s;
            }
            (void)levels_o;
            for (int v = 0; v < vocab; v++) {
#ifdef KM_READONLY_BENCH
                static volatile uint32_t ro_head_sink;
                uint32_t racc = 0;
                { const int rp_payload = (oh->pk_bits == 4 ? 18 : (oh->pk_bits == 3 ? 14 : 10));
                  const uint8_t *rp = (const uint8_t *)oh->pk + (size_t)v * (size_t)nblk_o * (size_t)rp_payload;
                  for (int b = 0; b < nblk_o; b++) { const uint8_t *blk = rp + (size_t)b * (size_t)rp_payload;
                    for (int j = 0; j < rp_payload; j++) racc += (uint32_t)blk[j]; } }
                ro_head_sink = racc;
                float acc = 0.0f;
#elif defined(KM_ROWEXP_BASELINE)
                static float rowexp_rb[4096];
                pk_row_get(oh, dim, v, rowexp_rb);
                float acc = 0.0f;
                for (int j = 0; j < dim; j++) acc += rowexp_rb[j] * h[j];
#elif defined(KM_SLOW_BASELINE)
                float acc = pk_dot_row_float(oh, dim, v, h);
#else
                float acc = pk_dot_row_pre(oh, dim, v, xqo, bsumo, sxo);
#endif
#if REP_PENALTY
                acc = rep_apply(acc, v);
#endif
                KM_CE_ACC(acc, v);
                if (acc > best) { best = acc; best_id = v; }
                if (topk > 0 && acc > out_vals[topk - 1]) {
                    int j = topk - 1;
                    while (j > 0 && acc > out_vals[j - 1]) {
                        out_vals[j] = out_vals[j - 1];
                        out_ids[j]  = out_ids[j - 1];
                        j--;
                    }
                    out_vals[j] = acc;
                    out_ids[j]  = v;
                }
            }
        } else {
        const int8_t   *q = oh->q;
        const int16_t  *d = oh->d;
        const int nblk  = (dim + 31) >> 5;
        const int align = nblk << 5;

        /* 量化 h → xq（输出头输入，dim 维，per-vector scale） */
        float maxa = 0.0f;
        for (int j = 0; j < dim; j++) {
            float ax = h[j] < 0.0f ? -h[j] : h[j];
            if (ax > maxa) maxa = ax;
        }
        float S = maxa > 1e-6f ? 32767.0f / maxa : 1.0f;
        for (int j = 0; j < dim; j++)
            xq[j] = (int16_t)(h[j] * S + (h[j] >= 0.0f ? 0.5f : -0.5f));
        for (int j = dim; j < align; j++) xq[j] = 0;
        const float coeff = (1.0f / S) * oh->d_scale;

        for (int v = 0; v < vocab; v++) {
            float acc = pie_gemv_row(q + (size_t)v * align, xq,
                                     d + (size_t)v * nblk, nblk, 0) * coeff;
#if REP_PENALTY
            acc = rep_apply(acc, v);
#endif
            KM_CE_ACC(acc, v);
            if (acc > best) { best = acc; best_id = v; }
            if (topk > 0 && acc > out_vals[topk - 1]) {
                int j = topk - 1;
                while (j > 0 && acc > out_vals[j - 1]) {
                    out_vals[j] = out_vals[j - 1];
                    out_ids[j]  = out_ids[j - 1];
                    j--;
                }
                out_vals[j] = acc;
                out_ids[j]  = v;
            }
        }
        }
    }

    st->pos = pos + 1;
    if (out_logit) *out_logit = best;
    return best_id;
}

/* ---------------- 决策头前向（单次前向 + 分类，不碰 lm_head） ----------------
 * 复用 decode 的 transformer 部分（embed → PLE → layers → final_norm），
 * 对整段 token 序列逐 token 跑，mean pooling last hidden，最后接 cls_head（f32）。
 * 独立分支：不影响 km_decode_step 的生成路径。
 */
int km_cls_forward(const km_model_t *m, const km_fast_t *f, km_state_t *st,
                   const int *tokens, int n_tokens, int n_cls,
                   int *out_id, float *out_logits,
                   km_read_fn read_fn, void *ctx, uint8_t *stage, size_t stage_cap) {
    const km_arch_t *a = &m->arch;
    const int dim = (int)a->dim;
    const int nh = (int)a->n_heads;
    const int nkv = (int)a->n_kv_heads;
    const int hd = (int)a->head_dim;
    const int ffn = (int)a->ffn_dim;
    const int kvw = nkv * hd;
    const int kv_rep = nh / nkv;
    const uint32_t nl = a->n_layers;
    const uint32_t pd = a->ple_dim;

    if (dim > 512 || n_tokens <= 0) return -1;

    const int dim_p = (dim + 31) & ~31;
    const uint32_t ffn_p = KM_ALIGN32(ffn);
    const uint32_t pd_p  = KM_ALIGN32(pd > 0 ? pd : 1u);
    uint8_t *sb = (uint8_t *)st->scratch;

    float *x  = (float *)sb;
    float *h  = x + dim_p;
    float *q  = h + dim_p;
    float *kk = q + dim_p;
    float *vv = kk + kvw;
    float *ao = vv + kvw;
    float *g  = ao + dim_p;
    float *u  = g + ffn;
    float *act= u + ffn;
    float *ple  = act + ffn_p;
    float *pleg = ple + (size_t)nl * pd;
    float *pleo = pleg + pd_p;

    size_t fbytes = scratch_floats(a) * sizeof(float);
    int16_t *xq = (int16_t *)(sb + ((fbytes + 15u) & ~(size_t)15u));

    /* 决策头是独立前向：从头清零 KV cache + scratch */
    memset(st->k_cache, 0, (size_t)st->n_ctx * nl * nkv * hd * sizeof(float));
    memset(st->v_cache, 0, (size_t)st->n_ctx * nl * nkv * hd * sizeof(float));
    memset(st->scratch, 0, km_scratch_bytes(a));

    int idx = km_find(m, "tok_embed");
    if (idx < 0) return -1;
    const km_ft_t *emb = &f->t[idx];
    char nm[32];

    static float mean_pooled[512];
    for (int i = 0; i < dim; i++) mean_pooled[i] = 0.0f;

    for (int pos = 0; pos < n_tokens; pos++) {
        const int token = tokens[pos];

        /* 输入嵌入 */
        if (emb->q != NULL || emb->pk != NULL) {
            q8_row_get(emb, dim, token, x);
        } else {
            if (!read_fn) return -1;
            if (km_embed_row(m, &m->tensors[idx], token, dim, x,
                             read_fn, ctx, stage, stage_cap) != 0) return -1;
        }

        /* PLE 底部 */
        if (pd > 0) {
            const int ple_rows = (int)nl * (int)pd;
            snprintf(nm, sizeof(nm), "ple_model_proj");
            idx = km_find(m, nm);
            if (idx < 0) return -1;
            gemv_q8(&f->t[idx], ple_rows, dim, x, xq, ple);

            const float inv_dim = 1.0f / sqrtf((float)dim);
            for (int i = 0; i < ple_rows; i++) ple[i] *= inv_dim;

            snprintf(nm, sizeof(nm), "ple_proj_norm");
            idx = km_find(m, nm);
            if (idx < 0 || !f->t[idx].f32) return -1;
            const float *pn = f->t[idx].f32;
            for (uint32_t l = 0; l < nl; l++)
                rms_norm(ple + (size_t)l * pd, pn, (int)pd, a->norm_eps, ple + (size_t)l * pd);

            snprintf(nm, sizeof(nm), "ple_table");
            idx = km_find(m, nm);
            if (idx < 0) return -1;
            const km_tensor_t *pt = &m->tensors[idx];
            const int row_bytes = ((int)pt->n_cols + 4) / 5;
            if (!read_fn || row_bytes > (int)stage_cap) return -1;
            if (read_fn(ctx, pt->offset + (size_t)token * row_bytes, stage,
                        (uint32_t)row_bytes) != 0) return -1;
            const float spd = sqrtf((float)pd);
            const float inv2 = 0.7071067811865475f;
            for (int b = 0, oi = 0; b < row_bytes && oi < ple_rows; b++) {
                uint32_t v = stage[b];
                for (int k = 0; k < 5 && oi < ple_rows; k++, v /= 3u) {
                    float tv = (float)((int)(v % 3u) - 1) * a->ple_gamma;
                    ple[oi] = (ple[oi] + tv * spd) * inv2;
                    oi++;
                }
            }
        }

        for (unsigned L = 0; L < nl; L++) {
            /* --- attention --- */
            snprintf(nm, sizeof(nm), "L%u.in_ln", L);
            idx = km_find(m, nm);
            if (idx < 0 || !f->t[idx].f32) return -1;
            rms_norm(x, f->t[idx].f32, dim, a->norm_eps, h);

            snprintf(nm, sizeof(nm), "L%u.q", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            gemv_q8(&f->t[idx], dim, dim, h, xq, q);

            snprintf(nm, sizeof(nm), "L%u.k", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            gemv_q8(&f->t[idx], kvw, dim, h, xq, kk);

            snprintf(nm, sizeof(nm), "L%u.v", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            gemv_q8(&f->t[idx], kvw, dim, h, xq, vv);

            rope_apply(q, nh, hd, pos, a->rope_theta);
            rope_apply(kk, nkv, hd, pos, a->rope_theta);

            float *kc = st->k_cache + ((size_t)L * st->n_ctx + pos) * kvw;
            float *vc = st->v_cache + ((size_t)L * st->n_ctx + pos) * kvw;
            memcpy(kc, kk, sizeof(float) * kvw);
            memcpy(vc, vv, sizeof(float) * kvw);

            const float scale = 1.0f / sqrtf((float)hd);
            const uint32_t npos = (uint32_t)pos + 1;
            for (int hh = 0; hh < nh; hh++) {
                const float *qh = q + (size_t)hh * hd;
                const int kvh = hh / kv_rep;
                float mx = -1e30f;
                for (uint32_t t = 0; t < npos; t++) {
                    const float *kt = st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                    float s = 0.0f;
                    for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
                    s *= scale;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                float *oph = ao + (size_t)hh * hd;
                for (int d = 0; d < hd; d++) oph[d] = 0.0f;
                for (uint32_t t = 0; t < npos; t++) {
                    const float *kt = st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                    float s = 0.0f;
                    for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
                    s = expf(s * scale - mx);
                    sum += s;
                    const float *vt = st->v_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                    for (int d = 0; d < hd; d++) oph[d] += s * vt[d];
                }
                float inv = 1.0f / sum;
                for (int d = 0; d < hd; d++) oph[d] *= inv;
            }

            snprintf(nm, sizeof(nm), "L%u.o", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            gemv_q8(&f->t[idx], dim, dim, ao, xq, h);
            for (int i = 0; i < dim; i++) x[i] += h[i];

            /* --- MLP (SwiGLU / MoE) --- */
            snprintf(nm, sizeof(nm), "L%u.post_ln", L);
            idx = km_find(m, nm); if (idx < 0 || !f->t[idx].f32) return -1;
            rms_norm(x, f->t[idx].f32, dim, a->norm_eps, h);

            if (a->n_expert > 0) {
                const int ne = (int)a->n_expert;
                if (ne > 8) return -1;
                int tk = (int)a->top_k;
                if (tk > ne) tk = ne;
                float rlog[8], p[8];
                snprintf(nm, sizeof(nm), "L%u.router", L);
                idx = km_find(m, nm); if (idx < 0 || !f->t[idx].f32) return -1;
                const float *rw = f->t[idx].f32;
                float mx = -1e30f;
                for (int e = 0; e < ne; e++) {
                    const float *row = rw + (size_t)e * dim;
                    float s = 0.0f;
                    for (int j = 0; j < dim; j++) s += row[j] * h[j];
                    rlog[e] = s;
                    if (s > mx) mx = s;
                }
                float psum = 0.0f;
                for (int e = 0; e < ne; e++) { p[e] = expf(rlog[e] - mx); psum += p[e]; }
                for (int e = 0; e < ne; e++) p[e] /= psum;

                int sel[8]; float wsel[8]; int chosen[8] = {0};
                for (int k = 0; k < tk; k++) {
                    int bi = -1; float bv = -1e30f;
                    for (int e = 0; e < ne; e++) {
                        if (chosen[e]) continue;
                        if (p[e] > bv) { bv = p[e]; bi = e; }
                    }
                    chosen[bi] = 1; sel[k] = bi; wsel[k] = p[bi];
                }
                float wsum = 0.0f;
                for (int k = 0; k < tk; k++) wsum += wsel[k];
                for (int k = 0; k < tk; k++) wsel[k] /= wsum;

                float *moe_out = ao;
                float *eout = q;
                for (int i = 0; i < dim; i++) moe_out[i] = 0.0f;
                for (int k = 0; k < tk; k++) {
                    const int e = sel[k];
                    snprintf(nm, sizeof(nm), "L%u.e%d.gate", L, e);
                    idx = km_find(m, nm); if (idx < 0) return -1;
                    gemv_q8(&f->t[idx], ffn, dim, h, xq, g);

                    snprintf(nm, sizeof(nm), "L%u.e%d.up", L, e);
                    idx = km_find(m, nm); if (idx < 0) return -1;
                    gemv_q8(&f->t[idx], ffn, dim, h, xq, u);

                    for (int i = 0; i < ffn; i++) {
                        float sg = g[i] / (1.0f + expf(-g[i]));
                        act[i] = sg * u[i];
                    }

                    snprintf(nm, sizeof(nm), "L%u.e%d.down", L, e);
                    idx = km_find(m, nm); if (idx < 0) return -1;
                    gemv_q8(&f->t[idx], dim, ffn, act, xq, eout);
                    for (int i = 0; i < dim; i++) moe_out[i] += wsel[k] * eout[i];
                }
                for (int i = 0; i < dim; i++) x[i] += moe_out[i];
            } else {
                snprintf(nm, sizeof(nm), "L%u.gate", L);
                idx = km_find(m, nm); if (idx < 0) return -1;
                gemv_q8(&f->t[idx], ffn, dim, h, xq, g);

                snprintf(nm, sizeof(nm), "L%u.up", L);
                idx = km_find(m, nm); if (idx < 0) return -1;
                gemv_q8(&f->t[idx], ffn, dim, h, xq, u);

                for (int i = 0; i < ffn; i++) {
                    float sg = g[i] / (1.0f + expf(-g[i]));
                    act[i] = sg * u[i];
                }

                snprintf(nm, sizeof(nm), "L%u.down", L);
                idx = km_find(m, nm); if (idx < 0) return -1;
                gemv_q8(&f->t[idx], dim, ffn, act, xq, h);
                for (int i = 0; i < dim; i++) x[i] += h[i];
            }

            /* --- PLE 分支 --- */
            if (pd > 0) {
                snprintf(nm, sizeof(nm), "L%u.ple_gate", L);
                idx = km_find(m, nm); if (idx < 0) return -1;
                gemv_q8(&f->t[idx], (int)pd, dim, x, xq, pleg);
                for (int i = 0; i < (int)pd; i++) {
                    float v = pleg[i];
                    pleg[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
                }
                float *pslice = ple + (size_t)L * pd;
                for (int i = 0; i < (int)pd; i++) pleg[i] *= pslice[i];

                snprintf(nm, sizeof(nm), "L%u.ple_proj", L);
                idx = km_find(m, nm); if (idx < 0) return -1;
                gemv_q8(&f->t[idx], dim, (int)pd, pleg, xq, pleo);

                snprintf(nm, sizeof(nm), "L%u.ple_norm", L);
                idx = km_find(m, nm); if (idx < 0 || !f->t[idx].f32) return -1;
                rms_norm(pleo, f->t[idx].f32, dim, a->norm_eps, pleo);
                for (int i = 0; i < dim; i++) x[i] += pleo[i];
            }
        }

        /* final_norm → last hidden，累加做 mean pooling */
        idx = km_find(m, "final_norm");
        if (idx < 0 || !f->t[idx].f32) return -1;
        rms_norm(x, f->t[idx].f32, dim, a->norm_eps, h);
        for (int i = 0; i < dim; i++) mean_pooled[i] += h[i];
    }

    const float inv_n = 1.0f / (float)n_tokens;
    for (int i = 0; i < dim; i++) mean_pooled[i] *= inv_n;

    /* cls_head（f32）GEMV + argmax */
    idx = km_find(m, "cls_head");
    if (idx < 0 || !f->t[idx].f32) return -1;
    const float *cw = f->t[idx].f32;
    float best = -1e30f;
    int best_id = 0;
    for (int c = 0; c < n_cls; c++) {
        const float *row = cw + (size_t)c * dim;
        float s = 0.0f;
        for (int i = 0; i < dim; i++) s += row[i] * mean_pooled[i];
        if (out_logits) out_logits[c] = s;
        if (s > best) { best = s; best_id = c; }
    }

    st->pos = n_tokens;
    if (out_id) *out_id = best_id;
    return best_id;
}

/* ================================================================
 * Agent 循环（观察回接）骨架
 *
 * 循环：决策（km_cls_forward）→ 动作分派 → 观察回接（生成 token 拼回
 * context）→ 再决策，直到 stop / max_steps / context 满。
 * 骨架阶段用「全量重算」保证正确性；增量 KV 复用留后续优化。
 * ================================================================ */
int km_agent_loop(const km_model_t *m, const km_fast_t *f, km_state_t *st,
                  const int *init_tokens, int n_init, int n_cls, int max_steps,
                  int max_ctx, int *out_actions, int *out_gen, float *out_logits,
                  km_read_fn read_fn, void *ctx, uint8_t *stage, size_t stage_cap) {
    const km_arch_t *a = &m->arch;
    if (n_init <= 0 || n_cls <= 0 || n_cls > KM_ACT_N) return -1;
    if (max_ctx > 512) max_ctx = 512;
    if (n_init >= max_ctx) return -1;

    static int cbuf[512];
    int n = n_init;
    for (int i = 0; i < n; i++) cbuf[i] = init_tokens[i];

    const size_t kv_bytes = (size_t)st->n_ctx * (size_t)a->n_layers
                          * (size_t)a->n_kv_heads * (size_t)a->head_dim
                          * sizeof(float);

    int steps = 0;
    for (int step = 0; step < max_steps; step++) {
        /* 1. 决策 */
        int action = 0;
        float logits[KM_ACT_N];
        km_cls_forward(m, f, st, cbuf, n, n_cls, &action, logits,
                       read_fn, ctx, stage, stage_cap);
        if (out_actions) out_actions[step] = action;
        if (out_logits) {
            for (int c = 0; c < n_cls; c++) out_logits[step * n_cls + c] = logits[c];
        }
        steps = step + 1;

        /* 2. 动作分派 */
        if (action == KM_ACT_STOP) {
            if (out_gen) out_gen[step] = -1;
            break;
        }

        if (action == KM_ACT_GENERATE) {
            /* 观察回接：全量重算 context，生成下一个 token 作为观察 */
            st->pos = 0;
            memset(st->k_cache, 0, kv_bytes);
            memset(st->v_cache, 0, kv_bytes);
            memset(st->scratch, 0, km_scratch_bytes(a));
            int tok = 0;
            for (int i = 0; i < n; i++) {
                tok = km_decode_step(m, f, st, cbuf[i], NULL, NULL, NULL, 0,
                                     read_fn, ctx, stage, stage_cap);
            }
            if (out_gen) out_gen[step] = tok;
            if (n < max_ctx) cbuf[n++] = tok;
            continue;
        }

        /* route / ask_human：骨架阶段无环境，占位（后续接工具/人工回调） */
        if (out_gen) out_gen[step] = -1;
        break;
    }
    return steps;
}

/* ================================================================
 * 逐层流式 decode（0.1B 分层驻留路径）
 *
 * 整份展开（km_fast_build_ex）需把全部权重展开进 PSRAM，0.1B 模型展开后
 * ~150MB 超出 32MB。流式路径把内存峰值压到「单层最大张量 + KV cache」：
 *   - embed 与输出头按行流式读（不整份展开 tok_embed，其展开后 ~30MB）
 *   - 每层 9 个张量「读入 → 展开 → 计算 → 释放」，复用同一 layer_arena
 * 因每个权重张量都只用一次（gemv/rms_norm 后即弃），arena 只需容纳最大的
 * 单个张量（gate/up/down），而非整层。
 * ================================================================ */

/* 单个张量流式展开到 arena 起始。返回对齐后占用字节数（>0 成功，0 失败）。 */
size_t km_build_tensor(const km_model_t *m, uint32_t idx, km_ft_t *ft,
                       uint8_t *arena, size_t cap,
                       km_read_fn read_fn, void *ctx,
                       uint8_t *stage, size_t stage_cap) {
    const km_tensor_t *t = &m->tensors[idx];
    ft->q = NULL; ft->d = NULL; ft->f32 = NULL;
    ft->n = 0; ft->is_q4 = 0;

    size_t off = 0;
    if (t->dtype != KM_DT_Q4) {
        uint32_t n = t->n_rows * t->n_cols;
        off = align_up(off, 64);
        float *dst = (float *)(arena + off);
        off += align_up((size_t)n * 4, 64);
        if (off > cap) return 0;
        if (read_fn(ctx, t->offset, dst, (uint32_t)((size_t)n * 4)) != 0) return 0;
        ft->f32 = dst;
        ft->n = n;
        return off;
    }

    uint32_t nb = t->n_rows * KM_NBLK(t->n_cols);
    uint32_t n  = nb * 32u;
    off = align_up(off, 64);
    int8_t *q = (int8_t *)(arena + off);
    off += align_up(n, 64);
    off = align_up(off, 64);
    int16_t *d = (int16_t *)(arena + off);
    off += align_up((size_t)nb * 2, 64);
    if (off > cap) return 0;

    uint32_t bpc = (uint32_t)(stage_cap / 18u);
    if (bpc == 0) return 0;
    float max_d = 0.0f;
    for (uint32_t b0 = 0; b0 < nb; b0 += bpc) {
        uint32_t cnt = nb - b0;
        if (cnt > bpc) cnt = bpc;
        if (read_fn(ctx, t->offset + (size_t)b0 * 18u, stage, cnt * 18u) != 0) return 0;
        for (uint32_t k = 0; k < cnt; k++) {
            const uint8_t *blk = stage + (size_t)k * 18u;
            float df = km_f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
            if (df > max_d) max_d = df;
        }
    }
    float d_scale = max_d / 32767.0f;
    if (d_scale < 1e-30f) d_scale = 1.0f;

    for (uint32_t b0 = 0; b0 < nb; b0 += bpc) {
        uint32_t cnt = nb - b0;
        if (cnt > bpc) cnt = bpc;
        if (read_fn(ctx, t->offset + (size_t)b0 * 18u, stage, cnt * 18u) != 0) return 0;
        for (uint32_t k = 0; k < cnt; k++) {
            uint32_t b = b0 + k;
            const uint8_t *blk = stage + (size_t)k * 18u;
            float df = km_f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
            d[b] = (int16_t)(df / d_scale + 0.5f);
            int8_t *dst = q + (size_t)b * 32u;
            for (uint32_t kk = 0; kk < 32u; kk++) {
                uint8_t byte = blk[2 + (kk >> 1)];
                int nib = (kk & 1) ? (byte >> 4) : (byte & 0x0F);
                dst[kk] = (int8_t)(nib - 8);
            }
        }
    }
    ft->q = q;
    ft->d = d;
    ft->d_scale = d_scale;
    ft->n = n;
    ft->is_q4 = 1;
    return off;
}

/* 单层流式 arena 所需字节数 = 最大单个张量展开大小（排除按行流式的 tok_embed）。 */
size_t km_layer_bytes(const km_model_t *m) {
    size_t max_sz = 0;
    for (uint32_t i = 0; i < m->arch.n_tensors; i++) {
        const km_tensor_t *t = &m->tensors[i];
        if (strcmp(t->name, "tok_embed") == 0) continue;
        if (t->dtype == KM_DT_TERNARY) continue;   /* 三值查表不展开 */
        size_t sz;
        if (t->dtype == KM_DT_Q4) {
            uint32_t nb = t->n_rows * KM_NBLK(t->n_cols);
            sz = align_up((size_t)nb * 32u, 64) + align_up((size_t)nb * 2, 64);
        } else {
            sz = align_up((size_t)t->n_rows * t->n_cols * 4, 64);
        }
        if (sz > max_sz) max_sz = sz;
    }
    return max_sz;
}

/* 流式读 embed 第 row 行（q4 反量化到 fp32，out 长度 dim，尾部填 0）。 */
int km_embed_row(const km_model_t *m, const km_tensor_t *emb, int row, int dim,
                 float *out, km_read_fn read_fn, void *ctx,
                 uint8_t *stage, size_t stage_cap) {
    (void)m;
    const int nblk = (int)KM_NBLK(emb->n_cols);
    const size_t row_bytes = (size_t)nblk * 18u;
    if (row_bytes > stage_cap) return -1;
    if (read_fn(ctx, emb->offset + (size_t)row * row_bytes, stage,
                (uint32_t)row_bytes) != 0) return -1;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *blk = stage + (size_t)b * 18u;
        float dsc = km_f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        int cnt = (int)emb->n_cols - (b << 5);
        if (cnt > 32) cnt = 32;
        for (int j = 0; j < cnt; j++) {
            uint8_t byte = blk[2 + (j >> 1)];
            int nib = (j & 1) ? (byte >> 4) : (byte & 0x0F);
            out[(b << 5) + j] = (float)(nib - 8) * dsc;
        }
        for (int j = cnt; j < 32; j++) out[(b << 5) + j] = 0.0f;
    }
    return 0;
}

int km_decode_step_stream(const km_model_t *m, km_state_t *st,
                          int token, float *out_logit,
                          int *out_ids, float *out_vals, int topk,
                          km_read_fn read_fn, void *ctx,
                          uint8_t *layer_arena, size_t layer_cap,
                          uint8_t *stage, size_t stage_cap) {
    const km_arch_t *a = &m->arch;
    const int dim = (int)a->dim;
    const int nh = (int)a->n_heads;
    const int nkv = (int)a->n_kv_heads;
    const int hd = (int)a->head_dim;
    const int ffn = (int)a->ffn_dim;
    const int kvw = nkv * hd;
    const int kv_rep = nh / nkv;
    const uint32_t pos = st->pos;

#if REP_PENALTY
    if (pos == 0) rep_clear();
    rep_mark(token);
#endif

    const int dim_p = (dim + 31) & ~31;
    uint8_t *sb = (uint8_t *)st->scratch;

    float *x  = (float *)sb;
    float *h  = x + dim_p;
    float *q  = h + dim_p;
    float *kk = q + dim_p;
    float *vv = kk + kvw;
    float *ao = vv + kvw;
    float *g  = ao + dim_p;
    float *u  = g + ffn;
    float *act= u + ffn;

    const uint32_t ffn_p = KM_ALIGN32(ffn);
    const uint32_t pd    = a->ple_dim;
    const uint32_t pd_p  = KM_ALIGN32(pd > 0 ? pd : 1u);
    float *ple  = act + ffn_p;                            /* [nl*pd] 每 token PLE 输入 */
    float *pleg = ple + (size_t)a->n_layers * pd;         /* [pd_p] gelu/乘积缓冲 */
    float *pleo = pleg + pd_p;                            /* [dim_p] ple_proj 输出 */

    size_t fbytes = scratch_floats(a) * sizeof(float);
    int16_t *xq = (int16_t *)(sb + ((fbytes + 15u) & ~(size_t)15u));

    int idx = km_find(m, "tok_embed");
    if (idx < 0) return -1;
    const km_tensor_t *emb = &m->tensors[idx];

    /* 输入嵌入（流式按行读） */
    if (km_embed_row(m, emb, token, dim, x, read_fn, ctx, stage, stage_cap) != 0)
        return -1;

    km_ft_t ft;
    char nm[32];

    /* --- PLE 底部：ple = (RMSNorm(ple_model_proj(x)·dim^-0.5) + table·pd^0.5) · 2^-0.5 --- */
    if (pd > 0) {
        const int ple_rows = (int)a->n_layers * (int)pd;
        snprintf(nm, sizeof(nm), "ple_model_proj");
        idx = km_find(m, nm); if (idx < 0) return -1;
        if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
        gemv_q8(&ft, ple_rows, dim, x, xq, ple);

        const float inv_dim = 1.0f / sqrtf((float)dim);
        for (int i = 0; i < ple_rows; i++) ple[i] *= inv_dim;

        snprintf(nm, sizeof(nm), "ple_proj_norm");
        idx = km_find(m, nm); if (idx < 0) return -1;
        if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
        const float *pn = ft.f32;
        for (int l = 0; l < (int)a->n_layers; l++)
            rms_norm(ple + (size_t)l * pd, pn, (int)pd, a->norm_eps, ple + (size_t)l * pd);

        snprintf(nm, sizeof(nm), "ple_table");
        idx = km_find(m, nm); if (idx < 0) return -1;
        const km_tensor_t *pt = &m->tensors[idx];
        const int row_bytes = ((int)pt->n_cols + 4) / 5;
        if (row_bytes > (int)stage_cap) return -1;
        if (read_fn(ctx, pt->offset + (size_t)token * row_bytes, stage,
                    (uint32_t)row_bytes) != 0) return -1;
        const float spd = sqrtf((float)pd);
        const float inv2 = 0.7071067811865475f;   /* 2^-0.5 */
        /* 逐 trit 解码并就地合并（table_width=nl*pd 可能 > dim_p，不能暂存到 pleo） */
        for (int b = 0, oi = 0; b < row_bytes && oi < ple_rows; b++) {
            uint32_t v = stage[b];
            for (int k = 0; k < 5 && oi < ple_rows; k++, v /= 3u) {
                float tv = (float)((int)(v % 3u) - 1) * a->ple_gamma;
                ple[oi] = (ple[oi] + tv * spd) * inv2;
                oi++;
            }
        }
    }

    for (unsigned L = 0; L < (unsigned)a->n_layers; L++) {
        /* --- attention --- */
        snprintf(nm, sizeof(nm), "L%u.in_ln", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
        rms_norm(x, ft.f32, dim, a->norm_eps, h);

        snprintf(nm, sizeof(nm), "L%u.q", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
        gemv_q8(&ft, dim, dim, h, xq, q);

        snprintf(nm, sizeof(nm), "L%u.k", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
        gemv_q8(&ft, kvw, dim, h, xq, kk);

        snprintf(nm, sizeof(nm), "L%u.v", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
        gemv_q8(&ft, kvw, dim, h, xq, vv);

        rope_apply(q, nh, hd, (int)pos, a->rope_theta);
        rope_apply(kk, nkv, hd, (int)pos, a->rope_theta);

#ifdef KM_KV_FP32
        float *kc = st->k_cache + ((size_t)L * st->n_ctx + pos) * kvw;
        float *vc = st->v_cache + ((size_t)L * st->n_ctx + pos) * kvw;
        memcpy(kc, kk, sizeof(float) * kvw);
        memcpy(vc, vv, sizeof(float) * kvw);
#else
        uint16_t *kc = (uint16_t *)st->k_cache + ((size_t)L * st->n_ctx + pos) * kvw;
        uint16_t *vc = (uint16_t *)st->v_cache + ((size_t)L * st->n_ctx + pos) * kvw;
        for (int d = 0; d < kvw; d++) { kc[d] = km_f32_to_f16_bits(kk[d]); vc[d] = km_f32_to_f16_bits(vv[d]); }
#endif

        const float scale = 1.0f / sqrtf((float)hd);
        const uint32_t npos = pos + 1;
        for (int hh = 0; hh < nh; hh++) {
            const float *qh = q + (size_t)hh * hd;
            const int kvh = hh / kv_rep;
            float mx = -1e30f;
            for (uint32_t t = 0; t < npos; t++) {
#ifdef KM_KV_FP32
                const float *kt = st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
#else
                const uint16_t *kt = (const uint16_t *)st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += qh[d] * km_f16_to_f32(kt[d]);
#endif
                s *= scale;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            float *oph = ao + (size_t)hh * hd;
            for (int d = 0; d < hd; d++) oph[d] = 0.0f;
            for (uint32_t t = 0; t < npos; t++) {
#ifdef KM_KV_FP32
                const float *kt = st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
#else
                const uint16_t *kt = (const uint16_t *)st->k_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += qh[d] * km_f16_to_f32(kt[d]);
#endif
                s = expf(s * scale - mx);
                sum += s;
#ifdef KM_KV_FP32
                const float *vt = st->v_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                for (int d = 0; d < hd; d++) oph[d] += s * vt[d];
#else
                const uint16_t *vt = (const uint16_t *)st->v_cache + ((size_t)L * st->n_ctx + t) * kvw + (size_t)kvh * hd;
                for (int d = 0; d < hd; d++) oph[d] += s * km_f16_to_f32(vt[d]);
#endif
            }
            float inv = 1.0f / sum;
            for (int d = 0; d < hd; d++) oph[d] *= inv;
        }

        snprintf(nm, sizeof(nm), "L%u.o", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
        gemv_q8(&ft, dim, dim, ao, xq, h);
        for (int i = 0; i < dim; i++) x[i] += h[i];

        /* --- MLP (SwiGLU / MoE) --- */
        snprintf(nm, sizeof(nm), "L%u.post_ln", L);
        idx = km_find(m, nm); if (idx < 0) return -1;
        if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
        rms_norm(x, ft.f32, dim, a->norm_eps, h);

        if (a->n_expert > 0) {
            const int ne = (int)a->n_expert;
            if (ne > 8) return -1;   /* 栈上固定缓冲上限，防御畸形文件 */
            int tk = (int)a->top_k;
            if (tk > ne) tk = ne;
            float rlog[8], p[8];
            snprintf(nm, sizeof(nm), "L%u.router", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
            const float *rw = ft.f32;
            float mx = -1e30f;
            for (int e = 0; e < ne; e++) {
                const float *row = rw + (size_t)e * dim;
                float s = 0.0f;
                for (int j = 0; j < dim; j++) s += row[j] * h[j];
                rlog[e] = s;
                if (s > mx) mx = s;
            }
            float psum = 0.0f;
            for (int e = 0; e < ne; e++) { p[e] = expf(rlog[e] - mx); psum += p[e]; }
            for (int e = 0; e < ne; e++) p[e] /= psum;

            int sel[8]; float wsel[8]; int chosen[8] = {0};
            for (int k = 0; k < tk; k++) {
                int bi = -1; float bv = -1e30f;
                for (int e = 0; e < ne; e++) {
                    if (chosen[e]) continue;
                    if (p[e] > bv) { bv = p[e]; bi = e; }
                }
                chosen[bi] = 1; sel[k] = bi; wsel[k] = p[bi];
            }
            float wsum = 0.0f;
            for (int k = 0; k < tk; k++) wsum += wsel[k];
            for (int k = 0; k < tk; k++) wsel[k] /= wsum;

            float *moe_out = ao;
            float *eout = q;
            for (int i = 0; i < dim; i++) moe_out[i] = 0.0f;

            for (int k = 0; k < tk; k++) {
                const int e = sel[k];
                snprintf(nm, sizeof(nm), "L%u.e%d.gate", L, e);
                idx = km_find(m, nm); if (idx < 0) return -1;
                if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
                gemv_q8(&ft, ffn, dim, h, xq, g);

                snprintf(nm, sizeof(nm), "L%u.e%d.up", L, e);
                idx = km_find(m, nm); if (idx < 0) return -1;
                if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
                gemv_q8(&ft, ffn, dim, h, xq, u);

                for (int i = 0; i < ffn; i++) {
                    float sg = g[i] / (1.0f + expf(-g[i]));
                    act[i] = sg * u[i];
                }

                snprintf(nm, sizeof(nm), "L%u.e%d.down", L, e);
                idx = km_find(m, nm); if (idx < 0) return -1;
                if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
                gemv_q8(&ft, dim, ffn, act, xq, eout);
                for (int i = 0; i < dim; i++) moe_out[i] += wsel[k] * eout[i];
            }
            for (int i = 0; i < dim; i++) x[i] += moe_out[i];
        } else {
            snprintf(nm, sizeof(nm), "L%u.gate", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
            gemv_q8(&ft, ffn, dim, h, xq, g);

            snprintf(nm, sizeof(nm), "L%u.up", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
            gemv_q8(&ft, ffn, dim, h, xq, u);

            for (int i = 0; i < ffn; i++) {
                float sg = g[i] / (1.0f + expf(-g[i]));
                act[i] = sg * u[i];
            }

            snprintf(nm, sizeof(nm), "L%u.down", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
            gemv_q8(&ft, dim, ffn, act, xq, h);
            for (int i = 0; i < dim; i++) x[i] += h[i];
        }

        /* --- PLE 分支（attention + ffn 之后） --- */
        if (pd > 0) {
            snprintf(nm, sizeof(nm), "L%u.ple_gate", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
            gemv_q8(&ft, (int)pd, dim, x, xq, pleg);
            for (int i = 0; i < (int)pd; i++) {
                float v = pleg[i];
                pleg[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
            }
            float *pslice = ple + (size_t)L * pd;
            for (int i = 0; i < (int)pd; i++) pleg[i] *= pslice[i];

            snprintf(nm, sizeof(nm), "L%u.ple_proj", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
            gemv_q8(&ft, dim, (int)pd, pleg, xq, pleo);

            snprintf(nm, sizeof(nm), "L%u.ple_norm", L);
            idx = km_find(m, nm); if (idx < 0) return -1;
            if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
            rms_norm(pleo, ft.f32, dim, a->norm_eps, pleo);
            for (int i = 0; i < dim; i++) x[i] += pleo[i];
        }
    }

    idx = km_find(m, "final_norm");
    if (idx < 0) return -1;
    if (!km_build_tensor(m, idx, &ft, layer_arena, layer_cap, read_fn, ctx, stage, stage_cap)) return -1;
    rms_norm(x, ft.f32, dim, a->norm_eps, h);

    /* 输出头（tied=1 复用 tok_embed；tied=0 用独立 lm_head）→ 流式 argmax */
    const int vocab = (int)a->vocab_size;
    float best = -1e30f;
    int best_id = 0;
    if (topk > 8) topk = 8;
    for (int j = 0; j < topk; j++) { out_vals[j] = -1e30f; out_ids[j] = -1; }

    const km_tensor_t *oh = emb;   /* 输出头张量：默认 tied 复用 embed */
    if (!a->tied_embed) {
        idx = km_find(m, "lm_head");
        if (idx < 0) return -1;
        oh = &m->tensors[idx];
    }

    const int nblk = (int)KM_NBLK(oh->n_cols);
    const int align = nblk << 5;
    float maxa = 0.0f;
    for (int j = 0; j < dim; j++) {
        float ax = h[j] < 0.0f ? -h[j] : h[j];
        if (ax > maxa) maxa = ax;
    }
    float S = maxa > 1e-6f ? 32767.0f / maxa : 1.0f;
    for (int j = 0; j < dim; j++)
        xq[j] = (int16_t)(h[j] * S + (h[j] >= 0.0f ? 0.5f : -0.5f));
    for (int j = dim; j < align; j++) xq[j] = 0;
    const float invS = 1.0f / S;

    /* 复用 layer_arena 存单行 embed 的反量化 int8 + int16 定点 scale。
     * 需 cap ≥ align_up(align,64) + align_up(nblk*2,64)。 */
    int8_t *eq = (int8_t *)layer_arena;
    int16_t *ed = (int16_t *)(layer_arena + align_up((size_t)align, 64));
    const size_t row_bytes = (size_t)nblk * 18u;
    for (int v = 0; v < vocab; v++) {
        if (row_bytes > stage_cap) return -1;
        if (read_fn(ctx, oh->offset + (size_t)v * row_bytes, stage,
                    (uint32_t)row_bytes) != 0) return -1;
        float max_d = 0.0f;
        for (int b = 0; b < nblk; b++) {
            const uint8_t *blk = stage + (size_t)b * 18u;
            float df = km_f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
            if (df > max_d) max_d = df;
        }
        float d_scale = max_d / 32767.0f;
        if (d_scale < 1e-30f) d_scale = 1.0f;
        for (int b = 0; b < nblk; b++) {
            const uint8_t *blk = stage + (size_t)b * 18u;
            float df = km_f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
            ed[b] = (int16_t)(df / d_scale + 0.5f);
            int8_t *dst = eq + (b << 5);
            for (int kk = 0; kk < 32; kk++) {
                uint8_t byte = blk[2 + (kk >> 1)];
                int nib = (kk & 1) ? (byte >> 4) : (byte & 0x0F);
                dst[kk] = (int8_t)(nib - 8);
            }
        }
        float acc = pie_gemv_row(eq, xq, ed, nblk, 0) * invS * d_scale;
#if REP_PENALTY
        acc = rep_apply(acc, v);
#endif
        if (acc > best) { best = acc; best_id = v; }
        if (topk > 0 && acc > out_vals[topk - 1]) {
            int j = topk - 1;
            while (j > 0 && acc > out_vals[j - 1]) {
                out_vals[j] = out_vals[j - 1];
                out_ids[j]  = out_ids[j - 1];
                j--;
            }
            out_vals[j] = acc;
            out_ids[j]  = v;
        }
    }

    st->pos = pos + 1;
    if (out_logit) *out_logit = best;
    return best_id;
}
