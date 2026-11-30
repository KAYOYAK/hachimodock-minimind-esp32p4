/* 每 token 遥测实现。仅 KM_BENCH 构建有效；其余构建下本文件不产生任何代码。 */
#include "telemetry.h"

#ifdef KM_BENCH

#include <stdio.h>
#include <string.h>

#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_random.h"
#include "esp_system.h"
#include "esp_timer.h"

/* 由 kmcu.c 在 KM_BENCH 下导出；读它之前必须记下基线再求差。 */
extern uint64_t g_km_gemv_cycles;

/* 128 条够装下"prompt prefill（最多 ~40）+ 32 token 生成"一整轮。 */
#define TEL_MAX_STEPS 128
#define TEL_CPU_MHZ   360u
#define TEL_LINE_MAX  384

typedef struct {
    uint32_t pos;
    uint32_t total_us;
    uint32_t gemv_us;
    uint32_t heap_free;
    uint16_t r_x1000;    /* GEMV 占单步墙钟的比例 ×1000 */
    uint16_t mbps_x10;   /* 有效权重带宽 MB/s ×10 */
    uint8_t  core;
    uint8_t  phase;
} tel_rec_t;

static struct {
    uint32_t     ctx;
    uint32_t     kv_bytes;
    size_t       model_bytes;
    char         run_id[24];
    tel_write_fn wr;
    tel_rec_t    rec[TEL_MAX_STEPS];
    int          n;
    uint64_t     gemv_base;
} s_tel;

static const char *tel_phase_name(int phase)
{
    switch (phase) {
    case TEL_PHASE_PREFILL: return "prefill";
    case TEL_PHASE_GEN:     return "gen";
    default:                return "bench";
    }
}

void tel_init(uint32_t n_layers, uint32_t kv_heads, uint32_t head_dim,
              uint32_t ctx, size_t model_bytes)
{
    memset(&s_tel, 0, sizeof(s_tel));
    s_tel.ctx = ctx;
    s_tel.model_bytes = model_bytes;
#if defined(KM_KV_FP32)
    const uint32_t kv_elem = 4;
#else
    const uint32_t kv_elem = 2;
#endif
    /* K 与 V 各一份 */
    s_tel.kv_bytes = n_layers * ctx * kv_heads * head_dim * kv_elem * 2u;
    snprintf(s_tel.run_id, sizeof(s_tel.run_id), "%u-%08x",
             (unsigned)esp_reset_reason(), (unsigned)esp_random());
}

void tel_set_writer(tel_write_fn fn)
{
    s_tel.wr = fn;
}

void tel_begin_run(void)
{
    s_tel.n = 0;
    s_tel.gemv_base = g_km_gemv_cycles;
}

void tel_step(uint32_t pos, int64_t total_us, int phase)
{
    if (s_tel.n >= TEL_MAX_STEPS) {
        return;   /* 记录满了就停；丢步可见（n 少于步数），不静默改语义 */
    }

    uint64_t cycles = g_km_gemv_cycles;
    uint64_t delta = cycles - s_tel.gemv_base;   /* 64 位非原子读，与既有 bench 口径一致 */
    s_tel.gemv_base = cycles;

    tel_rec_t *r = &s_tel.rec[s_tel.n++];
    r->pos = pos;
    r->total_us = (total_us > 0) ? (uint32_t)total_us : 0u;
    r->gemv_us = (uint32_t)(delta / TEL_CPU_MHZ);
    r->heap_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    r->core = (uint8_t)esp_cpu_get_core_id();
    r->phase = (uint8_t)phase;

    double frac = 0.0;
    double mbps = 0.0;
    if (r->total_us > 0) {
        frac = (double)r->gemv_us / (double)r->total_us;
    }
    if (r->gemv_us > 0 && s_tel.model_bytes > 0) {
        mbps = ((double)s_tel.model_bytes / 1e6) / ((double)r->gemv_us / 1e6);
    }
    r->r_x1000 = (uint16_t)(frac * 1000.0 + 0.5);
    r->mbps_x10 = (mbps > 6553.0) ? 65535u : (uint16_t)(mbps * 10.0 + 0.5);
}

static void tel_emit(const char *buf, int len)
{
    if (len <= 0) {
        return;
    }
    if (len >= TEL_LINE_MAX) {
        len = TEL_LINE_MAX - 1;
    }
    if (s_tel.wr) {
        s_tel.wr(buf, (size_t)len);
    }
}

int tel_flush(const char *build)
{
    char buf[TEL_LINE_MAX];
    int n = s_tel.n;

    for (int i = 0; i < n; i++) {
        const tel_rec_t *r = &s_tel.rec[i];
        const char *phase = tel_phase_name(r->phase);

        tel_emit(buf, snprintf(buf, sizeof(buf),
            "TELEM step=%d phase=%s pos=%u total_us=%u gemv_us=%u r=%.3f mbps=%.1f\n",
            i, phase, (unsigned)r->pos, (unsigned)r->total_us, (unsigned)r->gemv_us,
            r->r_x1000 / 1000.0, r->mbps_x10 / 10.0));

        tel_emit(buf, snprintf(buf, sizeof(buf),
            "TELEM {\"run_id\":\"%s\",\"build\":\"%s\",\"ctx\":%u,\"step\":%d,"
            "\"phase\":\"%s\",\"pos\":%u,\"total_us\":%u,\"gemv_us\":%u,\"r\":%.3f,"
            "\"weight_mbps\":%.1f,\"kv_bytes\":%u,\"heap_free\":%u,\"core\":%u}\n",
            s_tel.run_id, build ? build : "?", (unsigned)s_tel.ctx, i, phase,
            (unsigned)r->pos, (unsigned)r->total_us, (unsigned)r->gemv_us,
            r->r_x1000 / 1000.0, r->mbps_x10 / 10.0, (unsigned)s_tel.kv_bytes,
            (unsigned)r->heap_free, (unsigned)r->core));
    }

    s_tel.n = 0;   /* 一个 run 一次输出，避免记录无限增长 */
    return n;
}

#endif /* KM_BENCH */
