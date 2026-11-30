/* 每 token 遥测：人读行 + 机器读 JSONL。
 *
 * 只在 KM_BENCH 构建里生效（测量固件），生产固件里整个文件为空，
 * 因此 standalone 镜像的体积与行为不受影响。
 *
 * 关键约束（见 docs/DECISIONS.md）：控制台同时写 UART(115200) 与 USB-JTAG，
 * 一行约 200 B 就要 ≈17 ms。所以记录先进静态环形缓冲，整个 run 结束后再 flush，
 * 把打印开销挪出被测区间，否则测到的抖动里会混进自己打印的时间。
 */
#ifndef TELEMETRY_H
#define TELEMETRY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(KM_MEASURE)
#define TEL_BUILD_TAG "-Measure"
#elif defined(KM_BENCH)
#define TEL_BUILD_TAG "-Bench"
#else
#define TEL_BUILD_TAG "standalone"
#endif

/* 记录所属阶段：同一份缓冲里区分 bench / 真实路径的 prefill 与生成。 */
#define TEL_PHASE_BENCH   0
#define TEL_PHASE_PREFILL 1
#define TEL_PHASE_GEN     2

/** 输出回调：返回 0 表示写成功。由调用方提供，遥测模块不直接碰控制台。 */
typedef int (*tel_write_fn)(const char *buf, size_t n);

/**
 * 初始化一次运行所需的静态参数，并生成 run_id。
 *
 * @param n_layers    transformer 层数
 * @param kv_heads    KV 头数
 * @param head_dim    每头维度
 * @param ctx         KV 上下文容量（token 数）
 * @param model_bytes 权重镜像字节数，用于算有效权重带宽
 */
void tel_init(uint32_t n_layers, uint32_t kv_heads, uint32_t head_dim,
              uint32_t ctx, size_t model_bytes);

/** 设置输出回调（tel_init 之后、tel_flush 之前调用一次即可）。 */
void tel_set_writer(tel_write_fn fn);

/** 开始一轮测量：清空记录、对齐 GEMV 周期基线。 */
void tel_begin_run(void);

/**
 * 记录一步。必须在计时结束之后立刻调用；GEMV 周期增量由本模块自己求差。
 *
 * @param pos      该步写入的 KV 位置
 * @param total_us 该步墙钟微秒
 * @param phase    TEL_PHASE_BENCH / TEL_PHASE_PREFILL / TEL_PHASE_GEN
 */
void tel_step(uint32_t pos, int64_t total_us, int phase);

/**
 * 输出本 run 的全部记录：每步一条人读 `TELEM step=…` 行、一条 `TELEM {json}` 行。
 *
 * @param build 构建标签，通常传 TEL_BUILD_TAG
 * @returns 实际输出的记录条数
 */
int tel_flush(const char *build);

#ifdef __cplusplus
}
#endif

#endif /* TELEMETRY_H */
