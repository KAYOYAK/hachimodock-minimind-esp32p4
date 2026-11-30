#ifndef BSP_H
#define BSP_H

#include <stdint.h>
#include "sdmmc_cmd.h"
#include "driver/sdmmc_host.h"

/* 板级支持包（BSP）接口。
 *
 * 应用层（app_main.c / pet_host.c）只依赖这里，不直接碰任何板子的引脚或外设配置。
 * 当前实现：bsp_atk_p4.c（ALIENTEK ATK-DNESP32P4）。换板子 = 新增一个 bsp_*.c，
 * 在 bsp.c 的选择函数里返回它，应用代码不动。
 *
 * 设计边界：这里只管"这块板有什么、引脚怎么接"，不包含任何 AI Runtime 逻辑。 */

typedef struct {
    const char *name;            /* 板名，启动时打印 */
    const char *model_path;      /* 模型文件路径（FATFS 挂载点内） */
    uint32_t    ctx_tokens;      /* KV 上下文长度 */

    int         sd_slot;         /* SDMMC host slot */
    int         sd_width;        /* 1 / 4 线 */
    int         sd_max_freq_khz; /* 协商频率 */
    int         sd_clk, sd_cmd, sd_d0, sd_d1, sd_d2, sd_d3;
    uint32_t    sd_flags;        /* 额外 slot flags */
} bsp_board_t;

/* 当前板子的描述（永不返回 NULL）。 */
const bsp_board_t *bsp_board(void);

/* 把板级 SD 配置写进 host/slot 结构体（mount_sd 用）。 */
void bsp_sd_apply(sdmmc_host_t *host, sdmmc_slot_config_t *slot);

#endif /* BSP_H */
