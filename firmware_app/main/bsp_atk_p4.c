/* BSP 实现：ALIENTEK ATK-DNESP32P4（ESP32-P4 核心板）
 *
 * 引脚来自《DNESP32P4 开发指南》第 38 章“SD卡实验”，与 board_config.h 一致。
 * 这个文件是唯一直接引用 board_config.h 的地方——应用层通过 bsp.h 取配置。 */

#include "bsp.h"
#include "board_config.h"

static const bsp_board_t s_atk_p4 = {
    .name           = "ALIENTEK ATK-DNESP32P4",
    .model_path     = BOARD_MODEL_PATH,
    .ctx_tokens     = BOARD_CTX_TOKENS,
    .sd_slot        = SDMMC_HOST_SLOT_1,
    .sd_width       = 4,
    .sd_max_freq_khz = SDMMC_FREQ_HIGHSPEED,
    .sd_clk         = BOARD_SD_CLK_IO,
    .sd_cmd         = BOARD_SD_CMD_IO,
    .sd_d0          = BOARD_SD_D0_IO,
    .sd_d1          = BOARD_SD_D1_IO,
    .sd_d2          = BOARD_SD_D2_IO,
    .sd_d3          = BOARD_SD_D3_IO,
    .sd_flags       = SDMMC_SLOT_FLAG_INTERNAL_PULLUP,
};

const bsp_board_t *bsp_board(void)
{
    return &s_atk_p4;
}

void bsp_sd_apply(sdmmc_host_t *host, sdmmc_slot_config_t *slot)
{
    const bsp_board_t *b = bsp_board();
    host->slot = b->sd_slot;
    host->max_freq_khz = b->sd_max_freq_khz;

    slot->width = b->sd_width;
    slot->clk = b->sd_clk;
    slot->cmd = b->sd_cmd;
    slot->d0 = b->sd_d0;
    slot->d1 = b->sd_d1;
    slot->d2 = b->sd_d2;
    slot->d3 = b->sd_d3;
    slot->flags |= b->sd_flags;
}
