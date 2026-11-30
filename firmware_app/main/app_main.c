/* MiniMind-3 on ESP32-P4 — 独立（离线）对话固件
 *
 * 流程：PSRAM → 挂载 TF 卡（必要时格式化 FAT32）→ 读 /sdcard/model.kmcu 到 PSRAM
 *       → km_open/km_fast_build（打包权重零拷贝）→ KV/scratch →
 *       通过 USB-Serial-JTAG（板子的 USB-C "USB" 口）交互：
 *         - 缺模型时进入上传模式（PC 通过 USB 推送 model.kmcu / tokenizer.bin）
 *         - 模型就绪后进入聊天循环（chat template → 采样 decode → 反 tokenize）
 *
 * 说明：
 *  - 内核：C:\p4test\firmware\main\kmcu.c（Kestrel-MCU fork + QK-norm + packed GEMV）
 *  - 本板 UART 口只有日志（P4 UART0 的 RX 未接到 CH343），交互与烧写都走 USB 口。
 *  - 交互协议/PC 工具：tools/p4_upload.py、tools/p4_chat.py
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdarg.h>
#include <errno.h>
#include <math.h>

#include "esp_log.h"
#include "esp_timer.h"
#include "esp_system.h"
#include "esp_task_wdt.h"
#include "sdkconfig.h"
#include "esp_heap_caps.h"
#include "esp_psram.h"
#include "esp_vfs_fat.h"
#include "sdmmc_cmd.h"
#include "driver/sdmmc_host.h"
#include "driver/usb_serial_jtag.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "kmcu.h"
#include "esp_intr_alloc.h"
extern void km_lut_init(void);
#include "tokenizer.h"
#include "bsp.h"
#include "pet_host.h"
#include "telemetry.h"

#ifdef KM_BENCH
#include "esp_cpu.h"
extern uint64_t g_km_gemv_cycles;
#endif

static const char *TAG = "minimind";

/* 上下文切换计数（由 FreeRTOS trace 宏调用，见 main/CMakeLists.txt 的注入） */
static volatile uint32_t s_sw_in, s_sw_out;
void km_trace_switch_in(void)  { s_sw_in++; }
void km_trace_switch_out(void) { s_sw_out++; }
uint32_t km_trace_switches_in(void)  { return s_sw_in; }
uint32_t km_trace_switches_out(void) { return s_sw_out; }

static km_model_t   s_model;
static km_fast_t    s_fast;
static km_tensor_t *s_tensors;
static km_state_t   s_state;
static uint8_t     *s_model_buf;
static size_t       s_model_bytes;
static uint8_t     *s_arena;
static size_t       s_arena_size;
static float       *s_kcache;
static float       *s_vcache;
static float       *s_scratch;
static int          s_n_tensors;
static sdmmc_card_t *s_card;

/* ---------------- 控制台：UART 日志 + USB-JTAG 交互 ---------------- */

static bool s_usb_console = false;

static void con_init(void) {
    usb_serial_jtag_driver_config_t cfg = {
        .tx_buffer_size = 4096,
        .rx_buffer_size = 8192,
    };
    if (usb_serial_jtag_driver_install(&cfg) == ESP_OK) {
        s_usb_console = true;
        ESP_LOGI(TAG, "USB-Serial-JTAG console ready");
    } else {
        ESP_LOGW(TAG, "USB-Serial-JTAG install failed; fallback to UART stdin/stdout");
    }
}

static void con_write(const void *data, size_t n) {
    if (n == 0) return;
    fwrite(data, 1, n, stdout);
    fflush(stdout);
    if (s_usb_console) {
        usb_serial_jtag_write_bytes(data, n, pdMS_TO_TICKS(1000));
    }
}

#ifdef KM_BENCH
/* 遥测模块只通过回调写控制台，不直接依赖 con_write。 */
static int tel_write(const char *buf, size_t n)
{
    con_write(buf, n);
    return 0;
}
#endif

static void con_printf(const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    con_write(buf, strlen(buf));
}

/* 读取 n 字节原始数据（上传模式用）；返回实际字节数。 */
static int con_read_raw(uint8_t *buf, int n, int timeout_ms) {
    int got = 0;
    while (got < n) {
        int r = 0;
        if (s_usb_console) {
            r = usb_serial_jtag_read_bytes(buf + got, (uint32_t)(n - got),
                                           pdMS_TO_TICKS(timeout_ms));
        } else {
            int c = fgetc(stdin);
            if (c >= 0) { buf[got++] = (uint8_t)c; r = 1; }
            else vTaskDelay(pdMS_TO_TICKS(10));
        }
        if (r > 0) got += r;
        else break;
    }
    return got;
}

/* 读一行文本（去掉 \r\n），超时返回 0。 */
static int con_read_line(char *line, int cap) {
    int n = 0;
    while (n < cap - 1) {
        uint8_t c = 0;
        int r = con_read_raw(&c, 1, 200);
        if (r <= 0) {
            if (n == 0) return 0;
            continue;
        }
        if (c == '\n' || c == '\r') {
            if (n == 0) continue;
            break;
        }
        line[n++] = (char)c;
    }
    line[n] = '\0';
    return n;
}

/* ---------------- 模型装载 ---------------- */

static bool mount_sd(void) {
    esp_vfs_fat_sdmmc_mount_config_t mcfg = {
        .format_if_mount_failed = false,
        .max_files = 4,
        .allocation_unit_size = 16 * 1024,
    };
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    bsp_sd_apply(&host, &slot);   /* 板级引脚/频率/线数全部来自 BSP */
    esp_err_t err = ESP_FAIL;
    for (int attempt = 0; attempt < 3; attempt++) {
        err = esp_vfs_fat_sdmmc_mount("/sdcard", &host, &slot, &mcfg, &s_card);
        if (err == ESP_OK) break;
        con_printf("SD mount attempt %d failed: %s\n", attempt + 1, esp_err_to_name(err));
        ESP_LOGW(TAG, "SD mount attempt %d failed: %s", attempt + 1, esp_err_to_name(err));
        vTaskDelay(pdMS_TO_TICKS(200));
    }
    if (err != ESP_OK) {
        con_printf("SD mount failed: %s\n", esp_err_to_name(err));
        ESP_LOGE(TAG, "SD mount failed: %s", esp_err_to_name(err));
        return false;
    }
    con_printf("SD mounted, %llu MB\n", (unsigned long long)(s_card->csd.capacity) / 2048);
    ESP_LOGI(TAG, "SD mounted, %llu MB", (unsigned long long)(s_card->csd.capacity) / 2048);
    ESP_LOGI(TAG, "PSRAM free after SD mount: %u B", (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    return true;
}

/* ---------------- SD 读路径探针（仅 measure 构建） ----------------
 * 同一个文件读同样多字节，只改目标内存/分块大小，用来判断 1.44 MB/s 的瓶颈
 * 在 SD 协商速率、FATFS 分块，还是"目标缓冲在 PSRAM 导致逐扇区 bounce"。
 */
#ifdef KM_SD_PROBE
static double probe_read(const char *tag, size_t chunk, size_t total, bool internal)
{
    uint8_t *buf = internal
        ? heap_caps_malloc(chunk, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
        : heap_caps_malloc(chunk, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) {
        con_printf("sdprobe %s: alloc %u failed\n", tag, (unsigned)chunk);
        return -1.0;
    }
    FILE *f = fopen(bsp_board()->model_path, "rb");
    if (!f) {
        heap_caps_free(buf);
        con_printf("sdprobe %s: open failed\n", tag);
        return -1.0;
    }
    int64_t t0 = esp_timer_get_time();
    size_t rd = 0;
    while (rd < total) {
        size_t want = total - rd;
        if (want > chunk) want = chunk;
        size_t got = fread(buf, 1, want, f);
        if (got != want) break;
        rd += got;
    }
    int64_t dt = esp_timer_get_time() - t0;
    fclose(f);
    heap_caps_free(buf);
    double mbps = (dt > 0) ? ((double)rd / 1e6) / ((double)dt / 1e6) : 0.0;
    con_printf("sdprobe %-18s chunk=%5uK buf=%s  %u KiB in %lld ms => %.2f MB/s\n",
               tag, (unsigned)(chunk / 1024), internal ? "int  " : "psram",
               (unsigned)(rd / 1024), (long long)(dt / 1000), mbps);
    return mbps;
}

static void probe_fatfs_direct(size_t chunk, size_t total);

static void sd_probe(void)
{
    const size_t MB4 = 4u * 1024u * 1024u;
    con_printf("\n=== SD read probe (4 MiB each) ===\n");
    con_printf("card: max_freq=%u kHz, sector_size=%u, capacity=%llu MiB\n",
               (unsigned)s_card->max_freq_khz, (unsigned)s_card->csd.sector_size,
               (unsigned long long)(s_card->csd.capacity / 2048));
    probe_read("int/64K",  64u * 1024u,       MB4, true);
    probe_read("psram/64K", 64u * 1024u,      MB4, false);
    probe_read("psram/1M", 1024u * 1024u,     MB4, false);
    probe_fatfs_direct(64u * 1024u, MB4);
    probe_fatfs_direct(4u * 1024u,  MB4);

    /* BPB：卷的扇区/簇大小，决定 FATFS 每次能批量几个扇区 */
    {
        uint8_t *bs = (uint8_t *)heap_caps_malloc(512, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (bs && sdmmc_read_sectors(s_card, bs, 0, 1) == ESP_OK) {
            uint16_t bpsec = (uint16_t)(bs[11] | (bs[12] << 8));
            con_printf("sdprobe BPB: bytes/sector=%u sectors/cluster=%u\n",
                       (unsigned)bpsec, (unsigned)bs[13]);
        }
        if (bs) heap_caps_free(bs);
    }

    /* 绕过 FATFS：直接多扇区读，判断瓶颈在卡/驱动还是在文件系统层 */
    const size_t CH = 64u * 1024u;
    uint8_t *buf = (uint8_t *)heap_caps_malloc(CH, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (buf) {
        int64_t t0 = esp_timer_get_time();
        size_t done = 0;
        for (size_t off = 0; off < MB4; off += CH) {
            if (sdmmc_read_sectors(s_card, buf, 0x2000 + (uint32_t)(off / 512), (uint32_t)(CH / 512)) != ESP_OK) {
                break;
            }
            done += CH;
        }
        int64_t dt = esp_timer_get_time() - t0;
        con_printf("sdprobe raw-64K(bypass fs)  %u KiB in %lld ms => %.2f MB/s\n",
                   (unsigned)(done / 1024), (long long)(dt / 1000),
                   (dt > 0) ? ((double)done / 1e6) / ((double)dt / 1e6) : 0.0);
        heap_caps_free(buf);
    }
    con_printf("=== probe done ===\n\n");
}
#endif

#ifdef KM_SD_PROBE
#include "ff.h"

/* 直接走 FatFs（绕过 newlib FILE 与 VFS 的 read 包装），判断是谁在把请求拆小。 */
static void probe_fatfs_direct(size_t chunk, size_t total)
{
    /* FIL carries a FF_MAX_SS (4096 B) cache buffer; keep it off the 8 KB main stack. */
    static FIL f;
    FRESULT fr = f_open(&f, "0:/model.kmcu", FA_READ);
    if (fr != FR_OK) {
        con_printf("sdprobe fatfs/%uK: f_open rc=%d\n", (unsigned)(chunk / 1024), (int)fr);
        return;
    }
    uint8_t *buf = heap_caps_malloc(chunk, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!buf) { f_close(&f); return; }
    int64_t t0 = esp_timer_get_time();
    size_t done = 0;
    while (done < total) {
        UINT br = 0;
        if (f_read(&f, buf, (UINT)chunk, &br) != FR_OK || br == 0) break;
        done += br;
    }
    int64_t dt = esp_timer_get_time() - t0;
    f_close(&f);
    heap_caps_free(buf);
    con_printf("sdprobe fatfs-direct/%uK  %u KiB in %lld ms => %.2f MB/s\n",
               (unsigned)(chunk / 1024), (unsigned)(done / 1024), (long long)(dt / 1000),
               (dt > 0) ? ((double)done / 1e6) / ((double)dt / 1e6) : 0.0);
}
#endif

static bool load_model_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        con_printf("model open failed: %s\n", path);
        ESP_LOGE(TAG, "open %s failed", path);
        return false;
    }
    /* newlib 的 FILE 缓冲默认只有 ~1 KB，会把 64 KiB 的请求拆成一次次 1 KB 的 VFS read，
     * 实测把 28.6 MB 的加载从 ~2.6 s 拖到 ~19.6 s（见 docs/SD-READ-PATH.md）。
     * 注意不能简单设成无缓冲：那会让 SD 的 DMA 直接落到 PSRAM 目标缓冲区并卡死，
     * 所以给 stdio 一个 64 KiB 的**内部 RAM** 缓冲，由它负责最后一次 memcpy。
     * 关闭 KM_SD_FAST_READ 即回到论文态（默认 1 KB 缓冲 / ~19.9 s 加载）。 */
#if defined(KM_SD_FAST_READ)
    static uint8_t s_read_buf[64 * 1024];
    setvbuf(f, (char *)s_read_buf, _IOFBF, sizeof(s_read_buf));
#endif
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    con_printf("model size: %ld bytes\n", sz);
    if (sz <= 0) { fclose(f); return false; }

    s_model_buf = NULL;
    s_model_bytes = (size_t)sz;
    int64_t t0 = esp_timer_get_time();
    s_model_buf = (uint8_t *)heap_caps_malloc((size_t)sz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_model_buf) {
        con_printf("PSRAM alloc failed, fallback internal\n");
        s_model_buf = (uint8_t *)heap_caps_malloc((size_t)sz, MALLOC_CAP_DEFAULT);
    }
    if (!s_model_buf) {
        con_printf("no memory for model (%ld bytes)\n", sz);
        ESP_LOGE(TAG, "not enough memory for model (%ld bytes)", sz);
        fclose(f);
        return false;
    }
    con_printf("model buffer: %p\n", s_model_buf);
    ESP_LOGI(TAG, "PSRAM free after model alloc: %u B", (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    size_t rd = 0;
    const size_t CHUNK = 1024 * 1024;
    while (rd < (size_t)sz) {
        size_t want = (size_t)sz - rd;
        if (want > CHUNK) want = CHUNK;
        size_t got = fread(s_model_buf + rd, 1, want, f);
        if (got != want) {
            con_printf("read short at %u (%u/%u)\n", (unsigned)rd, (unsigned)got, (unsigned)want);
            break;
        }
        rd += got;
        if ((rd % (8 * 1024 * 1024)) == 0) {
            con_printf("read %u MB\n", (unsigned)(rd / (1024 * 1024)));
        }
    }
    fclose(f);
    con_printf("model read done: %u/%ld, %lld ms\n", (unsigned)rd, sz,
               (long long)((esp_timer_get_time() - t0) / 1000));
    if (rd != (size_t)sz) {
        ESP_LOGE(TAG, "short read: %u/%ld", (unsigned)rd, sz);
        return false;
    }
    ESP_LOGI(TAG, "model loaded: %ld bytes in %lld ms", sz,
             (long long)((esp_timer_get_time() - t0) / 1000));
    return true;
}

static char s_kernel_err[128];   /* kernel_init 失败原因，供故障模式打印 */

static bool kernel_init(void) {
    memcpy(&s_n_tensors, s_model_buf + 52, 4);
    s_tensors = (km_tensor_t *)heap_caps_calloc((size_t)s_n_tensors, sizeof(km_tensor_t),
                                                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!s_tensors) {
        snprintf(s_kernel_err, sizeof(s_kernel_err), "no internal RAM for %u tensor descriptors",
                 (unsigned)s_n_tensors);
        return false;
    }
    memset(&s_model, 0, sizeof(s_model));
    s_model.tensors = s_tensors;
    km_err_t err;
    if (km_open(&s_model, s_model_buf, &err) != 0) {
        snprintf(s_kernel_err, sizeof(s_kernel_err), "km_open: %.100s", err.buf);
        ESP_LOGE(TAG, "km_open: %s", err.buf);
        return false;
    }
    const km_arch_t *A = &s_model.arch;
    ESP_LOGI(TAG, "arch: layers=%u dim=%u nh=%u nkv=%u hd=%u ffn=%u vocab=%u ctx=%u",
             A->n_layers, A->dim, A->n_heads, A->n_kv_heads, A->head_dim,
             A->ffn_dim, A->vocab_size, A->max_seq);

    s_arena_size = km_fast_bytes(&s_model);
    /* ---- 静态张量内存规划：内部 RAM 一块、PSRAM 一块，boot 期一次划分 ----
     * 以前是 4 次内部 + 2 次 PSRAM 分配（arena / fast / scratch / tensors / KV），
     * 现在 internal 只留一块（arena+fast+scratch），KV 的 K 与 V 合成一块。 */
    const size_t scratch_bytes = km_scratch_bytes(A);
    const size_t fast_bytes = (size_t)s_n_tensors * sizeof(km_ft_t);
    const size_t arena_al = (s_arena_size + 15u) & ~(size_t)15u;
    const size_t fast_al = (fast_bytes + 15u) & ~(size_t)15u;
    const size_t scratch_al = (scratch_bytes + 15u) & ~(size_t)15u;
    const size_t int_total = arena_al + fast_al + scratch_al;

    uint8_t *int_blk = (uint8_t *)heap_caps_malloc(int_total, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!int_blk) {
        ESP_LOGE(TAG, "internal plan alloc failed (%u B)", (unsigned)int_total);
        return false;
    }
    s_arena = int_blk;
    s_fast.t = (km_ft_t *)(int_blk + arena_al);
    s_scratch = (float *)(int_blk + arena_al + fast_al);
    memset(s_fast.t, 0, fast_bytes);          /* 原先由 calloc 保证零初始化 */
    s_arena_size = arena_al;

    km_fast_build(&s_model, &s_fast, s_arena, s_arena_size);
    ESP_LOGI(TAG, "packed weights ready (arena=%u B), PSRAM free=%u B", (unsigned)s_arena_size,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    uint32_t ctx = bsp_board()->ctx_tokens;
#ifdef KM_CTX_OVERRIDE
    ctx = (uint32_t)KM_CTX_OVERRIDE;
#endif
    if (ctx > A->max_seq) ctx = A->max_seq;
    const size_t kv_elems = (size_t)A->n_layers * ctx * A->n_kv_heads * A->head_dim;
#if defined(KM_KV_FP32)
    const size_t kv_elem = sizeof(float);
#else
    const size_t kv_elem = sizeof(uint16_t);
#endif
    /* K 与 V 一次分配、静态切分 */
    uint8_t *kv_blk = (uint8_t *)heap_caps_calloc(2u * kv_elems, kv_elem,
                                                  MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!kv_blk) {
        ESP_LOGE(TAG, "KV plan alloc failed (%u B)", (unsigned)(2u * kv_elems * kv_elem));
        return false;
    }
    s_kcache = (float *)kv_blk;
    s_vcache = (float *)(kv_blk + kv_elems * kv_elem);

    km_state_init(&s_state, A, ctx, s_kcache, s_vcache, s_scratch);
    con_printf("memplan: internal=%u B (arena %u + fast %u + scratch %u), kv=%u B one block\n",
               (unsigned)int_total, (unsigned)arena_al, (unsigned)fast_al, (unsigned)scratch_al,
               (unsigned)(2u * kv_elems * kv_elem));
    con_printf("memplan: free_int=%u largest_int=%u free_psram=%u largest_psram=%u\n",
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
    ESP_LOGI(TAG, "KV ctx=%u tokens, PSRAM free=%u B after KV", (unsigned)ctx,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
#ifdef KM_BENCH
    tel_init(A->n_layers, A->n_kv_heads, A->head_dim, ctx, s_model_bytes);
    tel_set_writer(tel_write);
#endif
    return true;
}

/* ---------------- 上传模式（USB-Serial-JTAG 原始字节） ----------------
 * 协议（PC 端 tools/p4_upload.py）：
 *   固件: "MMUP1\n"（每次进入上传模式后等待命令）
 *   PC:  "PUT <filename> <size>\n"；固件: "READY\n"，随后 PC 发送 size 字节；固件写入后 "DONE\n"
 *   PC:  "END\n"；固件: "BYE\n" 然后重启
 */
static void upload_mode(void) {
    con_printf("MMUP1\n");
    ESP_LOGI(TAG, "upload mode ready");
    char cmd[192];
    for (;;) {
        int n = con_read_line(cmd, sizeof(cmd));
        if (n <= 0) continue;
        if (strncmp(cmd, "PUT ", 4) == 0) {
            char name[80];
            long size = 0;
            if (sscanf(cmd + 4, "%79s %ld", name, &size) != 2 || size <= 0) {
                con_printf("ERR\n");
                continue;
            }
            char path[128];
            snprintf(path, sizeof(path), "/sdcard/%s", name);
            FILE *f = fopen(path, "wb");
            if (!f) {
                con_printf("ERR\n");
                continue;
            }
            con_printf("READY\n");
            static uint8_t buf[8192];
            long remain = size;
            bool ok = true;
            while (remain > 0) {
                int want = remain > (long)sizeof(buf) ? (int)sizeof(buf) : (int)remain;
                int got = 0;
                while (got < want) {
                    int r = con_read_raw(buf + got, want - got, 5000);
                    if (r <= 0) break;
                    got += r;
                }
                if (got != want) {
                    ESP_LOGE(TAG, "upload read short: %d/%d", got, want);
                    ok = false;
                    break;
                }
                if (fwrite(buf, 1, (size_t)got, f) != (size_t)got) {
                    ESP_LOGE(TAG, "fwrite failed (errno=%d)", errno);
                    ok = false;
                    break;
                }
                con_write(".", 1);   /* flow-control ack: one byte per chunk */
                remain -= got;
            }
            fclose(f);
            if (ok) {
                con_printf("DONE\n");
                ESP_LOGI(TAG, "uploaded %s (%ld bytes)", name, size);
            } else {
                remove(path);
                con_printf("ERR\n");
                ESP_LOGE(TAG, "upload failed for %s", name);
            }
        } else if (strcmp(cmd, "END") == 0) {
            con_printf("BYE\n");
            vTaskDelay(pdMS_TO_TICKS(300));
            esp_restart();
        } else {
            con_printf("ERR\n");
        }
    }
}

/* ---------------- 对话 ---------------- */

static float s_temp = 0.8f;
static uint32_t s_rng = 0x12345678u;
static int s_max_new = 64;

static uint32_t rng_next(void) {
    s_rng = s_rng * 1664525u + 1013904223u;
    return s_rng;
}

static int pick_topk(const int *ids, const float *vals, int n) {
    if (n <= 0) return -1;
    if (n > 8) n = 8;
    if (s_temp <= 0.001f) return ids[0];
    float p[8];
    const float mx = vals[0];
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        p[i] = expf((vals[i] - mx) / s_temp);
        sum += p[i];
    }
    if (sum <= 0.0) return ids[0];
    double r = ((double)(rng_next() & 0xFFFFFFu) / 16777216.0) * sum;
    for (int i = 0; i < n; i++) {
        r -= p[i];
        if (r <= 0.0) return ids[i];
    }
    return ids[n - 1];
}

static void reset_state(void) {
    const km_arch_t *A = &s_model.arch;
    km_state_init(&s_state, A, s_state.n_ctx, s_kcache, s_vcache, s_scratch);
}

/* KV 边界保护：上下文写满前重置，避免越界写（长对话、多次 /ids、超长 prompt）。
 * 返回 false 表示即使重置也放不下（need 超过 ctx 容量），调用方应拒绝本次请求。 */
static bool ensure_ctx(int need)
{
    if (need < 0) return false;
    if ((uint32_t)need > s_state.n_ctx) {
        con_printf("ctx need %d > capacity %u, refused\n", need, (unsigned)s_state.n_ctx);
        return false;
    }
    if (s_state.pos + (uint32_t)need > s_state.n_ctx) {
        con_printf("ctx full (%u/%u), resetting\n", (unsigned)s_state.pos, (unsigned)s_state.n_ctx);
        reset_state();
    }
    return true;
}

static int run_ids(const int *ids, int n, int max_new) {
    if (!ensure_ctx(n + (max_new > 0 ? max_new : 0) + 1)) return -1;
    int ids_out[8];
    float vals_out[8];
    int last = -1;
    int64_t t0 = esp_timer_get_time();
    for (int i = 0; i < n; i++) {
        last = km_decode_step(&s_model, &s_fast, &s_state, ids[i], NULL,
                              ids_out, vals_out, 8, NULL, NULL, NULL, 0);
        if (last < 0) { ESP_LOGE(TAG, "decode failed (pos=%d)", i); return -1; }
    }
    int64_t t1 = esp_timer_get_time();
    con_printf("Assistant: ");
    int next = pick_topk(ids_out, vals_out, 8);
    int gen = 0;
    while (gen < max_new && next >= 0) {
        if (next == mm_tok_eos()) break;
        char piece[64];
        if (mm_tok_decode(&next, 1, piece, sizeof(piece)) > 0) {
            con_write(piece, strlen(piece));
        } else {
            con_printf("[%d]", next);
        }
        gen++;
        last = km_decode_step(&s_model, &s_fast, &s_state, next, NULL,
                              ids_out, vals_out, 8, NULL, NULL, NULL, 0);
        if (last < 0) break;
        next = pick_topk(ids_out, vals_out, 8);
    }
    int64_t t2 = esp_timer_get_time();
    con_printf("\n");
    ESP_LOGI(TAG, "prompt %d tok: %.0f ms; %d new tok: %.0f ms/tok (%.2f tok/s, temp=%.2f)",
             n, (t1 - t0) / 1000.0, gen, (t2 - t1) / 1000.0 / (gen > 0 ? gen : 1),
             1000.0 * gen / (double)((t2 - t1) > 0 ? (t2 - t1) : 1), (double)s_temp);
    return 0;
}

static int chat_text(const char *text) {
    const char *prefix = "<|im_start|>user\n";
    const char *suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    static int ids[512];
    int n = 0;
    int r = mm_tok_encode(prefix, ids + n, (int)(sizeof(ids) / sizeof(ids[0])) - n);
    if (r < 0) { con_printf("tokenizer not loaded\n"); return -1; }
    n += r;
    r = mm_tok_encode(text, ids + n, (int)(sizeof(ids) / sizeof(ids[0])) - n);
    if (r < 0) return -1;
    n += r;
    r = mm_tok_encode(suffix, ids + n, (int)(sizeof(ids) / sizeof(ids[0])) - n);
    if (r < 0) return -1;
    n += r;
    return run_ids(ids, n, s_max_new);
}

static void bench_decode(int steps) {
    int ids_out[8];
    float vals_out[8];
    if (steps <= 0 || steps > 64) steps = 8;
#ifdef KM_BENCH
    g_km_gemv_cycles = 0;
    uint32_t tc0 = (uint32_t)esp_cpu_get_cycle_count();
#endif
    static int64_t step_us[64];
#ifdef KM_BENCH
    tel_begin_run();
#endif
    int64_t t0 = esp_timer_get_time();
    for (int i = 0; i < steps; i++) {
        int64_t ts = esp_timer_get_time();
        km_decode_step(&s_model, &s_fast, &s_state, 1, NULL, ids_out, vals_out, 8, NULL, NULL, NULL, 0);
        step_us[i] = esp_timer_get_time() - ts;
#ifdef KM_BENCH
        tel_step((uint32_t)s_state.pos, step_us[i], TEL_PHASE_BENCH);
#endif
    }
    int64_t dt = esp_timer_get_time() - t0;
#ifdef KM_MEASURE
    for (int i = 0; i < steps; i++) con_printf("STEPUS %d %lld\n", i, (long long)step_us[i]);
#endif
    double ms_tok = (double)dt / 1000.0 / steps;
    con_printf("bench: %d steps in %.1f ms => %.2f ms/token (%.3f tok/s)\n",
               steps, dt / 1000.0, ms_tok, 1000.0 / ms_tok);
#ifdef KM_BENCH
    uint64_t total_cycles = (uint64_t)dt * 360ULL;  /* dt us * 360 MHz */
    double gemv_ms = (double)g_km_gemv_cycles / 360000.0;  /* 360 MHz */
    double r = total_cycles ? ((double)g_km_gemv_cycles / (double)total_cycles) : 0.0;
    double mb_s = (s_model_bytes && gemv_ms > 0.0)
                  ? ((double)s_model_bytes / 1e6) / (gemv_ms / 1000.0) : 0.0;
    con_printf("bench: gemv=%.1f ms, %.2f ms/token, r=%.3f, weight_MBps=%.1f\n",
               gemv_ms, gemv_ms / steps, r, mb_s);
#endif
#ifdef KM_BENCH
    /* 打印放在整轮结束后，避免这一路 200 B/行 × UART 115200 的开销混进被测区间。 */
    tel_flush(TEL_BUILD_TAG);
#endif
    reset_state();
}

#ifdef KM_BENCH
/* 在指定核上跑一次 bench：论文侧建议"把 /bench 固定到 gen 的核，或两核都报"。
 * 任务在计时之外创建，单次运行，跑完自删；记录里的 core 字段就是实际核。 */
static volatile bool s_bench_done;

static void bench_on_core_task(void *arg)
{
    bench_decode((int)(intptr_t)arg);
    s_bench_done = true;
    vTaskDelete(NULL);
}

static void bench_on_core(int core, int steps)
{
    if (core < 0 || core >= CONFIG_FREERTOS_NUMBER_OF_CORES) {
        con_printf("core must be 0..%d\n", CONFIG_FREERTOS_NUMBER_OF_CORES - 1);
        return;
    }
    s_bench_done = false;
    BaseType_t ok = xTaskCreatePinnedToCore(bench_on_core_task, "bench", 8192,
                                            (void *)(intptr_t)steps, 2, NULL, core);
    if (ok != pdPASS) {
        con_printf("bench task create failed\n");
        return;
    }
    while (!s_bench_done) {
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}
#endif

/* ---------------- 分配计数器（D3 缺口：真正的 malloc 计数） ----------------
 * 用链接器 --wrap 把分配/释放调用接到计数上；只有测量版编译进来。
 */
#if defined(KM_MEASURE)
extern void *__real_malloc(size_t);
extern void *__real_calloc(size_t, size_t);
extern void *__real_realloc(void *, size_t);
extern void  __real_free(void *);
extern void *__real_heap_caps_malloc(size_t, uint32_t);
extern void *__real_heap_caps_calloc(size_t, size_t, uint32_t);
extern void  __real_heap_caps_free(void *);

volatile uint32_t g_alloc_cnt[5];   /* malloc calloc realloc free heap_caps */

void *__wrap_malloc(size_t n) { g_alloc_cnt[0]++; return __real_malloc(n); }
void *__wrap_calloc(size_t n, size_t s) { g_alloc_cnt[1]++; return __real_calloc(n, s); }
void *__wrap_realloc(void *p, size_t n) { g_alloc_cnt[2]++; return __real_realloc(p, n); }
void  __wrap_free(void *p) { g_alloc_cnt[3]++; __real_free(p); }
void *__wrap_heap_caps_malloc(size_t n, uint32_t caps) { g_alloc_cnt[4]++; return __real_heap_caps_malloc(n, caps); }
void *__wrap_heap_caps_calloc(size_t n, size_t s, uint32_t caps) { g_alloc_cnt[4]++; return __real_heap_caps_calloc(n, s, caps); }
void  __wrap_heap_caps_free(void *p) { g_alloc_cnt[4]++; __real_heap_caps_free(p); }
#endif
/* D2：运行期任务拓扑快照（名称/优先级/状态/栈余量）。两种构建都可用。
 * 亲和性不在 TaskStatus_t 里，也不在 IDF FreeRTOS 的公开 API 上；
 * 该列由构造方式（pinned 参数）与 /benchc 的 core 字段间接证明。 */
static void tasks_dump(void)
{
    static TaskStatus_t st[32];
    uint32_t total = 0;
    UBaseType_t n = uxTaskGetSystemState(st, (UBaseType_t)(sizeof(st) / sizeof(st[0])), &total);
    con_printf("TASKS n=%u switches in=%u out=%u\n", (unsigned)n,
               (unsigned)km_trace_switches_in(), (unsigned)km_trace_switches_out());
#if defined(CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS)
    /* 每任务 CPU 占比（FreeRTOS 运行期统计，时钟 = esp_timer） */
    uint64_t sum = 0;
    for (UBaseType_t i = 0; i < n; i++) sum += (uint64_t)st[i].ulRunTimeCounter;
    for (UBaseType_t i = 0; i < n; i++) {
        double pct = sum ? 100.0 * (double)st[i].ulRunTimeCounter / (double)sum : 0.0;
        con_printf("  %-14s prio=%u state=%u stack_free=%u cpu=%.1f%%\n",
                   st[i].pcTaskName, (unsigned)st[i].uxCurrentPriority,
                   (unsigned)st[i].eCurrentState,
                   (unsigned)st[i].usStackHighWaterMark, pct);
    }
    con_printf("TASKS counted_total=%llu us\n", (unsigned long long)sum);
#else
    for (UBaseType_t i = 0; i < n; i++) {
        con_printf("  %-14s prio=%u state=%u stack_free=%u\n",
                   st[i].pcTaskName, (unsigned)st[i].uxCurrentPriority,
                   (unsigned)st[i].eCurrentState,
                   (unsigned)st[i].usStackHighWaterMark);
    }
#endif
}

/* ---------------- 测量模式（-DKM_MEASURE）：串口命令 bench / ppl / rules / replace ---------------- */
#ifdef KM_MEASURE
#include "measure_data.h"

extern int   g_ce_enable, g_ce_target;
extern float g_ce_target_logit, g_ce_max, g_ce_lse;

static void ce_eval_win(int per, int windows) {
    if (per < 8) per = 96;
    int maxw = MEASURE_N_IDS / per;
    if (windows <= 0 || windows > maxw) windows = maxw;
    double all = 0.0; int alln = 0;
    for (int w = 0; w < windows; w++) {
        int start = w * per, end = start + per;
        reset_state();
        double sum = 0.0; int cnt = 0;
        for (int i = start; i < end - 1; i++) {
            g_ce_enable = 1;
            g_ce_max = -1e30f; g_ce_lse = 0.0f; g_ce_target_logit = 0.0f;
            g_ce_target = MEASURE_IDS[i + 1];
            km_decode_step(&s_model, &s_fast, &s_state, MEASURE_IDS[i], NULL,
                           NULL, NULL, 0, NULL, NULL, NULL, 0);
            g_ce_enable = 0;
            double ce = log((double)g_ce_lse) + (double)g_ce_max - (double)g_ce_target_logit;
            sum += ce; cnt++;
        }
        con_printf("CE win=%d tokens=%d ce=%.6f ppl=%.4f\n", w, cnt, sum / cnt, exp(sum / cnt));
        all += sum; alln += cnt;
    }
    con_printf("CE mean ce=%.6f ppl=%.4f tokens=%d\n", all / alln, exp(all / alln), alln);
}

static void ce_eval(int windows) {
    ce_eval_win(96, windows);
}

/* 在指定核上求 CE：用于验证"只在 core1 启用流水线"的那条生产路径。 */
static volatile bool s_ppl_done;

static void ppl_on_core_task(void *arg)
{
    ce_eval((int)(intptr_t)arg);
    s_ppl_done = true;
    vTaskDelete(NULL);
}

static void ppl_on_core(int core, int windows)
{
    if (core < 0 || core >= CONFIG_FREERTOS_NUMBER_OF_CORES) {
        con_printf("core must be 0..%d\n", CONFIG_FREERTOS_NUMBER_OF_CORES - 1);
        return;
    }
    s_ppl_done = false;
    BaseType_t ok = xTaskCreatePinnedToCore(ppl_on_core_task, "ppl", 8192,
                                            (void *)(intptr_t)windows, 2, NULL, core);
    if (ok != pdPASS) {
        con_printf("ppl task create failed\n");
        return;
    }
    while (!s_ppl_done) {
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

static void gen_reply(const char *user, int max_new) {
    static const char *pre  = "<|im_start|>user\n";
    static const char *post = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    static int ids[512];
    int n = mm_tok_encode(pre, ids, 512);
    if (n <= 0) return;
    int r = mm_tok_encode(user, ids + n, 512 - n);
    if (r <= 0) return;
    n += r;
    r = mm_tok_encode(post, ids + n, 512 - n);
    if (r <= 0) return;
    n += r;
    reset_state();
    int ids_out[8]; float vals[8];
    for (int i = 0; i < n; i++) {
        if (km_decode_step(&s_model, &s_fast, &s_state, ids[i], NULL,
                           ids_out, vals, 8, NULL, NULL, NULL, 0) < 0) return;
    }
    s_temp = 0.0f;
    int next = pick_topk(ids_out, vals, 8);
    char out[512]; int len = 0; out[0] = 0;
    int generated = 0;
    for (int g = 0; g < max_new; g++) {
        if (next < 0 || next == mm_tok_eos()) break;
        char piece[64];
        int pl = mm_tok_decode(&next, 1, piece, sizeof(piece));
        if (pl > 0 && len + pl < (int)sizeof(out) - 1) {
            memcpy(out + len, piece, pl); len += pl; out[len] = 0;
            generated++;
        }
        if (km_decode_step(&s_model, &s_fast, &s_state, next, NULL,
                           ids_out, vals, 8, NULL, NULL, NULL, 0) < 0) break;
        next = pick_topk(ids_out, vals, 8);
    }
    /* trim incomplete UTF-8 tail, then mark truncation with an ellipsis */
    int cut = len;
    while (cut > 0 && (((unsigned char)out[cut - 1] & 0xC0) == 0x80)) cut--;
    if (cut > 0) {
        unsigned char lead = (unsigned char)out[cut - 1];
        int need = (lead < 0x80) ? 1 : ((lead & 0xE0) == 0xC0) ? 2
                 : ((lead & 0xF0) == 0xE0) ? 3 : ((lead & 0xF8) == 0xF0) ? 4 : 1;
        if (len - (cut - 1) < need) cut--;
    }
    if (cut < 0) cut = 0;
    out[cut] = 0;
    len = cut;
    if (len == 0) { memcpy(out, "……", 7); len = 6; }
    else if (generated >= max_new) {
        if (len + 6 < (int)sizeof(out)) { memcpy(out + len, "……", 6); len += 6; out[len] = 0; }
    }
    con_printf("%s", out);
}

static void rules_eval(void) {
    for (int i = 0; i < MEASURE_N_PROMPTS; i++) {
        con_printf("RULE_BEGIN %d\nPROMPT: %s\nRESP: ", i + 1, MEASURE_PROMPTS[i]);
        gen_reply(MEASURE_PROMPTS[i], 32);
        con_printf("\nRULE_END %d\n", i + 1);
    }
    con_printf("RULES_DONE %d\n", MEASURE_N_PROMPTS);
}

static void bw_test(void) {
    const size_t N = 1u * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)heap_caps_malloc(N, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) { con_printf("bw: alloc fail\n"); return; }
    memset(buf, 0x5a, N);
    int64_t t0 = esp_timer_get_time();
    volatile uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    const uint32_t *w = (const uint32_t *)buf;
    for (size_t i = 0; i < N / 16; i++) {
        a0 += w[4 * i]; a1 += w[4 * i + 1];
        a2 += w[4 * i + 2]; a3 += w[4 * i + 3];
    }
    volatile uint32_t acc = a0 + a1 + a2 + a3;
    int64_t dt = esp_timer_get_time() - t0;
    double mbps = (double)N / 1e6 / ((double)dt / 1e6);
    con_printf("bw: %u MB in %lld us => %.1f MB/s (sum=%u)\n",
               (unsigned)(N >> 20), (long long)dt, mbps, (unsigned)acc);
    heap_caps_free(buf);
}

/* ---------------- 可行性微基准（8 预取 / 9 双核 之前的信息收集） ----------------
 * 只测量，不改内核。结果决定是否值得改 pk_gemv。
 */
#ifdef KM_MEASURE
#include "esp_async_memcpy.h"
#include "freertos/semphr.h"

static SemaphoreHandle_t s_dma_sem;

static bool IRAM_ATTR dma_cb(async_memcpy_handle_t mcp, async_memcpy_event_t *evt, void *arg)
{
    (void)mcp; (void)evt;
    BaseType_t hp = pdFALSE;
    xSemaphoreGiveFromISR(s_dma_sem, &hp);
    return hp == pdTRUE;
}

/* CPU memcpy 与 AXI-GDMA 的 PSRAM→内部 RAM 吞吐 */
static void dma_probe(void)
{
    const size_t CH = 64u * 1024u;
    const size_t TOTAL = 8u * 1024u * 1024u;
    const size_t N = TOTAL / CH;

    uint8_t *src = heap_caps_malloc(CH, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    uint8_t *dst = heap_caps_malloc(CH, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!src || !dst) { con_printf("dma probe: alloc failed\n"); if (src) heap_caps_free(src); if (dst) heap_caps_free(dst); return; }
    memset(src, 0x5a, CH);

    int64_t t0 = esp_timer_get_time();
    for (size_t i = 0; i < N; i++) memcpy(dst, src, CH);
    int64_t dt = esp_timer_get_time() - t0;
    con_printf("dmaprobe cpu-memcpy   %u KiB in %lld ms => %.2f MB/s\n",
               (unsigned)(TOTAL / 1024), (long long)(dt / 1000), (dt > 0) ? (TOTAL / 1e6) / (dt / 1e6) : 0.0);

    async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();
    async_memcpy_handle_t h = NULL;
    esp_err_t e = esp_async_memcpy_install_gdma_axi(&cfg, &h);
    if (e != ESP_OK) {
        con_printf("dmaprobe install axi failed (%s), trying ahb\n", esp_err_to_name(e));
        e = esp_async_memcpy_install_gdma_ahb(&cfg, &h);
    }
    if (e != ESP_OK || !h) {
        con_printf("dmaprobe async install failed (%s)\n", esp_err_to_name(e));
        heap_caps_free(src); heap_caps_free(dst);
        return;
    }
    s_dma_sem = xSemaphoreCreateCounting(8, 0);
    if (!s_dma_sem) { con_printf("dmaprobe sem failed\n"); esp_async_memcpy_uninstall(h); heap_caps_free(src); heap_caps_free(dst); return; }

    t0 = esp_timer_get_time();
    for (size_t i = 0; i < N; i++) {
        while (esp_async_memcpy(h, dst, src, CH, dma_cb, NULL) != ESP_OK) {
            /* 队列满：等一个完成再试 */
            xSemaphoreTake(s_dma_sem, portMAX_DELAY);
        }
    }
    while (xSemaphoreTake(s_dma_sem, 0) == pdTRUE) { }   /* 清残留（不应有） */
    dt = esp_timer_get_time() - t0;
    con_printf("dmaprobe async-m2m    %u KiB in %lld ms => %.2f MB/s\n",
               (unsigned)(TOTAL / 1024), (long long)(dt / 1000), (dt > 0) ? (TOTAL / 1e6) / (dt / 1e6) : 0.0);

    esp_async_memcpy_uninstall(h);
    vSemaphoreDelete(s_dma_sem);
    s_dma_sem = NULL;
    heap_caps_free(src); heap_caps_free(dst);
}

/* 双核扩展性：数据放内部 RAM、重复多遍 → ALU 受限，贴近真实 GEMV 的"计算占 66%"。
 * 之前那版读 PSRAM 是内存受限，两个核当然没加速（1.00x），不能用来判断内核。
 */
#define TWO_ROWS   64
#define TWO_COLS   1024
#define TWO_REPS   200

static volatile uint32_t s_two_done;
static volatile uint32_t s_two_sum[2];
static int8_t s_alu_data[TWO_ROWS * TWO_COLS];   /* 64 KiB 内部 RAM */
static int16_t s_alu_vec[64];

static uint32_t alu_work(int row_begin, int rows)
{
    int32_t acc = 0;
    for (int rep = 0; rep < TWO_REPS; rep++) {
        for (int r = row_begin; r < row_begin + rows; r++) {
            const int8_t *p = s_alu_data + (size_t)r * TWO_COLS;
            int32_t s = 0;
            for (int j = 0; j < TWO_COLS; j++) s += (int32_t)p[j] * (int32_t)s_alu_vec[j & 63];
            acc += s;
        }
    }
    return (uint32_t)acc;
}

static void two_worker(void *arg)
{
    int half = (int)(intptr_t)arg;
    s_two_sum[half] = alu_work(half * (TWO_ROWS / 2), TWO_ROWS / 2);
    s_two_done++;
    vTaskDelete(NULL);
}

/* 并发性判别：两个 worker 各忙等 200 ms。真并行 ≈200 ms，串行 ≈400 ms。 */
static volatile int s_core_id[2];
static volatile uint32_t s_mem_sink;

static void busy_worker(void *arg)
{
    int idx = (int)(intptr_t)arg;
    s_core_id[idx] = (int)esp_cpu_get_core_id();
    int64_t t0 = esp_timer_get_time();
    while (esp_timer_get_time() - t0 < 200000) { }   /* 200 ms 纯忙等 */
    s_two_done++;
    vTaskDelete(NULL);
}

static void concurrency_probe(void)
{
    s_two_done = 0;
    int64_t t0 = esp_timer_get_time();
    BaseType_t a = xTaskCreatePinnedToCore(busy_worker, "busy0", 3072, (void *)0, 1, NULL, 0);
    BaseType_t b = xTaskCreatePinnedToCore(busy_worker, "busy1", 3072, (void *)1, 1, NULL, 1);
    if (a != pdPASS || b != pdPASS) { con_printf("concprobe: create failed (%d/%d)\n", (int)a, (int)b); return; }
    while (s_two_done < 2) vTaskDelay(pdMS_TO_TICKS(1));
    int64_t dt = esp_timer_get_time() - t0;
    con_printf("concprobe: 2x200ms => %lld ms (parallel if ~200, serial if ~400) cores=%d/%d\n",
               (long long)(dt / 1000), s_core_id[0], s_core_id[1]);
}

/* 内存侧扩展性：两核分别读 PSRAM 不同区段，看带宽是否能翻倍。
 * 这决定"双核 + 预取"的端到端上限。 */
#define MEM_ROWS   2048
#define MEM_COLS   1024

static uint32_t mem_rows(const uint8_t *base, int rows)
{
    int32_t acc = 0;
    for (int r = 0; r < rows; r++) {
        const int8_t *p = (const int8_t *)(base + (size_t)r * MEM_COLS);
        int32_t s = 0;
        for (int j = 0; j < MEM_COLS; j++) s += (int32_t)p[j] * (int32_t)s_alu_vec[j & 63];
        acc += s;
    }
    return (uint32_t)acc;
}

static void mem_worker(void *arg)
{
    int half = (int)(intptr_t)arg;
    size_t base = 2048 + (size_t)half * MEM_ROWS * MEM_COLS;
    s_two_sum[half] = mem_rows(s_model_buf + base, MEM_ROWS);
    s_two_done++;
    vTaskDelete(NULL);
}

static void mem_two_probe(void)
{
    for (int i = 0; i < 64; i++) s_alu_vec[i] = (int16_t)(i * 3 + 1);

    int64_t t0 = esp_timer_get_time();
    s_mem_sink = mem_rows(s_model_buf + 2048, MEM_ROWS * 2);
    int64_t dt1 = esp_timer_get_time() - t0;

    s_two_done = 0;
    t0 = esp_timer_get_time();
    BaseType_t a = xTaskCreatePinnedToCore(mem_worker, "mem0", 4096, (void *)0, 1, NULL, 0);
    BaseType_t b = xTaskCreatePinnedToCore(mem_worker, "mem1", 4096, (void *)1, 1, NULL, 1);
    if (a != pdPASS || b != pdPASS) { con_printf("memtwoprobe: create failed\n"); return; }
    while (s_two_done < 2) vTaskDelay(pdMS_TO_TICKS(1));
    int64_t dt2 = esp_timer_get_time() - t0;

    double mb = (double)MEM_ROWS * 2 * MEM_COLS / 1e6;
    con_printf("memtwoprobe 1-core %lld ms (%.1f MB/s), 2-core %lld ms (%.1f MB/s) => %.2fx\n",
               (long long)(dt1 / 1000), (dt1 > 0) ? mb / (dt1 / 1e6) : 0.0,
               (long long)(dt2 / 1000), (dt2 > 0) ? mb / (dt2 / 1e6) : 0.0,
               (dt2 > 0) ? ((double)dt1 / (double)dt2) : 0.0);
    (void)s_mem_sink;
}

/* 8 的判定实验：异步 DMA 搬 PSRAM→内部 与 CPU 计算能否重叠。
 * 若能，重叠时间应 ≈ max(dma, compute)；串行则 ≈ dma + compute。 */
static volatile uint32_t s_dma_done_n;

static bool dma_cb_count(async_memcpy_handle_t mcp, async_memcpy_event_t *evt, void *arg)
{
    (void)mcp; (void)evt; (void)arg;
    s_dma_done_n++;
    BaseType_t hp = pdFALSE;
    xSemaphoreGiveFromISR(s_dma_sem, &hp);
    return hp == pdTRUE;
}

static void overlap_probe(void)
{
    const size_t CH = 64u * 1024u;
    const size_t CHUNKS = 256;                 /* 16 MB */
    async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();
    async_memcpy_handle_t h = NULL;
    esp_err_t e = esp_async_memcpy_install_gdma_axi(&cfg, &h);
    if (e != ESP_OK) e = esp_async_memcpy_install_gdma_ahb(&cfg, &h);
    if (e != ESP_OK || !h) { con_printf("overlap: install failed (%s)\n", esp_err_to_name(e)); return; }

    uint8_t *dst = heap_caps_malloc(CH, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!dst) { con_printf("overlap: alloc failed\n"); esp_async_memcpy_uninstall(h); return; }
    s_dma_sem = xSemaphoreCreateCounting(8, 0);
    if (!s_dma_sem) { con_printf("overlap: sem failed\n"); esp_async_memcpy_uninstall(h); heap_caps_free(dst); return; }

    /* 1) DMA-only */
    s_dma_done_n = 0;
    int64_t t0 = esp_timer_get_time();
    for (size_t i = 0; i < CHUNKS; i++) {
        const uint8_t *src = s_model_buf + 4096 + (i % 128) * CH;
        while (esp_async_memcpy(h, dst, (void *)src, CH, dma_cb_count, NULL) != ESP_OK) {
            xSemaphoreTake(s_dma_sem, portMAX_DELAY);   /* 队列满 */
        }
    }
    while (s_dma_done_n < CHUNKS) { xSemaphoreTake(s_dma_sem, portMAX_DELAY); }
    int64_t t_dma = esp_timer_get_time() - t0;

    /* 2) 只算 */
    int64_t t1 = esp_timer_get_time();
    volatile uint32_t sink = alu_work(0, TWO_ROWS);
    (void)sink;
    int64_t t_cpu = esp_timer_get_time() - t1;

    /* 3) 重叠：排队 DMA 后立刻算，再等全部完成 */
    s_dma_done_n = 0;
    t0 = esp_timer_get_time();
    for (size_t i = 0; i < CHUNKS; i++) {
        const uint8_t *src = s_model_buf + 4096 + (i % 128) * CH;
        while (esp_async_memcpy(h, dst, (void *)src, CH, dma_cb_count, NULL) != ESP_OK) {
            xSemaphoreTake(s_dma_sem, portMAX_DELAY);
        }
    }
    sink = alu_work(0, TWO_ROWS);
    while (s_dma_done_n < CHUNKS) { xSemaphoreTake(s_dma_sem, portMAX_DELAY); }
    int64_t t_both = esp_timer_get_time() - t0;

    con_printf("overlap: dma=%lld ms cpu=%lld ms both=%lld ms (serial %lld) hidden=%.0f%%\n",
               (long long)(t_dma / 1000), (long long)(t_cpu / 1000), (long long)(t_both / 1000),
               (long long)((t_dma + t_cpu) / 1000),
               (t_dma > 0) ? 100.0 * (double)(t_dma + t_cpu - t_both) / (double)t_dma : 0.0);

    vSemaphoreDelete(s_dma_sem);
    s_dma_sem = NULL;
    esp_async_memcpy_uninstall(h);
    heap_caps_free(dst);
}

/* 8 的第二判定：DMA 由 core0 排队，计算放在 core1（与真实 gen 任务同核）。
 * 跨核若能重叠，重叠时间 ≈ max(dma, cpu)；否则 ≈ dma + cpu。 */
static volatile uint32_t s_ovl_cpu_done;
static void ovl_cpu_worker(void *arg)
{
    (void)arg;
    volatile uint32_t sink = alu_work(0, TWO_ROWS);
    (void)sink;
    s_ovl_cpu_done = 1;
    vTaskDelete(NULL);
}

static void overlap_probe2(void)
{
    const size_t CH = 64u * 1024u;
    const size_t CHUNKS = 256;
    async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();
    async_memcpy_handle_t h = NULL;
    esp_err_t e = esp_async_memcpy_install_gdma_axi(&cfg, &h);
    if (e != ESP_OK) e = esp_async_memcpy_install_gdma_ahb(&cfg, &h);
    if (e != ESP_OK || !h) { con_printf("overlap2: install failed\n"); return; }
    uint8_t *dst = heap_caps_malloc(CH, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_dma_sem = xSemaphoreCreateCounting(8, 0);
    if (!dst || !s_dma_sem) { con_printf("overlap2: alloc failed\n"); esp_async_memcpy_uninstall(h); return; }

    s_dma_done_n = 0;
    s_ovl_cpu_done = 0;
    int64_t t0 = esp_timer_get_time();
    xTaskCreatePinnedToCore(ovl_cpu_worker, "ovlcpu", 4096, NULL, 1, NULL, 1);   /* 计算在 core1 */
    for (size_t i = 0; i < CHUNKS; i++) {
        const uint8_t *src = s_model_buf + 4096 + (i % 128) * CH;
        while (esp_async_memcpy(h, dst, (void *)src, CH, dma_cb_count, NULL) != ESP_OK) {
            xSemaphoreTake(s_dma_sem, portMAX_DELAY);
        }
    }
    while (!s_ovl_cpu_done) { vTaskDelay(pdMS_TO_TICKS(1)); }
    while (s_dma_done_n < CHUNKS) { xSemaphoreTake(s_dma_sem, portMAX_DELAY); }
    int64_t t_both = esp_timer_get_time() - t0;

    con_printf("overlap2(core1 compute): both=%lld ms ; dma~200 cpu~401 serial~601, hidden~%.0f%%\n",
               (long long)(t_both / 1000),
               (601.0 - (double)t_both / 1000.0) / 200.0 * 100.0);

    vSemaphoreDelete(s_dma_sem);
    s_dma_sem = NULL;
    esp_async_memcpy_uninstall(h);
    heap_caps_free(dst);
}

/* ---------------- 8A 原型：tile 预取流水线（不改内核） ----------------
 * 用 s_model_buf 里 28.6 MB 当"权重"，行宽 896 B（贴近真实 ffn 的 packed 行），
 * 对比两种跑法：
 *   /pfbase  两个核直接从 PSRAM 读（= 现在的双核 GEMV 形态）
 *   /pf      core0 上的 feeder 用 AXI-GDMA 把 tile 搬进内部 RAM，两个核消费内部 buffer
 * 判据：/pf 比 /pfbase 快 ≥10% 才值得改进内核。
 */
#define PF_ROW_BYTES  896
#define PF_TILE_ROWS  18                      /* 18*896 = 16,128 B */
#define PF_BUFS       2
#define PF_ROWS_TOTAL 32768                   /* ≈ 29.3 MB */
#define PF_TILES      (PF_ROWS_TOTAL / PF_TILE_ROWS)

typedef struct {
    uint8_t *buf[PF_BUFS];
    SemaphoreHandle_t free_sem;
    SemaphoreHandle_t ready_sem;
    SemaphoreHandle_t fill_done;
    int next_fill;
    int next_take;
} pf_ring_t;

static pf_ring_t s_ring[2];
static volatile uint32_t s_pf_done[2];
static volatile uint32_t s_pf_acc[2];
static async_memcpy_handle_t s_pf_dma;
static SemaphoreHandle_t s_pf_fill_done;

static uint32_t pf_compute_rows(const uint8_t *base, int rows, int row_bytes)
{
    uint32_t acc = 0;
    for (int r = 0; r < rows; r++) {
        const int8_t *p = (const int8_t *)(base + (size_t)r * row_bytes);
        /* 计算密度 x3：贴近 3-bit 打包权重的“约 2.3 MAC/字节” */
        for (int rep = 0; rep < 3; rep++) {
            int32_t s = 0;
            for (int j = 0; j < row_bytes; j++) s += (int32_t)p[j] * (int32_t)s_alu_vec[j & 63];
            acc += (uint32_t)s;
        }
    }
    return acc;
}

static bool IRAM_ATTR pf_dma_cb(async_memcpy_handle_t mcp, async_memcpy_event_t *evt, void *arg)
{
    (void)mcp; (void)evt; (void)arg;
    BaseType_t hp = pdFALSE;
    xSemaphoreGiveFromISR(s_pf_fill_done, &hp);
    return hp == pdTRUE;
}

static void pf_feeder(void *arg)
{
    (void)arg;
    for (int t = 0; t < PF_TILES; t++) {
        pf_ring_t *r = &s_ring[t & 1];
        xSemaphoreTake(r->free_sem, portMAX_DELAY);
        uint8_t *dst = r->buf[r->next_fill];
        r->next_fill = (r->next_fill + 1) % PF_BUFS;
        const uint8_t *src = s_model_buf + 4096 + (size_t)t * PF_TILE_ROWS * PF_ROW_BYTES;
        esp_err_t e = esp_async_memcpy(s_pf_dma, dst, (void *)src,
                                       PF_TILE_ROWS * PF_ROW_BYTES, pf_dma_cb, NULL);
        if (e != ESP_OK) { con_printf("pf: dma err %s\n", esp_err_to_name(e)); break; }
        xSemaphoreTake(s_pf_fill_done, portMAX_DELAY);   /* 让 DMA 跑，CPU 让出 */
        xSemaphoreGive(r->ready_sem);
    }
    vTaskDelete(NULL);
}

static void pf_consumer(void *arg)
{
    int ring = (int)(intptr_t)arg;
    pf_ring_t *r = &s_ring[ring];
    int tiles = PF_TILES / 2 + ((ring == 0) ? (PF_TILES % 2) : 0);
    uint32_t acc = 0;
    for (int i = 0; i < tiles; i++) {
        xSemaphoreTake(r->ready_sem, portMAX_DELAY);
        int idx = r->next_take;
        r->next_take = (idx + 1) % PF_BUFS;
        acc += pf_compute_rows(r->buf[idx], PF_TILE_ROWS, PF_ROW_BYTES);
        xSemaphoreGive(r->free_sem);
    }
    s_pf_acc[ring] = acc;
    s_pf_done[ring] = 1;
    vTaskDelete(NULL);
}

/* 基线：两个核直接从 PSRAM 读同样多的行 */
static void pf_direct_worker(void *arg)
{
    int half = (int)(intptr_t)arg;
    size_t base = 4096 + (size_t)half * (PF_ROWS_TOTAL / 2) * PF_ROW_BYTES;
    s_pf_acc[half] = pf_compute_rows(s_model_buf + base, PF_ROWS_TOTAL / 2, PF_ROW_BYTES);
    s_pf_done[half] = 1;
    vTaskDelete(NULL);
}

static void pf_alloc_bufs(void)
{
    for (int i = 0; i < 2; i++) {
        for (int b = 0; b < PF_BUFS; b++) {
            s_ring[i].buf[b] = heap_caps_malloc(PF_TILE_ROWS * PF_ROW_BYTES,
                                               MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        }
        s_ring[i].free_sem = xSemaphoreCreateCounting(PF_BUFS, PF_BUFS);
        s_ring[i].ready_sem = xSemaphoreCreateCounting(PF_BUFS, 0);
        s_ring[i].next_fill = s_ring[i].next_take = 0;
    }
    s_pf_fill_done = xSemaphoreCreateBinary();
}

static void pf_free_bufs(void)
{
    for (int i = 0; i < 2; i++) {
        for (int b = 0; b < PF_BUFS; b++) {
            if (s_ring[i].buf[b]) { heap_caps_free(s_ring[i].buf[b]); s_ring[i].buf[b] = NULL; }
        }
        if (s_ring[i].free_sem) { vSemaphoreDelete(s_ring[i].free_sem); s_ring[i].free_sem = NULL; }
        if (s_ring[i].ready_sem) { vSemaphoreDelete(s_ring[i].ready_sem); s_ring[i].ready_sem = NULL; }
    }
    if (s_pf_fill_done) { vSemaphoreDelete(s_pf_fill_done); s_pf_fill_done = NULL; }
}

static void pf_base_probe(void)
{
    for (int i = 0; i < 64; i++) s_alu_vec[i] = (int16_t)(i * 3 + 1);
    s_pf_done[0] = s_pf_done[1] = 0;
    int64_t t0 = esp_timer_get_time();
    xTaskCreatePinnedToCore(pf_direct_worker, "pfbase0", 4096, (void *)0, 1, NULL, 0);
    xTaskCreatePinnedToCore(pf_direct_worker, "pfbase1", 4096, (void *)1, 1, NULL, 1);
    while (!s_pf_done[0] || !s_pf_done[1]) vTaskDelay(pdMS_TO_TICKS(1));
    int64_t dt = esp_timer_get_time() - t0;
    double mb = (double)PF_ROWS_TOTAL * PF_ROW_BYTES / 1e6;
    con_printf("pfbase(direct,2core): %lld ms, %.1f MB/s, acc=%08x/%08x\n",
               (long long)(dt / 1000), mb / (dt / 1e6), (unsigned)s_pf_acc[0], (unsigned)s_pf_acc[1]);
}

static void pf_probe(void)
{
    for (int i = 0; i < 64; i++) s_alu_vec[i] = (int16_t)(i * 3 + 1);
    async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();
    if (esp_async_memcpy_install_gdma_axi(&cfg, &s_pf_dma) != ESP_OK) {
        if (esp_async_memcpy_install_gdma_ahb(&cfg, &s_pf_dma) != ESP_OK) {
            con_printf("pf: dma install failed\n");
            return;
        }
    }
    pf_alloc_bufs();
    if (!s_ring[0].buf[0] || !s_ring[1].buf[0] || !s_pf_fill_done) {
        con_printf("pf: alloc failed\n");
        pf_free_bufs();
        esp_async_memcpy_uninstall(s_pf_dma);
        return;
    }
    s_pf_done[0] = s_pf_done[1] = 0;
    int64_t t0 = esp_timer_get_time();
    xTaskCreatePinnedToCore(pf_consumer, "pfc0", 4096, (void *)0, 1, NULL, 0);
    xTaskCreatePinnedToCore(pf_consumer, "pfc1", 4096, (void *)1, 1, NULL, 1);
    xTaskCreatePinnedToCore(pf_feeder,   "pfeed", 4096, NULL, 4, NULL, 0);   /* feeder 高于消费者 */
    while (!s_pf_done[0] || !s_pf_done[1]) vTaskDelay(pdMS_TO_TICKS(1));
    int64_t dt = esp_timer_get_time() - t0;
    double mb = (double)PF_ROWS_TOTAL * PF_ROW_BYTES / 1e6;
    con_printf("pf(dma+2core): %lld ms, %.1f MB/s, acc=%08x/%08x\n",
               (long long)(dt / 1000), mb / (dt / 1e6), (unsigned)s_pf_acc[0], (unsigned)s_pf_acc[1]);
    pf_free_bufs();
    esp_async_memcpy_uninstall(s_pf_dma);
    s_pf_dma = NULL;
}

/* GEMV 内层拆分：解包 vs 点积各占多少（决定 PIE 的天花板） */
extern int32_t pie_dotprod_s8s16(const int8_t *w, const int16_t *x, int shift, int n);

/* 流水线用的两段式 PIE：start 发起 4 条 vmulas，finish 取回结果。
 * 中间可以插解包（PIE 在后台算），把延迟藏起来。 */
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
        : : "r"(pa0), "r"(pa1) : "memory");
}

static inline int32_t pie_dot_finish(void)
{
    register int32_t zero asm("a2") = 0;
    int32_t r;
    __asm__ volatile("esp.srs.s.xacc %0, a2\n\t" : "=r"(r) : "r"(zero) : "memory");
    return r;
}

/* fp16→fp32：常见的正规数走无分支快路径，去规范化/Inf/NaN 回退到原实现 */
static inline float f16_to_f32_fast(uint16_t h)
{
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    if (__builtin_expect(e != 0 && e != 31, 1)) {
        uint32_t f = s | ((e + 112u) << 23) | (m << 13);
        float r;
        memcpy(&r, &f, 4);
        return r;
    }
    return km_f16_to_f32(h);
}

/* 双核屏障成本：core0 通知 core1，core1 回一个信号量，测往返时间 */
static SemaphoreHandle_t s_rt_sem;
static TaskHandle_t s_rt_peer;
static volatile uint32_t s_rt_iters;

static void rt_peer_task(void *arg)
{
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        xSemaphoreGive(s_rt_sem);
    }
}

static TaskHandle_t s_rt_caller;
static void rt_peer_notify(void *arg)
{
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        xTaskNotifyGive(s_rt_caller);
    }
}

static void rtostest_probe(void)
{
    if (!s_rt_sem) {
        s_rt_sem = xSemaphoreCreateBinary();
        xTaskCreatePinnedToCore(rt_peer_task, "rtpeer", 3072, NULL, 5, &s_rt_peer, 1);
        vTaskDelay(pdMS_TO_TICKS(50));
    }
    const int N = 2000;
    int64_t t0 = esp_timer_get_time();
    for (int i = 0; i < N; i++) {
        xTaskNotifyGive(s_rt_peer);
        xSemaphoreTake(s_rt_sem, portMAX_DELAY);
    }
    int64_t dt = esp_timer_get_time() - t0;
    s_rt_iters = N;
    con_printf("rtostest: %d x (notify+sem) = %lld ms => %.2f us/roundtrip ; 60 barriers/token = %.2f ms\n",
               N, (long long)(dt / 1000), (double)dt / N, (double)dt / N * 60.0 / 1000.0);

    /* 变体 B：两端都用任务通知（不经过二值信号量） */
    static TaskHandle_t peer2;
    s_rt_caller = xTaskGetCurrentTaskHandle();
    if (!peer2) {
        xTaskCreatePinnedToCore(rt_peer_notify, "rtpeer2", 3072, NULL, 5, &peer2, 1);
        vTaskDelay(pdMS_TO_TICKS(50));
    }
    while (ulTaskNotifyTake(pdTRUE, 0) > 0) { }   /* 清残留 */
    t0 = esp_timer_get_time();
    for (int i = 0; i < N; i++) {
        xTaskNotifyGive(peer2);
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    }
    dt = esp_timer_get_time() - t0;
    con_printf("rtostest: %d x (notify+notify) = %lld ms => %.2f us/roundtrip ; 60 barriers/token = %.2f ms\n",
               N, (long long)(dt / 1000), (double)dt / N, (double)dt / N * 60.0 / 1000.0);
}

static void blk_profile(void)
{
    static int16_t xq[32];
    static uint8_t body[12];
    static int8_t q8[32] __attribute__((aligned(16)));
    static volatile int32_t sink;
    const int ITERS = 2000000;

    for (int i = 0; i < 32; i++) xq[i] = (int16_t)((i * 37) & 0x7FF);
    for (int i = 0; i < 12; i++) body[i] = (uint8_t)(i * 97 + 13);

    /* A: 当前风格（解包 + 点积，4 累加器） */
    int64_t t0 = esp_timer_get_time();
    int32_t acc = 0;
    for (int it = 0; it < ITERS; it++) {
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int g = 0; g < 4; g++) {
            const uint8_t *c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            const int16_t *xg = xq + g * 8;
            a0 += (int)(v & 7u) * xg[0];
            a1 += (int)((v >> 3) & 7u) * xg[1];
            a2 += (int)((v >> 6) & 7u) * xg[2];
            a3 += (int)((v >> 9) & 7u) * xg[3];
            a0 += (int)((v >> 12) & 7u) * xg[4];
            a1 += (int)((v >> 15) & 7u) * xg[5];
            a2 += (int)((v >> 18) & 7u) * xg[6];
            a3 += (int)((v >> 21) & 7u) * xg[7];
        }
        acc += a0 + a1 + a2 + a3;
    }
    int64_t tA = esp_timer_get_time() - t0;

    /* B: 只解包（写成 int8 缓冲） */
    t0 = esp_timer_get_time();
    for (int it = 0; it < ITERS; it++) {
        for (int g = 0; g < 4; g++) {
            const uint8_t *c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            int8_t *o = q8 + g * 8;
            o[0] = (int8_t)(v & 7u); o[1] = (int8_t)((v >> 3) & 7u);
            o[2] = (int8_t)((v >> 6) & 7u); o[3] = (int8_t)((v >> 9) & 7u);
            o[4] = (int8_t)((v >> 12) & 7u); o[5] = (int8_t)((v >> 15) & 7u);
            o[6] = (int8_t)((v >> 18) & 7u); o[7] = (int8_t)((v >> 21) & 7u);
        }
        acc += q8[it & 31];
    }
    int64_t tB = esp_timer_get_time() - t0;

    /* C: 只点积（预解包好的 int8 × int16，32 项） */
    t0 = esp_timer_get_time();
    for (int it = 0; it < ITERS; it++) {
        int32_t s = 0;
        for (int j = 0; j < 32; j++) s += (int32_t)q8[j] * xq[j];
        acc += s;
    }
    int64_t tC = esp_timer_get_time() - t0;

    /* D: 解包到 int8 缓冲 + PIE 点积（w8a16） */
    t0 = esp_timer_get_time();
    for (int it = 0; it < ITERS; it++) {
        for (int g = 0; g < 4; g++) {
            const uint8_t *c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            int8_t *o = q8 + g * 8;
            o[0] = (int8_t)(v & 7u); o[1] = (int8_t)((v >> 3) & 7u);
            o[2] = (int8_t)((v >> 6) & 7u); o[3] = (int8_t)((v >> 9) & 7u);
            o[4] = (int8_t)((v >> 12) & 7u); o[5] = (int8_t)((v >> 15) & 7u);
            o[6] = (int8_t)((v >> 18) & 7u); o[7] = (int8_t)((v >> 21) & 7u);
        }
        acc += pie_dotprod_s8s16(q8, xq, 0, 32);
    }
    int64_t tD = esp_timer_get_time() - t0;

    /* E: 整行（24 块 = 768 权重）解包 + 一次 PIE 点积，对比 24 次分块调用 */
    static int8_t qrow[768] __attribute__((aligned(16)));
    static uint8_t body_row[24 * 12];
    for (int i = 0; i < 24 * 12; i++) body_row[i] = (uint8_t)(i * 31 + 7);
    const int ROW_ITERS = ITERS / 24;
    t0 = esp_timer_get_time();
    for (int it = 0; it < ROW_ITERS; it++) {
        for (int blk = 0; blk < 24; blk++) {
            const uint8_t *c = body_row + blk * 12;
            int8_t *o = qrow + blk * 32;
            for (int g = 0; g < 4; g++) {
                uint32_t v = (uint32_t)c[g * 3] | ((uint32_t)c[g * 3 + 1] << 8) | ((uint32_t)c[g * 3 + 2] << 16);
                int8_t *p = o + g * 8;
                p[0] = (int8_t)(v & 7u);         p[1] = (int8_t)((v >> 3) & 7u);
                p[2] = (int8_t)((v >> 6) & 7u);  p[3] = (int8_t)((v >> 9) & 7u);
                p[4] = (int8_t)((v >> 12) & 7u); p[5] = (int8_t)((v >> 15) & 7u);
                p[6] = (int8_t)((v >> 18) & 7u); p[7] = (int8_t)((v >> 21) & 7u);
            }
        }
        acc += pie_dotprod_s8s16(qrow, xq, 0, 768);
    }
    int64_t tE = esp_timer_get_time() - t0;
    /* 折算成"每 24 块"的 ns，便于与 A/D 对比 */
    long long row_ns = (tE * 1000) / (ROW_ITERS > 0 ? ROW_ITERS : 1);
    long long blk_ns_vs = (long long)(tD * 1000 / ITERS) * 24;

    /* F: LUT 解包（6 bit → 2 个 int8）+ PIE 点积 */
    static uint16_t lut[64];
    for (int i = 0; i < 64; i++) lut[i] = (uint16_t)((i & 7u) | (((i >> 3) & 7u) << 8));
    t0 = esp_timer_get_time();
    for (int it = 0; it < ITERS; it++) {
        for (int g = 0; g < 4; g++) {
            const uint8_t *c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            uint16_t *o = (uint16_t *)(q8 + g * 8);
            o[0] = lut[v & 0x3Fu];
            o[1] = lut[(v >> 6) & 0x3Fu];
            o[2] = lut[(v >> 12) & 0x3Fu];
            o[3] = lut[(v >> 18) & 0x3Fu];
        }
        acc += pie_dotprod_s8s16(q8, xq, 0, 32);
    }
    int64_t tF = esp_timer_get_time() - t0;

    /* G: 内联 PIE 指令（32 元素），省掉每块一次函数调用 */
    t0 = esp_timer_get_time();
    for (int it = 0; it < ITERS; it++) {
        for (int g = 0; g < 4; g++) {
            const uint8_t *c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            int8_t *o = q8 + g * 8;
            o[0] = (int8_t)(v & 7u);         o[1] = (int8_t)((v >> 3) & 7u);
            o[2] = (int8_t)((v >> 6) & 7u);  o[3] = (int8_t)((v >> 9) & 7u);
            o[4] = (int8_t)((v >> 12) & 7u); o[5] = (int8_t)((v >> 15) & 7u);
            o[6] = (int8_t)((v >> 18) & 7u); o[7] = (int8_t)((v >> 21) & 7u);
        }
        {
            int32_t r;
            const int8_t *wp = q8;
            const int16_t *xp = xq;
            __asm__ volatile(
                "esp.zero.xacc\n\t"
                "esp.vldext.s8.ip q0, q1, %1, 16\n\t"
                "esp.vld.128.ip q2, %2, 16\n\t"
                "esp.vld.128.ip q3, %2, 16\n\t"
                "esp.vmulas.s16.xacc q0, q2\n\t"
                "esp.vmulas.s16.xacc q1, q3\n\t"
                "esp.vldext.s8.ip q0, q1, %1, 16\n\t"
                "esp.vld.128.ip q2, %2, 16\n\t"
                "esp.vld.128.ip q3, %2, 16\n\t"
                "esp.vmulas.s16.xacc q0, q2\n\t"
                "esp.vmulas.s16.xacc q1, q3\n\t"
                "esp.srs.s.xacc %0, %3\n\t"
                : "=r"(r), "+r"(wp), "+r"(xp) : "r"(0) : "memory");
            acc += r;
        }
    }
    int64_t tG = esp_timer_get_time() - t0;

    /* H: 12 位 LUT（一次查表出 4 个权重，写 1 个 uint32）+ 内联 PIE */
    static uint32_t lut12[4096];
    for (int i = 0; i < 4096; i++)
        lut12[i] = (uint32_t)((i & 7u) | (((i >> 3) & 7u) << 8) | (((i >> 6) & 7u) << 16) | (((i >> 9) & 7u) << 24));
    t0 = esp_timer_get_time();
    for (int it = 0; it < ITERS; it++) {
        for (int g = 0; g < 4; g++) {
            const uint8_t *c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            uint32_t *o = (uint32_t *)(q8 + g * 8);
            o[0] = lut12[v & 0xFFFu];
            o[1] = lut12[(v >> 12) & 0xFFFu];
        }
        acc += pie_dotprod_s8s16(q8, xq, 0, 32);
    }
    int64_t tH = esp_timer_get_time() - t0;

    /* I: 12 位 LUT + 一次 64 位存储（把 8 个 int8 一起写出） */
    t0 = esp_timer_get_time();
    for (int it = 0; it < ITERS; it++) {
        for (int g = 0; g < 4; g++) {
            const uint8_t *c = body + g * 3;
            uint32_t v = (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
            uint64_t pair = (uint64_t)lut12[v & 0xFFFu] | ((uint64_t)lut12[(v >> 12) & 0xFFFu] << 32);
            *(uint64_t *)(q8 + g * 8) = pair;
        }
        acc += pie_dotprod_s8s16(q8, xq, 0, 32);
    }
    int64_t tI = esp_timer_get_time() - t0;

    /* J: 软件流水——解包下一块的同时让 PIE 算上一块 */
    static int8_t qa[32] __attribute__((aligned(16)));
    static int8_t qb[32] __attribute__((aligned(16)));
    t0 = esp_timer_get_time();
    for (int it = 0; it < ROW_ITERS; it++) {
        int8_t *bufs[2] = { qa, qb };
        /* 预热：解包并启动第 0 块 */
        {
            const uint8_t *c = body_row;
            for (int g = 0; g < 4; g++) {
                uint32_t v = (uint32_t)c[g * 3] | ((uint32_t)c[g * 3 + 1] << 8) | ((uint32_t)c[g * 3 + 2] << 16);
                uint32_t *o = (uint32_t *)(bufs[0] + g * 8);
                o[0] = lut12[v & 0xFFFu];
                o[1] = lut12[(v >> 12) & 0xFFFu];
            }
            pie_dot_start(bufs[0], xq);
        }
        for (int blk = 1; blk < 24; blk++) {
            int8_t *dst = bufs[blk & 1];
            const uint8_t *c = body_row + blk * 12;
            for (int g = 0; g < 4; g++) {
                uint32_t v = (uint32_t)c[g * 3] | ((uint32_t)c[g * 3 + 1] << 8) | ((uint32_t)c[g * 3 + 2] << 16);
                uint32_t *o = (uint32_t *)(dst + g * 8);
                o[0] = lut12[v & 0xFFFu];
                o[1] = lut12[(v >> 12) & 0xFFFu];
            }
            acc += pie_dot_finish();     /* 取回上一块的结果 */
            pie_dot_start(dst, xq);      /* 启动本块 */
        }
        acc += pie_dot_finish();
    }
    int64_t tJ = esp_timer_get_time() - t0;
    long long per2 = (tJ * 1000) / (ROW_ITERS > 0 ? ROW_ITERS : 1);

    /* K: 流水线正确性对比（与"顺序 inline"逐块比较） */
    {
        int mism = 0;
        int8_t *bufs[2] = { qa, qb };
        for (int trial = 0; trial < 8; trial++) {
            /* 顺序：每块 inline 点积 */
            int32_t seq[24], pipe[24];
            for (int blk = 0; blk < 24; blk++) {
                const uint8_t *c = body_row + blk * 12;
                for (int g = 0; g < 4; g++) {
                    uint32_t v = (uint32_t)c[g * 3] | ((uint32_t)c[g * 3 + 1] << 8) | ((uint32_t)c[g * 3 + 2] << 16);
                    uint32_t *o = (uint32_t *)(qa + g * 8);
                    o[0] = lut12[v & 0xFFFu];
                    o[1] = lut12[(v >> 12) & 0xFFFu];
                }
                seq[blk] = pie_dotprod_s8s16(qa, xq, 0, 32);
            }
            /* 流水线：start/finish 错开 */
            {
                const uint8_t *c = body_row;
                for (int g = 0; g < 4; g++) {
                    uint32_t v = (uint32_t)c[g * 3] | ((uint32_t)c[g * 3 + 1] << 8) | ((uint32_t)c[g * 3 + 2] << 16);
                    uint32_t *o = (uint32_t *)(bufs[0] + g * 8);
                    o[0] = lut12[v & 0xFFFu];
                    o[1] = lut12[(v >> 12) & 0xFFFu];
                }
                pie_dot_start(bufs[0], xq);
                int idx = 0;
                for (int blk = 1; blk < 24; blk++) {
                    int8_t *nb = bufs[blk & 1];
                    const uint8_t *c2 = body_row + blk * 12;
                    for (int g = 0; g < 4; g++) {
                        uint32_t v = (uint32_t)c2[g * 3] | ((uint32_t)c2[g * 3 + 1] << 8) | ((uint32_t)c2[g * 3 + 2] << 16);
                        uint32_t *o = (uint32_t *)(nb + g * 8);
                        o[0] = lut12[v & 0xFFFu];
                        o[1] = lut12[(v >> 12) & 0xFFFu];
                    }
                    pipe[idx++] = pie_dot_finish();
                    pie_dot_start(nb, xq);
                }
                pipe[idx] = pie_dot_finish();
            }
            for (int blk = 0; blk < 24; blk++) if (seq[blk] != pipe[blk]) mism++;
        }
        con_printf("pipeline check: mismatches=%d (0 means start/finish logic is sound)\n", mism);
    }

    /* K: 位平面布局（3 个 32 位平面）解包 + PIE 点积 */
    static uint64_t lut8[256];
    for (int i = 0; i < 256; i++) {
        uint64_t v = 0;
        for (int b = 0; b < 8; b++) if (i & (1u << b)) v |= (uint64_t)1 << (8 * b);
        lut8[i] = v;
    }
    static uint32_t plane[3];
    for (int pl = 0; pl < 3; pl++) plane[pl] = 0x12345678u ^ (0x9E3779B9u * (pl + 1));
    t0 = esp_timer_get_time();
    for (int it = 0; it < ITERS; it++) {
        for (int g = 0; g < 4; g++) {
            uint64_t u = lut8[(plane[0] >> (8 * g)) & 0xFF]
                       | (lut8[(plane[1] >> (8 * g)) & 0xFF] << 1)
                       | (lut8[(plane[2] >> (8 * g)) & 0xFF] << 2);
            *(uint64_t *)(q8 + g * 8) = u;
        }
        acc += pie_dotprod_s8s16(q8, xq, 0, 32);
    }
    int64_t tK = esp_timer_get_time() - t0;

    /* L: fp16 scale 转换的代价（每 token 约 200 万次） */
    {
        static uint16_t hs[256];
        for (int i = 0; i < 256; i++) hs[i] = (uint16_t)(0x2000 + i * 7);
        volatile float fsink = 0.0f;
        int64_t t0b = esp_timer_get_time();
        for (int it = 0; it < 8000; it++)
            for (int i = 0; i < 256; i++) fsink += km_f16_to_f32(hs[i]);
        int64_t d_old = esp_timer_get_time() - t0b;
        t0b = esp_timer_get_time();
        for (int it = 0; it < 8000; it++)
            for (int i = 0; i < 256; i++) fsink += f16_to_f32_fast(hs[i]);
        int64_t d_new = esp_timer_get_time() - t0b;
        con_printf("blkprof: f16conv old=%lld ns/call fast=%lld ns/call speedup=%.2fx\n",
                   (long long)(d_old * 1000 / (8000LL * 256)),
                   (long long)(d_new * 1000 / (8000LL * 256)),
                   (d_old > 0) ? (double)d_old / (double)d_new : 0.0);
    }


    sink = acc;
    con_printf("blkprof: inline=%lld lut12=%lld bitplane=%lld  bitplane_vs_lut=%.2fx\n",
               (long long)(tG * 1000 / ITERS), (long long)(tH * 1000 / ITERS),
               (long long)(tK * 1000 / ITERS),
               (tK > 0) ? (double)tH / (double)tK : 0.0);
}

/* ---------------- 8A 精修原型：深队列 + 批量排队 DMA ----------------
 * 与第一版的区别：8 个 buffer、feeder 一次排多个 DMA 不等完成、
 * 完成回调经队列交给消费者（不再逐块阻塞）。
 */
#define PF2_NBUF   8
#define PF2_TILE_BYTES (PF_TILE_ROWS * PF_ROW_BYTES)

typedef struct { uint16_t buf; uint16_t tile; } pf2_item_t;

static uint8_t *s_pf2_buf[PF2_NBUF];
static pf2_item_t s_pf2_items[PF2_NBUF];
static QueueHandle_t s_pf2_free_q, s_pf2_ready_q;
static volatile uint32_t s_pf2_done2[2];
static async_memcpy_handle_t s_pf2_dma;
static int s_pf2_tiles;

static bool IRAM_ATTR pf2_cb(async_memcpy_handle_t mcp, async_memcpy_event_t *evt, void *arg)
{
    (void)mcp; (void)evt;
    BaseType_t hp = pdFALSE;
    xQueueSendFromISR(s_pf2_ready_q, arg, &hp);
    return hp == pdTRUE;
}

static void pf2_feeder(void *arg)
{
    (void)arg;
    for (int t = 0; t < s_pf2_tiles; t++) {
        pf2_item_t it;
        if (xQueueReceive(s_pf2_free_q, &it, portMAX_DELAY) != pdPASS) break;
        it.tile = (uint16_t)t;
        const uint8_t *src = s_model_buf + 4096 + (size_t)t * PF2_TILE_BYTES;
        if (esp_async_memcpy(s_pf2_dma, s_pf2_buf[it.buf], (void *)src, PF2_TILE_BYTES,
                             pf2_cb, &s_pf2_items[it.buf]) != ESP_OK) break;
    }
    vTaskDelete(NULL);
}

static void pf2_consumer(void *arg)
{
    int idx = (int)(intptr_t)arg;
    int take = s_pf2_tiles / 2;
    uint32_t acc = 0;
    for (int i = 0; i < take; i++) {
        pf2_item_t it;
        if (xQueueReceive(s_pf2_ready_q, &it, portMAX_DELAY) != pdPASS) break;
        acc += pf_compute_rows(s_pf2_buf[it.buf], PF_TILE_ROWS, PF_ROW_BYTES);
        xQueueSend(s_pf2_free_q, &it, portMAX_DELAY);
    }
    s_pf_acc[idx] = acc;
    s_pf2_done2[idx] = 1;
    vTaskDelete(NULL);
}

static void pf2_probe(void)
{
    for (int i = 0; i < 64; i++) s_alu_vec[i] = (int16_t)(i * 3 + 1);

    async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();
    cfg.backlog = 8;
    if (esp_async_memcpy_install_gdma_axi(&cfg, &s_pf2_dma) != ESP_OK) {
        if (esp_async_memcpy_install_gdma_ahb(&cfg, &s_pf2_dma) != ESP_OK) {
            con_printf("pf2: dma install failed\n");
            return;
        }
    }
    s_pf2_free_q = xQueueCreate(PF2_NBUF, sizeof(pf2_item_t));
    s_pf2_ready_q = xQueueCreate(PF2_NBUF, sizeof(pf2_item_t));
    if (!s_pf2_free_q || !s_pf2_ready_q) { con_printf("pf2: queue failed\n"); return; }
    for (int i = 0; i < PF2_NBUF; i++) {
        s_pf2_buf[i] = heap_caps_malloc(PF2_TILE_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (!s_pf2_buf[i]) { con_printf("pf2: buf alloc failed\n"); return; }
        pf2_item_t it = { (uint16_t)i, 0 };
        xQueueSend(s_pf2_free_q, &it, 0);
    }

    s_pf2_tiles = PF_TILES & ~1;
    s_pf2_done2[0] = s_pf2_done2[1] = 0;
    int64_t t0 = esp_timer_get_time();
    xTaskCreatePinnedToCore(pf2_consumer, "pf2c0", 4096, (void *)0, 3, NULL, 0);
    xTaskCreatePinnedToCore(pf2_consumer, "pf2c1", 4096, (void *)1, 3, NULL, 1);
    xTaskCreatePinnedToCore(pf2_feeder,   "pf2f",  4096, NULL, 3, NULL, 0);
    while (!s_pf2_done2[0] || !s_pf2_done2[1]) vTaskDelay(pdMS_TO_TICKS(1));
    int64_t dt = esp_timer_get_time() - t0;
    double mb = (double)s_pf2_tiles * PF2_TILE_BYTES / 1e6;
    con_printf("pf2(deep ring, %d tiles, %d bufs): %lld ms, %.1f MB/s, acc=%08x/%08x\n",
               s_pf2_tiles, PF2_NBUF, (long long)(dt / 1000), mb / (dt / 1e6),
               (unsigned)s_pf_acc[0], (unsigned)s_pf_acc[1]);

    /* 清理，否则下次调用会分配失败 */
    for (int i = 0; i < PF2_NBUF; i++) {
        if (s_pf2_buf[i]) { heap_caps_free(s_pf2_buf[i]); s_pf2_buf[i] = NULL; }
    }
    vQueueDelete(s_pf2_free_q);  s_pf2_free_q = NULL;
    vQueueDelete(s_pf2_ready_q); s_pf2_ready_q = NULL;
    esp_async_memcpy_uninstall(s_pf2_dma);
    s_pf2_dma = NULL;
}

static void two_core_probe(void)
{
    for (int i = 0; i < TWO_ROWS * TWO_COLS; i++) s_alu_data[i] = (int8_t)(i * 7 + 13);
    for (int i = 0; i < 64; i++) s_alu_vec[i] = (int16_t)(i * 3 + 1);

    int64_t t0 = esp_timer_get_time();
    uint32_t one = alu_work(0, TWO_ROWS);
    int64_t dt1 = esp_timer_get_time() - t0;

    s_two_done = 0;
    t0 = esp_timer_get_time();
    BaseType_t a = xTaskCreatePinnedToCore(two_worker, "half0", 4096, (void *)0, 1, NULL, 0);
    BaseType_t b = xTaskCreatePinnedToCore(two_worker, "half1", 4096, (void *)1, 1, NULL, 1);
    if (a != pdPASS || b != pdPASS) { con_printf("twoprobe: task create failed\n"); return; }
    while (s_two_done < 2) vTaskDelay(pdMS_TO_TICKS(1));
    int64_t dt2 = esp_timer_get_time() - t0;

    con_printf("twoprobe(alu) 1-core %lld ms, 2-core %lld ms => speedup %.2fx  (sum %08x/%08x)\n",
               (long long)(dt1 / 1000), (long long)(dt2 / 1000),
               (dt2 > 0) ? ((double)dt1 / (double)dt2) : 0.0,
               (unsigned)one, (unsigned)(s_two_sum[0] + s_two_sum[1]));
}
#endif

#if defined(KM_MEASURE)
static void malloc_dump(void)
{
    static uint32_t base[5];
    static bool have_base;
    con_printf("MALLOC now: malloc=%lu calloc=%lu realloc=%lu free=%lu heap_caps=%lu\n",
               (unsigned long)g_alloc_cnt[0], (unsigned long)g_alloc_cnt[1],
               (unsigned long)g_alloc_cnt[2], (unsigned long)g_alloc_cnt[3],
               (unsigned long)g_alloc_cnt[4]);
    if (!have_base) {
        for (int i = 0; i < 5; i++) base[i] = g_alloc_cnt[i];
        have_base = true;
        con_printf("MALLOC baseline recorded\n");
    } else {
        con_printf("MALLOC delta: malloc=%ld calloc=%ld realloc=%ld free=%ld heap_caps=%ld\n",
                   (long)g_alloc_cnt[0] - (long)base[0], (long)g_alloc_cnt[1] - (long)base[1],
                   (long)g_alloc_cnt[2] - (long)base[2], (long)g_alloc_cnt[3] - (long)base[3],
                   (long)g_alloc_cnt[4] - (long)base[4]);
    }
    con_printf("HEAP free_int=%u free_psram=%u\n",
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

static void intr_dump_cmd(void)
{
    char *buf = NULL;
    size_t len = 0;
    FILE *f = open_memstream(&buf, &len);
    if (!f) { con_printf("open_memstream unavailable\n"); return; }
    esp_intr_dump(f);
    fclose(f);
    if (buf) {
        /* con_printf 的格式化缓冲只有 512 B，按 400 B 分块输出 */
        size_t off = 0;
        while (off < len) {
            size_t chunk = len - off;
            if (chunk > 400) chunk = 400;
            char tmp[401];
            memcpy(tmp, buf + off, chunk);
            tmp[chunk] = 0;
            con_printf("%s", tmp);
            off += chunk;
        }
        free(buf);
    }
}
#endif

#endif /* 暂停 KM_MEASURE：状态机两种构建都要可见 */

/* 推理状态机：IDLE → BUSY → IDLE；异常进 FAULT。pet_input_cb 只看状态，不直接改布尔。 */
typedef enum { AI_STATE_IDLE = 0, AI_STATE_BUSY, AI_STATE_FAULT } ai_state_t;
static volatile ai_state_t s_ai_state = AI_STATE_IDLE;

static const char *ai_state_name(ai_state_t s)
{
    switch (s) {
    case AI_STATE_IDLE:  return "idle";
    case AI_STATE_BUSY:  return "busy";
    case AI_STATE_FAULT: return "fault";
    default:             return "?";
    }
}

static void ai_state_set_busy(void)
{
    s_ai_state = AI_STATE_BUSY;
#if CONFIG_ESP_TASK_WDT_EN
    esp_task_wdt_add(NULL);   /* 订阅 TWDT：token 级卡死 → panic → 重启 */
#endif
}

static void ai_state_set_idle(void)
{
#if CONFIG_ESP_TASK_WDT_EN
    esp_task_wdt_delete(NULL);
#endif
    s_ai_state = AI_STATE_IDLE;
}

#ifdef KM_MEASURE
static void measure_loop(void) {
    static char line[256];
    con_printf("\n=== MEASURE MODE (bench/ppl/rules/replace) ===\nM> ");
    for (;;) {
        int n;
        do { n = con_read_line(line, sizeof(line)); } while (n <= 0);
        if (strcmp(line, "/bench") == 0) bench_decode(8);
        else if (strncmp(line, "/bench ", 7) == 0) bench_decode(atoi(line + 7));
        else if (strncmp(line, "/benchc ", 8) == 0) {
            int core = atoi(line + 8);
            const char *sp = strchr(line + 8, ' ');
            int steps = sp ? atoi(sp + 1) : 8;
            bench_on_core(core, (steps > 0 && steps <= 64) ? steps : 8);
        }
        else if (strcmp(line, "/ppl") == 0) ce_eval(0);
        else if (strcmp(line, "/tasks") == 0) tasks_dump();
        else if (strcmp(line, "/ai") == 0) con_printf("AI state: %s\n", ai_state_name(s_ai_state));
        else if (strcmp(line, "/twdttest") == 0) {
#if CONFIG_ESP_TASK_WDT_EN
            con_printf("twdttest: subscribe and hang WITHOUT reset; expect panic in ~%d s\n",
                       CONFIG_ESP_TASK_WDT_TIMEOUT_S);
            esp_task_wdt_add(NULL);
            for (volatile uint32_t spin = 1;; spin++) { (void)spin; }   /* 不再 reset */
#else
            con_printf("twdttest: TWDT disabled in this build\n");
#endif
        }
        else if (strcmp(line, "/malloc") == 0) malloc_dump();
        else if (strcmp(line, "/intr") == 0) intr_dump_cmd();
        else if (strcmp(line, "/dmatest") == 0) dma_probe();
        else if (strcmp(line, "/twotest") == 0) two_core_probe();
        else if (strcmp(line, "/conctest") == 0) concurrency_probe();
        else if (strcmp(line, "/memtwotest") == 0) mem_two_probe();
        else if (strcmp(line, "/overlaptest") == 0) overlap_probe();
        else if (strcmp(line, "/overlaptest2") == 0) overlap_probe2();
        else if (strcmp(line, "/pfbase") == 0) pf_base_probe();
        else if (strcmp(line, "/pf") == 0) pf_probe();
        else if (strcmp(line, "/pf2") == 0) pf2_probe();
        else if (strcmp(line, "/blkprof") == 0) blk_profile();
        else if (strcmp(line, "/rtostest") == 0) rtostest_probe();
        else if (strncmp(line, "/ctx ", 5) == 0) {
            int need = atoi(line + 5);
            bool ok = ensure_ctx(need);
            con_printf("ctx probe: need=%d pos=%u n_ctx=%u -> %s\n",
                       need, (unsigned)s_state.pos, (unsigned)s_state.n_ctx, ok ? "ok" : "refused");
        }
        else if (strncmp(line, "/ctxset ", 8) == 0) {
            uint32_t v = (uint32_t)atoi(line + 8);
            if (v <= s_state.n_ctx) {
                s_state.pos = v;
                con_printf("ctx probe: pos set to %u\n", (unsigned)v);
            } else {
                con_printf("ctx probe: pos must be <= %u\n", (unsigned)s_state.n_ctx);
            }
        }
        else if (strncmp(line, "/ppl ", 5) == 0) ce_eval(atoi(line + 5));
        else if (strncmp(line, "/pplc ", 6) == 0) ppl_on_core(atoi(line + 6), 1);
        else if (strncmp(line, "/pplw ", 6) == 0) {
            char *sp = strchr(line + 6, ' ');
            int per = 96, win = 0;
            if (sp) { per = atoi(line + 6); win = atoi(sp + 1); } else { per = atoi(line + 6); }
            ce_eval_win(per, win);
        }
        else if (strcmp(line, "/rules") == 0) rules_eval();
        else if (strcmp(line, "/bw") == 0) bw_test();
        else if (strcmp(line, "/reset") == 0) { reset_state(); con_printf("reset\n"); }
        else if (strcmp(line, "/replace") == 0 || strcmp(line, "/delete") == 0) {
            int rc = remove(bsp_board()->model_path);
            con_printf("remove model rc=%d -> reboot into upload mode\n", rc);
            vTaskDelay(pdMS_TO_TICKS(300));
            esp_restart();
        } else con_printf("unknown: %s\n", line);
        con_printf("M> ");
    }
}
#endif /* KM_MEASURE */
static void chat_loop(void) {
    static char line[512];
    con_printf("\nChat ready. Commands: /reset /greedy /temp X /maxnew N /bench N /ids ... /quit\n");
    for (;;) {
        con_printf("\nUser: ");
        int n;
        do { n = con_read_line(line, sizeof(line)); } while (n <= 0);
        if (strcmp(line, "/quit") == 0) { con_printf("bye\n"); return; }
        if (strcmp(line, "/reset") == 0) { reset_state(); con_printf("context reset\n"); continue; }
        if (strcmp(line, "/greedy") == 0) { s_temp = 0.0f; con_printf("greedy sampling\n"); continue; }
        if (strncmp(line, "/temp ", 6) == 0) {
            float t = strtof(line + 6, NULL);
            if (t >= 0.0f && t <= 2.0f) { s_temp = t; con_printf("temperature = %.2f\n", (double)t); }
            else con_printf("temperature must be 0..2\n");
            continue;
        }
        if (strncmp(line, "/maxnew ", 8) == 0) {
            int m = atoi(line + 8);
            if (m >= 1 && m <= 512) { s_max_new = m; con_printf("max_new = %d\n", m); }
            else con_printf("maxnew 1..512\n");
            continue;
        }
        if (strncmp(line, "/bench", 6) == 0) {
            int steps = atoi(line + 6);
            if (steps <= 0) steps = 8;
            con_printf("benchmarking %d decode steps...\n", steps);
            bench_decode(steps);
            continue;
        }
        if (strcmp(line, "/upload") == 0) {
            con_printf("entering upload mode\n");
            upload_mode();
            continue;
        }
        if (strncmp(line, "/enc ", 5) == 0) {
            static int eids[512];
            int r = mm_tok_encode(line + 5, eids, 512);
            con_printf("enc %d:", r);
            for (int i = 0; i < r && i < 64; i++) con_printf(" %d", eids[i]);
            con_printf("\n");
            continue;
        }
        if (strncmp(line, "/encp ", 6) == 0) {
            static int eids[512];
            int n = 0;
            int r = mm_tok_encode("<|im_start|>user\n", eids, 512);
            if (r > 0) n += r;
            r = mm_tok_encode(line + 6, eids + n, 512 - n);
            if (r > 0) n += r;
            r = mm_tok_encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", eids + n, 512 - n);
            if (r > 0) n += r;
            con_printf("encp %d:", n);
            for (int i = 0; i < n && i < 64; i++) con_printf(" %d", eids[i]);
            con_printf("\n");
            continue;
        }
        if (strncmp(line, "/ids ", 5) == 0) {
            int ids[256], cnt = 0;
            char *tok = strtok(line + 5, ",");
            while (tok && cnt < 256) { ids[cnt++] = atoi(tok); tok = strtok(NULL, ","); }
            con_printf("prompt ids: %d\n", cnt);
            run_ids(ids, cnt, s_max_new);
            continue;
        }
        chat_text(line);
    }
}

/* ---------------- 本地 AI -> 宠物气泡 ---------------- */

static volatile bool s_gen_busy_unused;

static void host_log(const char *msg) {
    con_printf("[pet] %s\n", msg);
}

static void utf8_trim(char *s) {
    size_t n = strlen(s);
    if (n == 0) return;
    size_t i = n;
    while (i > 0 && (s[i - 1] & 0xC0) == 0x80) i--;
    if (i == 0) { s[0] = 0; return; }
    unsigned char lead = (unsigned char)s[i - 1];
    size_t need = 1;
    if ((lead & 0x80) == 0) need = 1;
    else if ((lead & 0xE0) == 0xC0) need = 2;
    else if ((lead & 0xF0) == 0xE0) need = 3;
    else if ((lead & 0xF8) == 0xF0) need = 4;
    if (n - (i - 1) < need) s[i - 1] = 0;
}

static bool ends_sentence(const char *s) {
    size_t n = strlen(s);
    if (n == 0) return false;
    if (s[n - 1] == '!' || s[n - 1] == '?' || s[n - 1] == '.') return true;
    if (n >= 3) {
        const char *p = s + n - 3;
        if (memcmp(p, "ã", 3) == 0 ||   /* 。 */
            memcmp(p, "ï¼", 3) == 0 ||   /* ！ */
            memcmp(p, "ï¼", 3) == 0)     /* ？ */
            return true;
    }
    return false;
}

static uint32_t s_tok_us[32];   /* 逐 token 解码耗时（抖动统计用） */
static char s_out_text[1024];

static void ai_generate_and_show(const char *user) {
    static const char *prefix = "<|im_start|>user\n";
    static const char *suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    static int ids[512];
    static int ids_out[8];
    static float vals_out[8];
    int n = 0;
    int r = mm_tok_encode(prefix, ids, 512);
    if (r <= 0) return;
    n += r;
    r = mm_tok_encode(user, ids + n, 512 - n);
    if (r <= 0) return;
    n += r;
    r = mm_tok_encode(suffix, ids + n, 512 - n);
    if (r <= 0) return;
    n += r;

    reset_state();
    if (!ensure_ctx(n + 32 + 1)) return;   /* KV 边界保护：prefill + 最多 32 token 生成 */
#ifdef KM_BENCH
    tel_begin_run();
#endif
    int last = 0;
    for (int i = 0; i < n; i++) {
#ifdef KM_BENCH
        int64_t ts = esp_timer_get_time();
#endif
        last = km_decode_step(&s_model, &s_fast, &s_state, ids[i], NULL,
                              ids_out, vals_out, 8, NULL, NULL, NULL, 0);
#ifdef KM_BENCH
        tel_step((uint32_t)s_state.pos, esp_timer_get_time() - ts, TEL_PHASE_PREFILL);
#endif
        if (last < 0) return;
    }
    /* C3: sample with the global temperature (default 0.8) instead of forcing greedy */
    int next = pick_topk(ids_out, vals_out, 8);
    int gen = 0;
    int len = 0;
    int ti = 0;
    s_out_text[0] = 0;
    pet_host_report("working", "……", "thinking");
    int64_t t_gen = esp_timer_get_time();
    while (gen < 32 && next >= 0) {
        if (next == mm_tok_eos()) break;
        char piece[64];
        int pl = mm_tok_decode(&next, 1, piece, sizeof(piece));
        if (pl > 0 && len + pl < (int)sizeof(s_out_text) - 1) {
            memcpy(s_out_text + len, piece, pl);
            len += pl;
            s_out_text[len] = 0;
        }
        gen++;
        utf8_trim(s_out_text);
        if (gen % 3 == 0) { pet_host_report("working", s_out_text, "speaking"); }
        if (gen >= 8 && ends_sentence(s_out_text)) break;
        int64_t ts = esp_timer_get_time();
        last = km_decode_step(&s_model, &s_fast, &s_state, next, NULL,
                              ids_out, vals_out, 8, NULL, NULL, NULL, 0);
        {
            int64_t d = esp_timer_get_time() - ts;
            if (ti < (int)(sizeof(s_tok_us) / sizeof(s_tok_us[0]))) s_tok_us[ti++] = (uint32_t)d;
        }
#if CONFIG_ESP_TASK_WDT_EN
        esp_task_wdt_reset();
#endif
#ifdef KM_BENCH
        tel_step((uint32_t)s_state.pos, esp_timer_get_time() - ts, TEL_PHASE_GEN);
#endif
        if (last < 0) break;
        next = pick_topk(ids_out, vals_out, 8);
    }
    if (len == 0) {
        const char *dots = "……";
        memcpy(s_out_text, dots, strlen(dots) + 1);
    }
    con_printf("[ai] %s\n", s_out_text);
    {
        int64_t dt = esp_timer_get_time() - t_gen;
        con_printf("[ai] %d tok, %.0f ms/tok (%.2f tok/s)\n",
                   gen, (gen > 0) ? (double)dt / 1000.0 / gen : 0.0,
                   (dt > 0) ? 1e6 * gen / (double)dt : 0.0);
    }
    if (ti > 0) {
        /* 逐 token 抖动：min / p50 / p95 / max（ms） */
        uint32_t v[32];
        for (int i = 0; i < ti; i++) v[i] = s_tok_us[i];
        for (int i = 1; i < ti; i++) {
            uint32_t key = v[i];
            int j = i - 1;
            while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; j--; }
            v[j + 1] = key;
        }
        int p95 = (ti * 95) / 100; if (p95 >= ti) p95 = ti - 1;
        con_printf("[ai] token ms: min=%.0f p50=%.0f p95=%.0f max=%.0f (n=%d)\n",
                   v[0] / 1000.0, v[ti / 2] / 1000.0, v[p95] / 1000.0, v[ti - 1] / 1000.0, ti);
        /* Phase 0：抖动是不是"上下文变长 → 注意力变慢"？
         * 打印逐 token 序列（升序 pos）与前半/后半均值；若后半明显更高，
         * 说明所谓抖动主要是 pos 增长，不是调度干扰。 */
        {
            int half = ti / 2;
            double e = 0.0, l = 0.0;
            for (int i = 0; i < half; i++) e += s_tok_us[i];
            for (int i = half; i < ti; i++) l += s_tok_us[i];
            int nl = ti - half;
            con_printf("[prof] token seq ms:");
            for (int i = 0; i < ti; i++) con_printf(" %.0f", s_tok_us[i] / 1000.0);
            con_printf("\n[prof] pos-half: early=%.0f late=%.0f ms (delta=%+.1f%%)\n",
                       half ? e / half / 1000.0 : 0.0,
                       nl ? l / nl / 1000.0 : 0.0,
                       (half && nl && e > 0.0) ? ((l / nl) / (e / half) - 1.0) * 100.0 : 0.0);
        }
    }
#ifdef KM_BENCH
    /* 整轮结束后再吐遥测，打印开销不进入任何一步的计时。 */
    tel_flush(TEL_BUILD_TAG);
#endif
    pet_host_report("waiting_user", s_out_text, "done");
}

#define GEN_TASK_STACK 8192

static StaticTask_t s_gen_tcb;
static StackType_t  s_gen_stack[GEN_TASK_STACK / sizeof(StackType_t)];
static TaskHandle_t s_gen_handle;

static void gen_task(void *arg) {
    (void)arg;
    static const char *prompts[] = {
        "你好，介绍一下你自己",
        "讲个笑话",
        "你现在心情怎么样？",
        "用一句话夸夸我",
    };
    static int idx = 0;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        const char *p = prompts[idx % (int)(sizeof(prompts) / sizeof(prompts[0]))];
        idx++;
        con_printf("[ai] prompt: %s\n", p);
        ai_state_set_busy();
        ai_generate_and_show(p);
        ai_state_set_idle();
    }
}

static void pet_input_cb(const char *evt, const char *action);

static void auto_demo_task(void *arg) {
    (void)arg;
    for (int i = 0; i < 120; i++) {
        if (pet_host_ready()) break;
        vTaskDelay(pdMS_TO_TICKS(500));
    }
    vTaskDelay(pdMS_TO_TICKS(2000));
    con_printf("[pet] auto demo trigger\n");
    pet_input_cb("auto", "boot_demo");
    vTaskDelete(NULL);
}

static void pet_input_cb(const char *evt, const char *action) {
    (void)action;
    /* 只把 SW1 短按当作“和本地 AI 说话”的触发键；摇杆/旋钮继续由设备本地处理。 */
    if (strcmp(evt, "button.sw1.short_press") != 0 && strcmp(evt, "button.encoder.short_press") != 0) return;
    if (s_ai_state != AI_STATE_IDLE) {
        con_printf("[ai] refused: %s\n", ai_state_name(s_ai_state));
        return;
    }
    s_ai_state = AI_STATE_BUSY;
    con_printf("[pet] trigger from %s\n", evt);
    if (s_gen_handle) {
        xTaskNotifyGive(s_gen_handle);
    } else {
        s_ai_state = AI_STATE_IDLE;
    }
}
void app_main(void) {
    int64_t t_app = esp_timer_get_time();
    con_init();
    con_printf("\n==== MiniMind-3 on ESP32-P4 (offline) ====\n");
    con_printf("PSRAM: %u bytes\n", (unsigned)esp_psram_get_size());
    con_printf("board: %s\n", bsp_board()->name);
    if (esp_psram_get_size() < 28u * 1024u * 1024u) {
        ESP_LOGW(TAG, "PSRAM < 28MB: q3e4 (28.6MB) may not fit; use TF streaming or 26M model");
    }

    /* 故障模式：卡不在就每 2 秒重试（不静默停机）；插好卡后自动继续启动。 */
    for (int round = 1; !mount_sd(); round++) {
        con_printf("FAULT: TF card not detected (round %d).\n", round);
        if (round == 1) {
            con_printf("  hint: push the card fully into the slot (it clicks), then wait - no reset needed.\n");
        }
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
    con_printf("T_APP mount=%lld ms\n", (long long)((esp_timer_get_time() - t_app) / 1000));
#ifdef KM_SD_PROBE
    sd_probe();
#endif
    if (!load_model_file(bsp_board()->model_path)) {
        con_printf("model.kmcu not found -> USB upload mode\n");
        upload_mode();   /* never returns (restarts after END) */
        return;
    }
    con_printf("T_APP model=%lld ms\n", (long long)((esp_timer_get_time() - t_app) / 1000));
    if (!kernel_init()) {
        /* 故障模式：说清原因并自愈重启，不再静默停机。 */
        con_printf("FAULT: model.kmcu is not usable: %s\n", s_kernel_err[0] ? s_kernel_err : "unknown");
        con_printf("  hint: replace model.kmcu with a valid image, or rename it away to enter upload mode.\n");
        con_printf("  restarting in 10 s ...\n");
        vTaskDelay(pdMS_TO_TICKS(10000));
        esp_restart();
    }
    con_printf("T_APP kernel=%lld ms\n", (long long)((esp_timer_get_time() - t_app) / 1000));
    if (mm_tok_load("/sdcard/tokenizer.bin") == 0) {
        con_printf("tokenizer loaded\n");
    ESP_LOGI(TAG, "PSRAM free after tokenizer: %u B", (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    } else {
        con_printf("tokenizer load failed\n");
    }

    /* Standalone mode: no PC. Drive the HachimoDock pet over USB-A and answer
     * its input events with the local MiniMind model. */
#ifdef KM_BENCH
    con_printf("\n=== BENCH (KM_BENCH) ===\n");
    bench_decode(8);
#endif

#ifdef KM_MEASURE
#ifdef KM_MEASURE_PET
    /* 测量 + 宠物：先起宠物栈，再进测量循环（用于"坞在线时的并发抖动"测量）。 */
    pet_host_set_logger(host_log);
    pet_host_set_input_cb(pet_input_cb);
    s_gen_handle = xTaskCreateStaticPinnedToCore(gen_task, "gen", GEN_TASK_STACK, NULL, 3,
                                                 s_gen_stack, &s_gen_tcb, 1);
    pet_host_start();
    con_printf("=== MEASURE + PET MODE ===\n");
#endif
    measure_loop();
#endif

    con_printf("T_APP ready=%lld ms\n", (long long)((esp_timer_get_time() - t_app) / 1000));
    pet_host_set_logger(host_log);
    pet_host_set_input_cb(pet_input_cb);
    /* gen 任务常驻：静态栈一次分配，SW1 触发走任务通知，不再每次创建 16 KB 任务。 */
    s_gen_handle = xTaskCreateStaticPinnedToCore(gen_task, "gen", GEN_TASK_STACK, NULL, 3,
                                                 s_gen_stack, &s_gen_tcb, 1);
    if (!s_gen_handle) {
        con_printf("gen task create failed\n");
    }
    pet_host_start();
    pet_host_report("waiting_user", "你好，我是 ALINTEK 板上的本地 AI，按一下摇杆中键（或板载 SW1）试试", "idle");
    /* boot auto-demo disabled: the pet now waits for an explicit SW1 press */
    con_printf("standalone mode: waiting for pet input\n");
    for (;;) {
        /* 现场诊断：串口输入 /tasks 打印任务表（生产固件也保留这条） */
        static char cmd[64];
        int n = con_read_line(cmd, sizeof(cmd));
        if (n > 0) {
            if (strcmp(cmd, "/tasks") == 0) {
                tasks_dump();
            } else if (strcmp(cmd, "/gen") == 0) {
                /* 现场触发一次本地生成（等价 SW1），用于量测 gen 任务的真实栈水位 */
                con_printf("[console] trigger generation\n");
                pet_input_cb("button.sw1.short_press", "console");
            } else {
                con_printf("unknown: %s (try /tasks or /gen)\n", cmd);
            }
        }
        vTaskDelay(pdMS_TO_TICKS(100));
    }
}



