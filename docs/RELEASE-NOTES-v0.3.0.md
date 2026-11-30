# v0.3.0 — AI-oriented runtime（AIOS）

本版把 OS 侧工作并入主项目，主项目从此只有一种运行形态（AIOS），不再保留论文态/回退预设。

## 性能（真机实测）

| 指标 | 值 |
|---|---|
| 解码（测量版 `/benchc 1 8`） | **696 ms/token ≈ 1.44 tok/s** |
| 解码（产品路径，带宠物坞） | **745 ms/字**（p50 746 / p95 765） |
| 相对 row-expanded fp32 基线 5,833 ms | **8.4×** |
| 冷启动 | **3.16 s** 应用内 ready（复位到可用 ≈4.8 s） |
| 模型加载 | **2.3 s**（64 KiB 内部缓冲） |
| CE | **6.660668**（与主机 fp32 一致，双核各自验证） |

## 本版内容

- **内核**：双核 GEMV 行切分、PIE int8×int16 点积、12 位 LUT 解包、内核单文件 `-O3`；
  每项都有开关（`-NoDual` / `-NoPie` / `-NoKmcO3`）。
- **运行时**：静态内存规划（零运行期分配）、KV 边界保护、可恢复故障模式、推理状态机、
  IDF 任务看门狗（TWDT）自愈。
- **可观测性**：TELEM 遥测、`/tasks`（每任务 CPU 占用 + 上下文切换计数）、`/intr`、`/rtostest`。
- **结构**：BSP 分层（`bsp.h` + `bsp_atk_p4.c`）、`docs/ARCHITECTURE.md`。
- **构建**：`tools/verify.ps1` 一条命令验证双核 CE 与速度；`-Measure` / `-Debug` 两种构建。

## 兼容性

- ESP-IDF **v6.1.1**（FreeRTOS V10.5.1 SMP modified）；旧版 6.1-rc1 不再验证。
- 协议不变（`pet-usb-jsonl-v3`，CH343 4 Mbaud）。
- **不提供论文态预设**：论文已于 2026-11-29 被 Desk Reject，不再复现 1,612 ms 口径；
  历史数字仅保留在 `docs/MEASUREMENTS.md` 与私有归档中。

## 验证

```powershell
pwsh -File tools\build_firmware.ps1 -Measure
pwsh -File tools\verify.ps1     # 期望：ce_core1 = ce_core0 = 6.660668，bench ≈ 696 ms
```