# paper/ - 历史归档（已结束）

本目录保留 IEEE Embedded Systems Letters 投稿期的评测脚本与测量数据，仅作历史归档。

- 投稿：IEEE ESL，Manuscript ID `IEEE-ESL-Nov-26-0955`，2026-11-06 投出。
- 结果：**2026-11-29 Desk Reject**（编辑理由：更像 technical report、缺少与 SOTA 的定量对比）；
  不计划按原稿重投。
- 当前项目的性能口径以 `docs/MEASUREMENTS.md` 的 AIOS 一节为准，不再引用投稿版数字。

保留内容（可复核）：

- `host_ce.py`, `host_rules.py`, `make_figures.py`, `parse_device_log.py`, `score_prompts.py`
- `eval_prompts.json`, `eval_prompts_100.json`, `heldout_*.json/txt`
- `measurements/`（CE 表、评测输出、设备日志）
- `ACKNOWLEDGMENT-AI.md`

可部署产物（模型、固件、tokenizer）在仓库根目录与 v0.3.0 release。