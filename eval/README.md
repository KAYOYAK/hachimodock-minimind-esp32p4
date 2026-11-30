# eval/ - 评测与复现归档

本目录保留端侧评测所需的脚本与数据，用于复现 `docs/MEASUREMENTS.md` 中的 CE、
规则评分与 prompt 集合。

保留内容：

- `host_ce.py`, `host_rules.py`, `make_figures.py`, `parse_device_log.py`, `score_prompts.py`
- `eval_prompts.json`, `eval_prompts_100.json`, `heldout_*.json/txt`
- `measurements/`（CE 表、评测输出、设备日志）

可部署产物（模型、固件、tokenizer）在仓库根目录与 v0.3.0 release。