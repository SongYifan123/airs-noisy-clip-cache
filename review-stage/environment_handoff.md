# 环境交接验证

2026-11-29，fresh task `/root/aris_environment_handoff`。

验证者只读取 ARIS run-experiment 技能及本机环境记录，逐字运行三条已写明命令，没有临场修复或修改源码。三条命令均退出 0：

1. `.venv/bin/python scripts/smoke.py`：WITNESS / PASS。
2. `.venv/bin/python scripts/check_handoff.py`：HANDOFF_WITNESS；主数据集官方测试特征完整、归一化，模型元数据版本匹配。
3. `.venv/bin/python scripts/evaluate.py --config configs/pilot.json --dataset cifar10 --output tmp/handoff_pilot.jsonl`：28 个条件完成，结束行为 `COMPLETE handoff_pilot.jsonl seconds=0.7`。

没有执行差异。此验证覆盖环境、数值不变量和缓存探索实验路径，不冒充科学结果验收、跨模型审稿或完整代码审计。
