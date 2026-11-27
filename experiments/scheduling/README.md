# 调度层（Scheduling Layer）

把「光伏预测 + 充电负荷 + 分时电价」翻译成「储能充放电 / 充电桩调度 / 购售电申报」的一层。

- **架构说明（分层设计、模块职责、接口契约、参数体系、扩展指南、已知问题）**：[docs/调度层架构说明.md](../../docs/调度层架构说明.md)
- **逐脚本说明（输入、输出、逻辑）**：[docs/模型结构与代码组成详解.md](../../docs/模型结构与代码组成详解.md) 第 3 章

## 文件

| 文件 | 职责 |
|---|---|
| `config.py` | 电价、储能、联络线、弃光、柔性负荷、风险系数 —— 全部调度参数集中于此 |
| `s1_prepare_data.py` | 光储充运行数据 (5 min xlsx) → `data/processed/schedule_15min.csv` (15 min) |
| `dispatch_model.py` | MILP 调度模型 (开题报告式 1-5 ~ 1-14)，`pulp` + CBC 求解 |
| `strategies.py` | 6 种对比策略、MPC 滚动优化、非对称风险修正、误差分位数估计 |
| `settlement.py` | 按实际光伏执行计划并结算费用（含非对称偏差考核） |
| `s2_run_dispatch.py` | 逐日逐时段滚动调度 + 实际结算 + 各策略对比 + 汇总出图 |

## 运行

```bash
python -m experiments.scheduling.s1_prepare_data     # 前置: 需 data/schedule_data/*.xlsx
python -m experiments.scheduling.s2_run_dispatch      # 全量, 约 10 分钟
python -m experiments.scheduling.s2_run_dispatch --days 2 --strategies no_control mpc_model   # 快速试跑
```

输出：`result/scheduling/steps_<策略>.csv`、`summary.csv`、`figures/*.png`。
