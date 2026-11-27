# PIEM 损失函数消融实验方案

> 状态: **已于 2026-11-21 执行完毕**。本文档是执行前固定的实验设计与代码改动清单；
> 执行结果见 `reports/PIEM消融实验报告.md`（数据产物：`result/prediction/ablation/`）。
>
> 前置文档: `reports/PIEM损失函数实验报告.md` (对照组设计与已有结论)。

---

## 1. 目的

`reports/PIEM损失函数实验报告.md` 已经证明: PIEM 相对 MSE 基线的收益集中在**峰值精度**与
**物理可行性**, 而 RMSE 在 H=1/H=4 与基线打平、在 H=16 直接预测上甚至显著退化。
但那份实验只做了"有 PIEM vs 无 PIEM"的整体对比, 没有回答:

1. 物理一致性机制(包络 + 硬投影 + L_phy 软项)到底贡献了多少?
2. 峰值感知权重 W(y) 到底贡献了多少?
3. 两者的作用是叠加的, 还是互相替代的?

消融实验就是把这两个机制逐个拆掉, 在同一套超参、同一批种子、同一份测试集上做析因对比,
从而给出**可归因**的结论, 而不是"整体变好/变差"。

---

## 2. 消融矩阵 (2×2 析因设计)

PIEM 损失由两个可独立开关的机制组成:

- **物理一致性** (`use_physical`): L_phy 软约束项 + 硬投影 `clip(x, 0, P_cs)` + 回归目标裁剪 `clip_target`
- **峰值感知** (`use_peak_weight`): 权重 `W(y) = 1 + λ · min(max((y − P_threshold)/(P_rated − P_threshold), 0), 1)`
  (2026-11-21 起由指数形式 `1 + λ·exp((y−P_thr)/P_rated)` 改为分段线性截顶形式:
  阈值以下恒为 1, 满发处 1 + λ = 2.5; 本方案记录的实验仍按指数权重执行)

| 臂 | 模式名 | use_physical | use_peak_weight | 实际损失 | 推理投影 | 数据来源 |
|---|---|---|---|---|---|---|
| **A 完整模型** | `piem` | True | True | `L_peak + 0.1·L_phy`, ŷ = project(y_raw) | 有 | **复用**现有 18 个产物 |
| **B 去物理一致性** | `piem_nophy` | False | True | 纯加权 MSE, ŷ = y_raw, 目标不裁剪 | 无 | **新训练** 18 次 |
| **C 去峰值感知** | `piem_nopeak` | True | False | `MSE(min(y,P_cs), project(y_raw))`, W≡1 | 有 | **新训练** 18 次 |
| **D 两者皆去** | `mse` | False | False | 纯 MSE | 无 | **复用**现有 18 个产物 |

四臂构成完整的 2×2 析因设计:

- 峰值感知的净效应 = (A − C) 与 (B − D)
- 物理一致性的净效应 = (A − B) 与 (C − D)
- 交互项可由两两差值之差直接算出

### 2.1 A 臂复用的核对结论

已逐一读取全部 36 份现有 `result/prediction/models/two_stage_sigma3/*_piem.json`, 其中
`mode == "piem"` 的 18 份 (3 步长 × 2 形态 × 3 种子) 配置**完全一致**:

| 字段 | 值 |
|---|---|
| irradiance | `ghi_cs` (晴空指数持续法) |
| clip_target | `true` |
| lambda_phy | `0.1` |
| peak_lambda | `1.5` |
| peak_threshold | `0.7` |
| p_rated_pu | `1.0` |

因此 A 臂直接复用, "完整模型"一行与 `reports/PIEM损失函数实验报告.md` §5.1 的主表逐位一致。
D 臂 (`mse`) 同样复用现有产物。

### 2.2 单位口径

每臂 = 3 个预测步长 (H=1 / 4 / 16) × 2 种预测形态 (直接预测 / 残差预测) × 3 个种子 (42/43/44)
= **6 个实验单元 × 3 种子 = 18 次训练**。新增两个臂合计 **36 次训练 + 12 次评估**。

---

## 3. 代码改动清单

### 3.1 `experiments/prediction/piem.py`

`PIEMConfig` 增加两个字段 (默认 `True`):

```python
use_physical: bool = True     # False: 不构造 P_cs, 不硬投影, 不加 L_phy, 不裁剪目标
use_peak_weight: bool = True  # False: W(y) ≡ 1 (退化为普通 MSE)
```

- `PIEMLoss.forward_with_parts` 按 `use_physical` 分支:
  - `True` → 现有逻辑不变 (`y_hat = project(y_raw, P_cs)`; `y_target = min(max(y_true,0), P_cs)`;
    `total = L_peak + λ_phy·L_phy`)
  - `False` → `y_hat = y_raw`; `y_target = y_true`; `l_phy = 0`; `total = L_peak`
- `PeakAwareLoss.forward` 增加 `use_peak_weight` 分支 (`W ≡ 1`)。
  用**显式 flag** 而不是 `peak_lambda = 0` 隐式表达, 让落盘的 `*_piem.json` 自描述。
- 向后兼容: 旧 `*_piem.json` 没有这两个字段时, `PIEMConfig.from_dict` 用默认值 `True` 补齐,
  现有 `piem` / `piem_asym` 产物照常可读。

### 3.2 `experiments/prediction/torch_utils.py`

- `piem_criterion` 中 `extra['p_cs']` 的必填校验放宽: 当 `cfg.use_physical = False` 时允许 `p_cs=None`。
- `build_criterion` 接受 `piem_nophy` / `piem_nopeak` 两个新模式 (走 PIEM 判据, 非对称=False)。

### 3.3 `experiments/prediction/p5_train.py`

- `TRAIN_MODES += ["piem_nophy", "piem_nopeak"]`
- `PARAMS_MODE += {"piem_nophy": "optuna", "piem_nopeak": "optuna"}`
  —— **超参与完整模型完全相同**, 只换损失函数 (控制变量)。
- `PIEM_MODES` 加入两个新模式; `use_physical = False` 时跳过 `PcsBuilder` 与 P_cs 构造 (省算力),
  `extra` 不放 `p_cs`。
- `cfg.save()` 把两个 flag 写进 `*_piem.json`。

### 3.4 `experiments/prediction/p6_evaluate.py`

- `--mode` 选项加入两个新模式。
- 把 `if "piem" in mode:` 分支里的投影改为**配置驱动**:
  - `cfg.use_physical = True` → `y_pred = project_np(y_pred_raw, p_cs)`, `projection_stage = "after_ensemble"`
  - `cfg.use_physical = False` → `y_pred = y_pred_raw`, `projection_stage = None`
- **P_cs 仍然要算**: B 臂的核心诊断指标是"预测越界率", 没有 P_cs 就测不出来。
- `metrics.json` 增加 `use_physical` / `use_peak_weight` 字段。

### 3.5 新增 `experiments/prediction/p11_ablation_summary.py`

把报告 §5.3 的一次性统计脚本固化成可复现脚本, 输出:

1. **主表**: RMSE / MAE / MAPE / R² / Peak_MAE / 夜间非零率 (4 臂 × 6 单元)
2. **机制诊断表**: 白天预测越界率 (`y_pred > P_cs`)、触顶率 (`|y_pred − P_cs| < ε`)、
   白天归零率、夜间非零率、实测超包络率
   (P_cs 必须复用 `piem.build_p_cs` 复算, 不自己重写)
3. **损失分项**: 从 `*_history.json` 的 `train_parts` 统计 peak / phy 占比
4. **显著性**: 按天分块的配对 bootstrap (自然日为块, 重采样 5000 次, 95% CI),
   Δ = 消融臂 − 完整模型, 以及消融臂 − mse
5. 产物写到 `result/prediction/ablation/` (`ablation_summary.md` / `.csv` / `.json`)

### 3.6 `experiments/prediction/test_piem.py`

补 3 条单测, 守护"复用 A/D 两臂"的前提:

- `use_physical=True & use_peak_weight=True` 与手写参考公式**逐位相等**
- `use_physical=False` 时输出不被裁剪、不被投影
- `use_peak_weight=False` 时 W ≡ 1

---

## 4. 复现命令

```bash
# 训练 (2 个新臂 × 6 单元 × 3 种子 = 36 次)
python -m experiments.prediction.p5_train --horizon {1,4,16} --mode piem_nophy --seeds 42 43 44 [--residual]
python -m experiments.prediction.p5_train --horizon {1,4,16} --mode piem_nopeak --seeds 42 43 44 [--residual]

# 评估 (12 次, 每个单元 3 种子集成)
python -m experiments.prediction.p6_evaluate --horizon {1,4,16} --mode piem_nophy --seeds 42 43 44 [--residual]
python -m experiments.prediction.p6_evaluate --horizon {1,4,16} --mode piem_nopeak --seeds 42 43 44 [--residual]

# 汇总
python -m experiments.prediction.p11_ablation_summary
```

---

## 5. 产出物

| 类别 | 路径 | 数量 |
|---|---|---|
| 权重 | `result/prediction/models/two_stage_sigma3/h{H}_piem_{nophy,nopeak}_seed{42,43,44}[_res].pt` | 36 |
| 训练历史 | 同目录 `_history.json` | 36 |
| 损失配置 | 同目录 `_piem.json` | 36 |
| 预测 CSV | `result/prediction/predictions/two_stage_sigma3/h{H}_piem_{nophy,nopeak}[_res]_{test,val}.csv` | 24 |
| 指标 JSON | 同目录 `_metrics.json` | 12 |
| 曲线图 | `result/prediction/figures/two_stage_sigma3/` | 12 |
| 汇总 | `result/prediction/ablation/ablation_summary.{md,csv,json}` | 3 |
| 报告 | `reports/PIEM消融实验报告.md` | 1 |

---

## 6. 工时估算

| 环节 | 次数 | 单次耗时 | 合计 |
|---|---|---|---|
| 训练 | 36 | 10–40 s (历史日志实测) | 15–20 min |
| 评估 | 12 | 15–40 s | 5 min |
| 汇总 | 1 | ~1 min | 1 min |
| **合计** | | | **约 25 min** |

---

## 7. 口径说明与风险 (写报告时必须交代)

1. **超参来源**: 四个臂全部使用同一套 optuna 搜索结果, 而这套超参当初是对 MSE 目标搜出来的。
   消融的正确口径是"固定超参、只换损失函数", 报告中必须写明, 否则会被质疑为"新臂没重新调参"。
2. **C 臂 (去峰值感知) 不是纯 MSE**: 它保留了目标裁剪 `min(y_true, P_cs)`, 所以是
   "带物理裁剪的普通 MSE"。这是刻意设计 —— 只摘掉峰值权重这一个变量。
   C 与 D (`mse`) 的差别恰好就是物理一致性的净效应。
3. **B 臂 (去物理一致性) 评估时不投影, 但仍计算 P_cs**: 用于统计越界率。
   预期 B 臂夜间非零率回到 ~100%、白天越界率显著大于 0 —— 这正是要验证的因果链。
4. **复用 A/D 两臂的前提**: 代码改动只是在现有路径外包一层默认 `True` 的分支,
   `piem` 与 `mse` 的执行路径不变; `test_piem.py` 的三条单测作为回归护栏。
   既有报告 §5.1 / §5.3 的数字因此仍然有效, 可直接作为对照行。
5. **产物管理**: 消融新增约 156 个结果文件; 工作区现有约 216 个未提交的结果文件。
   建议消融跑完后一次性决定提交策略, 而不是边跑边提交。
6. **不含 `piem_asym`**: 现有报告已判定 `piem_asym` 应废弃 (Peak_MAE 差 32%–60%),
   本次消融不在已否决的分支上消耗算力。
