"""
预测 P5: 用最优超参数训练 CNN-BiLSTM

输入: result/prediction/samples/h{H}_lb{L}/  (P3 输出)
      result/prediction/params/best_params_h{H}_{mode}.json  (P4 输出; 不存在时用 common.DEFAULT_PARAMS)
输出: result/prediction/models/h{H}_{mode}_seed{seed}.pt          (直接预测)
      result/prediction/models/h{H}_{mode}_seed{seed}_res.pt      (残差预测, --residual)
      result/prediction/models/h{H}_{mode}_seed{seed}_history.json  (每个 epoch 的损失)
      result/prediction/models/h{H}_{mode}_seed{seed}_piem.json     (仅 PIEM 模式: 复现用配置)

模式 (--mode):
    optuna / afsa / hybrid : 超参来源不同, 损失都是 MSE
    mse                     : 与 optuna 完全等价 (基线口径), 只是文件名不同
    piem                    : 峰值感知损失 + 物理一致性包络 (硬投影 + 软约束)
    piem_asym               : 在 piem 基础上再叠加结算口径的非对称权重

损失函数可插拔 (torch_utils.build_criterion):
    criterion(y_pred_raw, y_true, extra) -> (loss, log_dict)
    - mode="mse"       : 纯 MSE (与改动前逐位一致, history 结构也不变)
    - mode="piem"      : L_peak + λ_phy · L_phy
    - mode="piem_asym" : piem + 非对称权重 (系数惰性读自 scheduling/config.py)
    extra 由 p5_train.make_piem_extra_builder 逐 batch 构造, 含 p_cs (B, H) 与 base。
    log_dict 里的 phy / peak / total 会写进 *_history.json 便于复盘。

残差模式 (--form residual, 默认):
    预测 = 持续性基准 + 网络增量, 基准是输入窗口最后一步的实测功率。
    模型内部完成"基准 + 增量"的合成, 所以 loss 仍是绝对功率上的 MSE,
    与直接预测数学等价, 但网络只需学增量, 收敛更快、长步长 (H=16) 更稳。
    残差模型单独存成 *_res.pt, 不覆盖已有的直接预测模型。

形态选择 (--form):
    mse / piem / piem_asym / piem_nophy / piem_nopeak 默认为残差形态
    (见 ABLATION_FLAGS 的 "form" 字段); optuna / afsa / hybrid 仍默认直接形态。
    需要直接形态做历史对照时显式加 --form direct; --residual 作为兼容别名保留。
    p6_evaluate 用同一套规则解析形态, 保证训练与评估指向同一批模型。

PIEM 模式 (--mode piem / piem_asym):
    L_total = L_peak(y, project(y_raw, P_cs)) + λ_phy · L_phy(y_raw, P_cs)
    - y_raw 是网络的最终输出 (残差模式下已含 base, 物理约束作用在最终输出上)
    - P_cs 按 (B, H) 逐预测步展开, 只用输入窗口内的 GHI/温度 (严格因果)
    - project() = clip(0, P_cs) 在训练与推理使用同一份实现
    - 辐照来源默认 ghi_cs (晴空指数持续法): 逐步包络跟随太阳几何,
      多步 (H=4/16) 时晨间爬坡段不再偏紧 (旧口径 ghi 的实测超界率 11%/34%)
    - 回归目标裁剪到包络内 (min(y, P_cs)): 实测值偶尔高于包络时不再产生
      互相打架的梯度; 峰值权重 W(y) 仍按实测值计算

python -m experiments.prediction.p5_train                    # 默认 H=1, mode=optuna, seed=42
python -m experiments.prediction.p5_train --horizon 1 --mode optuna --seeds 42 43 44
python -m experiments.prediction.p5_train --horizon 4 --mode afsa
python -m experiments.prediction.p5_train --horizon 1 --residual   # 残差预测 (默认形态)
python -m experiments.prediction.p5_train --horizon 1 --form direct  # 直接预测 (历史对照)
python -m experiments.prediction.p5_train --horizon 1 --mode piem --seeds 42 43 44
python -m experiments.prediction.p5_train --horizon 1 --mode piem_asym --piem-lambda-phy 0.1
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import (CLEANED_CSV, DEFAULT_PARAMS, MODELS_DIR,
                                PARAMS_DIR, PIEM_DEFAULT_IRRADIANCE,
                                PIEM_DEFAULT_LAMBDA_PHY,
                                PIEM_DEFAULT_PEAK_LAMBDA,
                                PIEM_DEFAULT_PEAK_THRESHOLD, PRED_RESULT_DIR,
                                _CFG_SUFFIX, sample_dir, set_seed, setup_logger)
from experiments.common import model_path as common_model_path
from experiments.prediction.models import build_model, load_base_stats
from experiments.prediction.torch_utils import (build_criterion, get_device, make_loader,
                                       train_with_early_stop)

# PIEM 模块是预测层的内部实现 (不反向依赖预测层), 用绝对导入保证
# `python -m experiments.prediction.p5_train` 与 `python experiments/prediction/p5_train.py`
# 两种方式都能跑通; 文件存在即 PIEM 可用, 不再有 ImportError 回退。
from experiments.prediction import piem

PIEM_AVAILABLE = True

MAX_EPOCHS = 20
PATIENCE = 5

# 训练模式: 纯 MSE 的三个超参来源 + mse 基线别名 + 两个 PIEM 变体 + 两个消融臂
#   mse        : 基线口径 (与 optuna 等价, 只是模型文件名不同)
#   piem       : 物理约束 + 峰值感知 (对称误差口径) —— 完整模型
#   piem_asym  : 再叠加结算口径的非对称权重 (对光伏高估误差加权)
#   piem_nophy : 消融臂 —— 去物理一致性 (无 P_cs / 无硬投影 / 无 L_phy / 不裁剪目标)
#   piem_nopeak: 消融臂 —— 去峰值感知 (W(y) ≡ 1, 保留硬投影 + L_phy + 目标裁剪)
TRAIN_MODES = ["optuna", "afsa", "hybrid", "mse", "piem", "piem_asym",
               "piem_nophy", "piem_nopeak"]
PARAMS_MODE = {"mse": "optuna", "piem": "optuna", "piem_asym": "optuna",
               "piem_nophy": "optuna", "piem_nopeak": "optuna"}
PIEM_MODES = {"piem", "piem_asym", "piem_nophy", "piem_nopeak"}

# 消融开关: 模式 -> {use_physical, use_peak_weight, form}
# 物理一致性 = L_phy 软项 + 硬投影 + 目标裁剪; 峰值感知 = W(y) 加权
# form = 该模式的默认预测形态:
#   "residual" = 残差预测 (输出 = 持续性基准 + 网络增量), 本项目的生产模型
#   "direct"   = 直接预测 (网络直接输出绝对功率), 仅作历史对照保留
# mse / piem* 默认走残差形态; 需要直接形态做历史对照时显式加 --form direct。
ABLATION_FLAGS = {
    "mse":         {"use_physical": None, "use_peak_weight": None, "form": "residual"},
    "piem":        {"use_physical": True,  "use_peak_weight": True,  "form": "residual"},
    "piem_asym":   {"use_physical": True,  "use_peak_weight": True,  "form": "residual"},
    "piem_nophy":  {"use_physical": False, "use_peak_weight": True,  "form": "residual"},
    "piem_nopeak": {"use_physical": True,  "use_peak_weight": False, "form": "residual"},
}


def default_form(mode: str) -> str:
    """模式的默认预测形态: "residual" 或 "direct"。"""
    return ABLATION_FLAGS.get(mode, {}).get("form", "direct")


def resolve_form(mode: str, form: str | None = None, residual: bool = False) -> bool:
    """把 CLI 的形态参数解析成 residual 布尔值。

    优先级: --form 显式指定 > 兼容用的 --residual > 模式默认形态 (ABLATION_FLAGS)。
    """
    if form:
        return form == "residual"
    if residual:
        return True
    return default_form(mode) == "residual"


def search_params_path(horizon: int, mode: str) -> Path:
    """配置特定的超参数文件路径"""
    base = PRED_RESULT_DIR / "params"
    if _CFG_SUFFIX:
        base = base / _CFG_SUFFIX
    return base / f"best_params_h{horizon}_{mode}.json"


def model_path(horizon: int, mode: str, seed: int, residual: bool = False) -> Path:
    """模型文件路径。残差模型带 _res 后缀, 与直接预测的模型互不覆盖。"""
    path = common_model_path(horizon, mode, seed)
    if residual:
        path = path.with_name(path.stem + "_res.pt")
    return path


def piem_config_path(horizon: int, mode: str, seed: int, residual: bool = False) -> Path:
    """PIEM 配置 json 路径 (与模型同目录)。"""
    return model_path(horizon, mode, seed, residual).with_name(
        model_path(horizon, mode, seed, residual).stem + "_piem.json")


def load_params_with_mode(horizon: int, mode: str, residual: bool = False) -> dict:
    """读取超参数: 优先用指定模式的搜索结果, 否则用 DEFAULT_PARAMS。

    mse / piem / piem_asym 复用 optuna 的搜索结果, 只改损失函数。
    残差模式优先找 *_res.json (在残差模型上搜的结果), 没有则退回普通结果。
    """
    mode = PARAMS_MODE.get(mode, mode)
    candidates = []
    if residual:
        candidates.append(search_params_path(horizon, mode + "_res"))
    candidates.append(search_params_path(horizon, mode))
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["params"]
    return dict(DEFAULT_PARAMS)


def target_timestamps(horizon: int, lookback: int, n_total: int) -> np.ndarray:
    """重建每个样本的目标时刻矩阵 (n_total, H)。

    P3 只保存了 val/test 的第一个预测点时刻, 训练还需要全部样本的时刻,
    这里按 P3 相同的切片规则从清洗后的 CSV 重建 (ts[i] = df.timestamp[i + lookback])。
    """
    df = pd.read_csv(CLEANED_CSV, parse_dates=["timestamp"])
    ts = df["timestamp"].to_numpy()
    expected = lookback + n_total + horizon - 1
    if len(ts) != expected:
        raise RuntimeError(f"清洗后 CSV 行数 {len(ts)} 与样本数不匹配 (期望 {expected}), "
                           f"请重新运行 p3_prepare_samples")
    first = ts[lookback:lookback + n_total]
    steps = np.arange(horizon) * np.timedelta64(15, "m")
    return first[:, None] + steps


def check_timestamps(d: Path, ts_all: np.ndarray, n_train: int, n_val: int) -> None:
    """交叉校验重建的时间戳与 P3 保存的 val/test 时间戳一致 (防止样本与 CSV 错位)。"""
    for name, offset in (("val", n_train), ("test", n_train + n_val)):
        path = d / f"{name}_timestamps.csv"
        if not path.exists():
            continue
        saved = pd.to_datetime(pd.read_csv(path)["timestamp"]).to_numpy()
        if not np.array_equal(saved, ts_all[offset:offset + len(saved), 0]):
            raise RuntimeError(f"{name} 时间戳与 CSV 重建结果不一致, 样本可能已过期")


def make_piem_extra_builder(cfg: piem.PIEMConfig, builder: piem.PcsBuilder, ts_all: np.ndarray,
                            residual: bool = False):
    """构造 extra_builder: 逐 batch 生成损失需要的附加量。

    训练循环里每个 batch 的调用顺序:
        y_pred  : 网络最终输出 (残差模式下模型内部已合成 base + Δ)
        y_true  : 实测 power_pu
        x       : 输入窗口 (只用最后一帧的 GHI/温度, 严格因果)
        ts_idx  : 样本在 ts_all 里的索引 -> 目标时刻 (n, H)

    extra 内容:
        p_cs           : (B, H) 逐预测步物理上界 (p.u.) —— 每一步用自己的目标时刻算几何量
        base           : (B, 1) 残差基准 (输入窗口最后一步实测功率), 非残差模式为 None
        y_pred_is_delta: False —— models.CNN_BiLSTM.forward 已把 base 加到输出上,
                         所以 loss 收到的就是最终输出 (base + Δ), 而不是增量 Δ
    """
    def extra_builder(x, extra_tensors):
        extra = {
            "p_cs": None,
            "base": None,
            "y_pred_is_delta": False,
        }
        if cfg.use_physical:
            ts_idx = extra_tensors[0].detach().cpu().numpy()
            ta, ghi = builder.last_frame_weather(x)          # 窗口内历史值
            p_cs = builder.build(ts_all[ts_idx], ta, ghi)     # (B, H) 逐预测步展开
            extra["p_cs"] = torch.as_tensor(p_cs, dtype=x.dtype, device=x.device)
        if residual:
            # 残差基准 = 输入窗口最后一步的实测功率 (power_pu_lag_0, 反标准化)
            base = x[:, -1, 0] * builder.x_std[0] + builder.x_mean[0]
            extra["base"] = base.unsqueeze(-1)            # (B, 1)
        return extra

    return extra_builder


def train(horizon: int, mode: str, seed: int, logger, residual: bool = False,
          piem_kwargs: dict | None = None) -> dict:
    d = sample_dir(horizon)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    X_train, y_train = np.load(d / "X_train.npy"), np.load(d / "y_train.npy")
    X_val, y_val = np.load(d / "X_val.npy"), np.load(d / "y_val.npy")
    params = load_params_with_mode(horizon, mode, residual=residual)
    params_file = search_params_path(horizon, PARAMS_MODE.get(mode, mode))
    out_mode = mode

    logger.info("H=%d mode=%s seed=%d residual=%s | train=%d val=%d | 超参数来源: %s | %s",
                horizon, out_mode, seed, residual, len(X_train), len(X_val),
                params_file.name if params_file.exists() else "DEFAULT_PARAMS", params)

    set_seed(seed)
    base_stats = load_base_stats(d) if residual else None
    model = build_model(meta["n_features"], meta["lookback"], horizon, params,
                        residual=residual, base_stats=base_stats)
    if residual:
        logger.info("残差模式: 基准 = 输入窗口最后一步实测功率 (power_pu_lag_0), "
                    "反标准化均值=%.6f 标准差=%.6f", base_stats[0], base_stats[1])
    bs = int(params["batch_size"])
    t0 = time.time()

    if mode in PIEM_MODES:
        piem_kwargs = piem_kwargs or {}
        over_penalty, under_penalty = piem.load_penalty_weights()
        flags = ABLATION_FLAGS.get(mode, {})
        cfg = piem.PIEMConfig(
            lambda_phy=piem_kwargs.get("lambda_phy", PIEM_DEFAULT_LAMBDA_PHY),
            peak_threshold=piem_kwargs.get("peak_threshold", PIEM_DEFAULT_PEAK_THRESHOLD),
            peak_lambda=piem_kwargs.get("peak_lambda", PIEM_DEFAULT_PEAK_LAMBDA),
            irradiance=piem_kwargs.get("irradiance", PIEM_DEFAULT_IRRADIANCE),
            over_penalty=over_penalty, under_penalty=under_penalty,
            use_physical=flags.get("use_physical", True),
            use_peak_weight=flags.get("use_peak_weight", True),
        )
        scaler = json.loads((d / "scaler_params.json").read_text(encoding="utf-8"))
        builder = piem.PcsBuilder(cfg, scaler["x_mean"], scaler["x_std"], scaler["feature_cols"])

        n_train, n_val = len(X_train), len(X_val)
        n_total = n_train + n_val + meta["n_test"]
        ts_all = target_timestamps(horizon, meta["lookback"], n_total)
        check_timestamps(d, ts_all, n_train, n_val)

        criterion = build_criterion(mode, piem_cfg=cfg)
        extra_builder = make_piem_extra_builder(cfg, builder, ts_all, residual=residual)

        logger.info("PIEM 配置: λ_phy=%.3f P_threshold=%.3f λ_peak=%.3f 辐照=%s "
                    "γ_P=%.4f η_inv=%.2f η_deg=%.2f NOCT=%.1f | 非对称权重 OVER=%.2f UNDER=%.2f "
                    "| 消融开关 use_physical=%s use_peak_weight=%s",
                    cfg.lambda_phy, cfg.peak_threshold, cfg.peak_lambda, cfg.irradiance,
                    cfg.gamma_p, cfg.eta_inv, cfg.eta_deg, cfg.noct,
                    cfg.over_penalty, cfg.under_penalty,
                    cfg.use_physical, cfg.use_peak_weight)

        # ts_idx: 全局样本下标 (train 从 0 开始, val 接在 train 之后), 用于取目标时刻
        model, history = train_with_early_stop(
            model,
            make_loader(X_train, y_train, bs, shuffle=True,
                        ts_idx=np.arange(n_train)),
            make_loader(X_val, y_val, bs, shuffle=False,
                        ts_idx=n_train + np.arange(n_val)),
            lr=float(params["lr"]), max_epochs=MAX_EPOCHS, patience=PATIENCE,
            device=get_device(), progress=True, criterion=criterion,
            extra_builder=extra_builder,
        )
    else:
        # 基线口径: 纯 MSE (与改动前的实现完全一致, 权重与指标逐位相同)
        criterion = build_criterion("mse")
        model, history = train_with_early_stop(
            model,
            make_loader(X_train, y_train, bs, shuffle=True),
            make_loader(X_val, y_val, bs, shuffle=False),
            lr=float(params["lr"]), max_epochs=MAX_EPOCHS, patience=PATIENCE,
            device=get_device(), progress=True, criterion=criterion,
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = model_path(horizon, out_mode, seed, residual=residual)
    torch.save(model.state_dict(), path)
    path.with_name(path.stem + "_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if mode in PIEM_MODES:
        # 单独存一份 PIEM 配置 (不改动 .pt, 保持 state_dict 兼容)
        # 内容包含: λ_phy / λ_peak / P_threshold / P_rated=1.0 / γ_P / η_inv / η_deg /
        # NOCT / 经纬度 / 时区 / 辐照来源 / 非对称权重 —— 全部复现所需量。
        cfg.save(piem_config_path(horizon, out_mode, seed, residual),
                 mode=out_mode, seed=seed, horizon=horizon, residual=residual,
                 p_rated_pu=cfg.p_rated_pu,
                 lambda_phy=cfg.lambda_phy,
                 peak_lambda=cfg.peak_lambda,
                 peak_threshold=cfg.peak_threshold,
                 gamma_p=cfg.gamma_p, eta_inv=cfg.eta_inv, eta_deg=cfg.eta_deg,
                 noct=cfg.noct, lat=cfg.lat, lon=cfg.lon, tz=cfg.tz,
                 irradiance=cfg.irradiance,
                 use_physical=cfg.use_physical,
                 use_peak_weight=cfg.use_peak_weight,
                 projection_stage="after_ensemble",
                 per_seed_projection="per_seed",
                 paper_eqs={
                     "L_phy": "Eq. 12-13 (piem.physical_loss, 作用于未投影的 y_raw)",
                     "projection": "Eq. 14c (piem.project = min(max(y_raw,0), P_cs))",
                     "L_peak": "Eq. 16 (piem.PeakAwareLoss)",
                     "W(y)": "Eq. 17 (piem.peak_weight, W=1+λ·clip((y-P_thr)/(P_rated-P_thr),0,1))",
                     "L_total": "Eq. 15a (piem.PIEMLoss.forward)",
                 },
                 note="P_cs 与投影仅在 p.u. 口径计算; 训练用 project(y_raw, P_cs) 做硬投影, "
                      "评估时对集成平均后的 y_pred 再做一次同样的投影。")
    best = min(h["val_loss"] for h in history)
    logger.info("H=%d mode=%s seed=%d residual=%s 完成: 最优 val_loss=%.6f, epochs=%d, 耗时 %.0fs -> %s",
                horizon, out_mode, seed, residual, best, len(history), time.time() - t0, path.name)
    return {"mode": out_mode, "seed": seed, "residual": residual, "best_val_loss": best}


def main():
    parser = argparse.ArgumentParser(description="训练 CNN-BiLSTM")
    parser.add_argument("--horizon", type=int, default=1, choices=[1, 4, 16])
    parser.add_argument("--mode", type=str, default="optuna", choices=TRAIN_MODES,
                        help="optuna/afsa/hybrid/mse: 超参来源 (损失都是 MSE); "
                             "piem: 物理+峰值 (完整模型); piem_asym: 再加非对称权重; "
                             "piem_nophy: 去物理一致性 (消融); piem_nopeak: 去峰值感知 (消融)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--form", type=str, default=None, choices=["residual", "direct"],
                        help="预测形态: residual=残差预测 (持续性基准 + 网络增量, 本项目生产模型); "
                             "direct=直接预测 (网络直接输出绝对功率, 历史对照)。"
                             "不指定时按模式默认: mse/piem* 默认 residual, "
                             "optuna/afsa/hybrid 默认 direct")
    parser.add_argument("--residual", action="store_true",
                        help="[兼容] 等价于 --form residual (被 --form 覆盖)")
    # PIEM 相关超参 (默认值在 common.py, --mode mse 下完全不影响)
    parser.add_argument("--piem-lambda-phy", type=float, default=PIEM_DEFAULT_LAMBDA_PHY,
                        help="物理一致性损失权重 λ_phy")
    parser.add_argument("--piem-irradiance", type=str, default=PIEM_DEFAULT_IRRADIANCE,
                        choices=list(piem.IRRADIANCE_MODES),
                        help="POA 辐照来源: ghi_cs=晴空指数持续法 (默认, 多步不偏紧); "
                             "ghi=窗口内历史 GHI 沿预测步不变 (多步时包络偏紧); "
                             "clearsky=Haurwitz 晴空模型")
    parser.add_argument("--peak-threshold", type=float, default=PIEM_DEFAULT_PEAK_THRESHOLD,
                        help="峰值阈值 P_threshold (p.u.), 默认 0.7 · P_rated; 低于此值权重恒为 1")
    parser.add_argument("--peak-lambda", type=float, default=PIEM_DEFAULT_PEAK_LAMBDA,
                        help="峰值感知权重系数 λ (满发处权重 = 1 + λ)")
    args = parser.parse_args()
    # 形态默认值来自 ABLATION_FLAGS (mse/piem* -> 残差), --form 可显式覆盖
    residual = resolve_form(args.mode, args.form, args.residual)
    # 直接预测沿用原来的文件名, 残差模式加 _res 后缀 (避免覆盖已有结果)
    tag = "_res" if residual else ""
    logger = setup_logger(f"p5_train_{args.mode}{tag}", f"p5_train_h{args.horizon}_{args.mode}{tag}.log")
    piem_kwargs = {
        "lambda_phy": args.piem_lambda_phy,
        "irradiance": args.piem_irradiance,
        "peak_threshold": args.peak_threshold,
        "peak_lambda": args.peak_lambda,
    }
    for seed in args.seeds:
        train(args.horizon, args.mode, seed, logger, residual=residual,
              piem_kwargs=piem_kwargs)


if __name__ == "__main__":
    main()
