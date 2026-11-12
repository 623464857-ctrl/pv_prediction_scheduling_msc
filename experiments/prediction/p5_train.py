"""
预测 P5: 用最优超参数训练 CNN-BiLSTM

输入: result/prediction/samples/h{H}_lb{L}/  (P3 输出)
      result/prediction/params/best_params_h{H}_{mode}.json  (P4 输出; 不存在时用 common.DEFAULT_PARAMS)
输出: result/prediction/models/h{H}_{mode}_seed{seed}.pt          (直接预测)
      result/prediction/models/h{H}_{mode}_seed{seed}_res.pt      (残差预测, --residual)
      result/prediction/models/h{H}_{mode}_seed{seed}_history.json  (每个 epoch 的损失)

残差模式 (--residual):
    预测 = 持续性基准 + 网络增量, 基准是输入窗口最后一步的实测功率。
    模型内部完成"基准 + 增量"的合成, 所以 loss 仍是绝对功率上的 MSE,
    与直接预测数学等价, 但网络只需学增量, 收敛更快、长步长 (H=16) 更稳。
    残差模型单独存成 *_res.pt, 不覆盖已有的直接预测模型。

python -m experiments.prediction.p5_train                    # 默认 H=1, mode=optuna, seed=42
python -m experiments.prediction.p5_train --horizon 1 --mode optuna --seeds 42 43 44
python -m experiments.prediction.p5_train --horizon 4 --mode afsa
python -m experiments.prediction.p5_train --horizon 1 --residual   # 残差预测
python -m experiments.prediction.p5_train --horizon 1 --piem   # 物理约束 + 峰值感知 (PIEM)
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
from experiments.common import (CLEANED_CSV, DEFAULT_PARAMS, MODELS_DIR, PARAMS_DIR,
                                PRED_RESULT_DIR, RAW_WEATHER_CSV, _CFG_SUFFIX,
                                sample_dir, set_seed, setup_logger)
from experiments.common import model_path as common_model_path
from experiments.prediction.models import build_model, load_base_stats
from experiments.prediction.torch_utils import get_device, make_loader, train_with_early_stop

try:  # PIEM (物理约束 + 峰值感知) 是可选模块, 没装也不影响其他模式
    from experiments.prediction.piem import (PIEM_CONFIG, load_weather_solar_alt,
                                             piem_loss, prepare_pcs_samples)
    PIEM_AVAILABLE = True
except ImportError:  # pragma: no cover - 取决于本地是否放了 piem.py
    PIEM_AVAILABLE = False
    PIEM_CONFIG = {}

MAX_EPOCHS = 20
PATIENCE = 5

# 训练模式: 纯 MSE 的三个超参来源 + 两个 PIEM 变体
#   piem      : 物理约束 + 峰值感知 (对称误差口径)
#   piem_asym : 再叠加结算口径的非对称权重 (对光伏高估误差加权)
TRAIN_MODES = ["optuna", "afsa", "hybrid", "piem", "piem_asym"]
PARAMS_MODE = {"piem": "optuna", "piem_asym": "optuna"}
PIEM_MODES = {"piem", "piem_asym"}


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


def load_params_with_mode(horizon: int, mode: str, residual: bool = False) -> dict:
    """读取超参数: 优先用指定模式的搜索结果, 否则用 DEFAULT_PARAMS。

    PIEM 变体 (piem / piem_asym) 复用 optuna 的搜索结果, 只改损失函数。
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


def piem_envelope(horizon: int, meta: dict) -> dict:
    """构造各 split 的物理包络 P_cs (p.u.)。

    只用训练集拟合晴空辐照查表与温度气候态, 再按 p3 的切片规则对齐样本。
    """
    if not PIEM_AVAILABLE:
        raise RuntimeError("缺少 experiments/prediction/piem.py, 无法使用 PIEM 模式")
    df = pd.read_csv(CLEANED_CSV, parse_dates=["timestamp"])
    alt, _, _ = load_weather_solar_alt(RAW_WEATHER_CSV, df["timestamp"])
    out = prepare_pcs_samples(
        df, horizon=horizon, lookback=meta["lookback"],
        n_train=meta["n_train"], n_val=meta["n_val"], cfg=PIEM_CONFIG, solar_alt=alt,
    )
    cap = PIEM_CONFIG["CAPACITY_KW"]
    return {k: {"p_cs": v["p_cs"] / cap, "is_daytime": v["is_daytime"]} for k, v in out.items()}


def train(horizon: int, mode: str, seed: int, logger, residual: bool = False) -> dict:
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
        env = piem_envelope(horizon, meta)
        z_train, z_val = env["train"]["p_cs"], env["val"]["p_cs"]
        cfg = PIEM_CONFIG
        over_weight = cfg["ASYMMETRIC_OVER_WEIGHT"] if mode == "piem_asym" else None

        def loss_fn(y_pred, y_true, p_cs):
            loss, _ = piem_loss(y_true, y_pred, p_cs, cfg, over_weight=over_weight)
            return loss

        logger.info("PIEM 配置: LAMBDA_PHY=%.2f LAMBDA_PEAK=%.2f PEAK_THRESHOLD_RATIO=%.2f "
                    "PEAK_LAMBDA=%.2f ENVELOPE_SLACK=%.2f 非对称高估权重=%s",
                    cfg["LAMBDA_PHY"], cfg["LAMBDA_PEAK"], cfg["PEAK_THRESHOLD_RATIO"],
                    cfg["PEAK_LAMBDA"], cfg["ENVELOPE_SLACK"],
                    "对称" if over_weight is None else f"{over_weight:.2f}")
        model, history = train_with_early_stop(
            model,
            make_loader(X_train, y_train, bs, shuffle=True, z=z_train),
            make_loader(X_val, y_val, bs, shuffle=False, z=z_val),
            lr=float(params["lr"]), max_epochs=MAX_EPOCHS, patience=PATIENCE,
            device=get_device(), progress=True, loss_fn=loss_fn,
        )
    else:
        model, history = train_with_early_stop(
            model,
            make_loader(X_train, y_train, bs, shuffle=True),
            make_loader(X_val, y_val, bs, shuffle=False),
            lr=float(params["lr"]), max_epochs=MAX_EPOCHS, patience=PATIENCE,
            device=get_device(), progress=True,
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = model_path(horizon, out_mode, seed, residual=residual)
    torch.save(model.state_dict(), path)
    path.with_name(path.stem + "_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    best = min(h["val_loss"] for h in history)
    logger.info("H=%d mode=%s seed=%d residual=%s 完成: 最优 val_loss=%.6f, epochs=%d, 耗时 %.0fs -> %s",
                horizon, out_mode, seed, residual, best, len(history), time.time() - t0, path.name)
    return {"mode": out_mode, "seed": seed, "residual": residual, "best_val_loss": best}


def main():
    parser = argparse.ArgumentParser(description="训练 CNN-BiLSTM")
    parser.add_argument("--horizon", type=int, default=1, choices=[1, 4, 16])
    parser.add_argument("--mode", type=str, default="optuna", choices=TRAIN_MODES,
                        help="optuna/afsa/hybrid: 超参来源; piem: 物理+峰值; piem_asym: 再加非对称权重")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--residual", action="store_true",
                        help="显式残差预测: 输出 = 持续性基准 + 网络增量")
    args = parser.parse_args()
    # 直接预测沿用原来的文件名, 残差模式加 _res 后缀 (避免覆盖已有结果)
    tag = "_res" if args.residual else ""
    logger = setup_logger(f"p5_train_{args.mode}{tag}", f"p5_train_h{args.horizon}_{args.mode}{tag}.log")
    for seed in args.seeds:
        train(args.horizon, args.mode, seed, logger, residual=args.residual)


if __name__ == "__main__":
    main()
