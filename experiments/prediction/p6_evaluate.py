"""
预测 P6: 在验证集/测试集上预测, 计算指标, 画预测曲线

输入: result/prediction/samples/h{H}_lb{L}/, result/prediction/models/h{H}_{mode}_seed*.pt
输出: result/prediction/predictions/h{H}_{mode}_{val,test}.csv   列: timestamp(预测目标时刻), step, y_true, y_pred, y_persist
      result/prediction/predictions/h{H}_{mode}_metrics.json
      result/prediction/figures/h{H}_{mode}_test_curve.png        测试集全程 + 4 天放大

多个 seed 时取各模型预测的平均值 (集成)。指标单位为 power_pu (= kW / CAPACITY_KW)。
基准 "持续性预测" (y_persist): 直接把当前时刻功率当作未来的预测值。

python -m experiments.prediction.p6_evaluate                              # 默认 H=1, mode=optuna
python -m experiments.prediction.p6_evaluate --horizon 4 --mode optuna     # H=4, optuna 模式
python -m experiments.prediction.p6_evaluate --seeds 42 43 44
python -m experiments.prediction.p6_evaluate --mode piem --form residual   # 评估残差模型 (默认形态)
python -m experiments.prediction.p6_evaluate --mode piem --form direct     # 评估直接预测模型 (历史对照)
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import (MODELS_DIR, PRED_FIGURES_DIR, PREDICTIONS_DIR,
                                PIEM_DEFAULT_PEAK_THRESHOLD, compute_metrics,
                                sample_dir, setup_logger)
from experiments.prediction import piem
from experiments.prediction.models import build_model, load_base_stats
from experiments.prediction.p5_train import (load_params_with_mode, model_path,
                                            piem_config_path, resolve_form)
from experiments.prediction.torch_utils import get_device, predict

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

PEAK_THRESHOLD = PIEM_DEFAULT_PEAK_THRESHOLD


def load_piem_config(horizon: int, mode: str, seed: int, residual: bool = False) -> piem.PIEMConfig:
    """读取训练时保存的 PIEM 配置 (与模型同目录的 _piem.json), 保证评估与训练一致。"""
    path = piem_config_path(horizon, mode, seed, residual)
    if not path.exists():
        raise FileNotFoundError(f"缺少 PIEM 配置 {path}, 请先用 p5_train --mode {mode} 训练")
    return piem.PIEMConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def project_np(y: np.ndarray, p_cs: np.ndarray) -> np.ndarray:
    """把 numpy 预测投影到物理上界 (与训练时同一个 piem.project)。"""
    return piem.project(torch.as_tensor(y, dtype=torch.float32),
                        torch.as_tensor(p_cs, dtype=torch.float32)).numpy()


def predict_split(horizon: int, mode: str, seeds: list[int], split: str,
                  residual: bool = False):
    """在某个 split 上预测并返回 (长表, 每个 seed 的指标, 投影阶段, 峰值阈值)。

    PIEM 模式的处理:
      - 集成平均之后对 y_pred 做硬投影 (projection_stage = "after_ensemble");
      - 单模型指标也各自投影一次 (per_seed_projection = "per_seed"),
        这样 metrics.json 里出现的每一个预测值都是逐点可行的。
    """
    d = sample_dir(horizon)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    X, y = np.load(d / f"X_{split}.npy"), np.load(d / f"y_{split}.npy")
    params, device = load_params_with_mode(horizon, mode, residual=residual), get_device()
    base_stats = load_base_stats(d) if residual else None

    preds = []
    for seed in seeds:
        model = build_model(meta["n_features"], meta["lookback"], horizon, params,
                            residual=residual, base_stats=base_stats)
        model.load_state_dict(torch.load(model_path(horizon, mode, seed, residual),
                                         map_location=device, weights_only=True))
        preds.append(predict(model, X, device))
    y_pred_raw = np.mean(preds, axis=0)

    # 持续性基准: 输入窗口最后一步的 power_pu_lag_0 (特征 0), 先反标准化
    sp = json.loads((d / "scaler_params.json").read_text(encoding="utf-8"))
    last_power = X[:, -1, 0] * sp["x_std"][0] + sp["x_mean"][0]

    # 展开成长表: 每个样本的第 k 步, 目标时刻 = 第 1 个预测点 + (k-1)*15min
    first_ts = pd.to_datetime(pd.read_csv(d / f"{split}_timestamps.csv")["timestamp"]).to_numpy()
    steps = np.tile(np.arange(1, horizon + 1), len(first_ts))

    projection_stage, per_seed_projection = None, None
    peak_threshold = PEAK_THRESHOLD
    if "piem" in mode:
        cfg = load_piem_config(horizon, mode, seeds[0], residual=residual)
        # 峰值阈值与训练时保持一致 (从 *_piem.json 读回, 不用写死的默认值)
        peak_threshold = float(cfg.peak_threshold)
        builder = piem.PcsBuilder(cfg, sp["x_mean"], sp["x_std"], sp["feature_cols"])
        # 目标时刻矩阵 (n, H): 第 1 个预测点 + (k-1)*15min
        target_ts = first_ts[:, None] + np.arange(horizon) * np.timedelta64(15, "m")
        ta, ghi = builder.last_frame_weather(X)          # 只用输入窗口最后一帧 (严格因果)
        p_cs = builder.build(target_ts, ta, ghi)          # (n, H) 逐预测步展开
        if cfg.use_physical:
            # 完整物理一致性: 集成后投影 + 单模型各自投影
            y_pred = project_np(y_pred_raw, p_cs)              # 集成后投影
            preds = [project_np(p, p_cs) for p in preds]       # 单模型各自投影
            projection_stage, per_seed_projection = "after_ensemble", "per_seed"
        else:
            # 消融臂 (去物理一致性): 不做硬投影。P_cs 仍然算出来,
            # 供 p11_ablation_summary 统计"预测越界率"这一机制诊断指标。
            y_pred = y_pred_raw
            projection_stage, per_seed_projection = None, None
    else:
        y_pred = y_pred_raw

    per_seed = [{"seed": s, **compute_metrics(y, p, extra=True, p_threshold=peak_threshold)}
                for s, p in zip(seeds, preds)]
    df = pd.DataFrame({
        "timestamp": np.repeat(first_ts, horizon) + (steps - 1) * np.timedelta64(15, "m"),
        "step": steps,
        "y_true": y.ravel(),
        "y_pred": y_pred.ravel(),
        "y_persist": np.repeat(last_power, horizon),
    })
    return df, per_seed, projection_stage, per_seed_projection, peak_threshold


def plot_test(df: pd.DataFrame, horizon: int, mode: str, metrics: dict, out: Path) -> None:
    df = df[df["step"] == horizon]  # 每个目标时刻只画提前 H 步的那次预测
    fig, axes = plt.subplots(2, 1, figsize=(16, 8))
    zoom = df[df["timestamp"] < df["timestamp"].iloc[0] + pd.Timedelta(days=4)]
    for ax, part, title in ((axes[0], df, "测试集全程"), (axes[1], zoom, "前 4 天放大")):
        ax.plot(part["timestamp"], part["y_true"], color="black", lw=1.2, label="真实值")
        ax.plot(part["timestamp"], part["y_pred"], color="#2E86AB", lw=1.0, ls="--", label="CNN-BiLSTM 预测")
        ax.set_ylabel("功率 (p.u.)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
    m = metrics["model"]
    fig.suptitle(f"亳州光伏 H={horizon} (提前 {15 * horizon} 分钟) | RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  R²={m['R2']:.4f}")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="评估 CNN-BiLSTM")
    parser.add_argument("--horizon", type=int, default=1, choices=[1, 4, 16])
    parser.add_argument("--mode", type=str, default="optuna",
                        choices=["optuna", "afsa", "hybrid", "mse", "piem", "piem_asym",
                                 "piem_nophy", "piem_nopeak"],
                        help="超参数来源模式: optuna/afsa/hybrid/mse (损失都是 MSE); "
                             "piem/piem_asym: 评估时对预测做物理投影; "
                             "piem_nophy: 去物理一致性 (不投影, 但仍算 P_cs 做越界率诊断); "
                             "piem_nopeak: 去峰值感知 (投影照常)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--form", type=str, default=None, choices=["residual", "direct"],
                        help="预测形态: residual=残差预测 (持续性基准 + 网络增量); "
                             "direct=直接预测。不指定时按模式默认 "
                             "(mse/piem* -> residual, optuna/afsa/hybrid -> direct)")
    parser.add_argument("--residual", action="store_true",
                        help="[兼容] 等价于 --form residual (被 --form 覆盖)")
    args = parser.parse_args()
    h = args.horizon
    m = args.mode
    # 与 p5_train 同一套形态解析规则, 保证评估指向同一批模型
    res = resolve_form(m, args.form, args.residual)
    tag = "_res" if res else ""
    logger = setup_logger(f"p6_evaluate_{m}{tag}", f"p6_evaluate_h{h}_{m}{tag}.log")

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"horizon": h, "mode": m, "seeds": args.seeds, "residual": res,
              "projection_stage": None, "per_seed_projection": None,
              "night_mask": "solar_elevation<=0", "peak_threshold": PEAK_THRESHOLD,
              "use_physical": None, "use_peak_weight": None}
    if "piem" in m:
        # 消融开关从训练时落盘的配置里读回, 让 metrics.json 自描述该臂到底用了什么
        cfg_eval = load_piem_config(h, m, args.seeds[0], residual=res)
        result["use_physical"] = bool(cfg_eval.use_physical)
        result["use_peak_weight"] = bool(cfg_eval.use_peak_weight)
    for split in ("val", "test"):
        df, per_seed, proj_stage, per_seed_proj, peak_thr = predict_split(h, m, args.seeds, split,
                                                                         residual=res)
        df.to_csv(PREDICTIONS_DIR / f"h{h}_{m}{tag}_{split}.csv", index=False)
        result["projection_stage"] = proj_stage
        result["per_seed_projection"] = per_seed_proj
        result["peak_threshold"] = peak_thr

        # 夜间 (太阳高度角 <= 0) 的非零预测率: PIEM 硬投影后应为 0
        night = piem.solar_elevation(df["timestamp"].to_numpy()) <= 0
        night_rate = {}
        for name, col in (("model", "y_pred"), ("persistence", "y_persist")):
            night_rate[name] = float(np.mean(np.abs(df[col].to_numpy()[night]) > 1e-6)) if night.any() else float("nan")
        result[split] = {"model": compute_metrics(df["y_true"], df["y_pred"], extra=True,
                                                  p_threshold=peak_thr),
                         "persistence": compute_metrics(df["y_true"], df["y_persist"], extra=True,
                                                      p_threshold=peak_thr),
                         "night_mask": "solar_elevation<=0",
                         "night_rows": int(night.sum()),
                         "night_nonzero_rate": night_rate}
        if len(args.seeds) > 1:
            result[split]["per_seed"] = per_seed
            rmse = [r["RMSE"] for r in per_seed]
            for r in per_seed:
                logger.info("%-4s seed=%-5d   RMSE=%.4f MAE=%.4f R2=%.4f PeakMAE=%.4f",
                            split, r["seed"], r["RMSE"], r["MAE"], r["R2"], r["Peak_MAE"])
            logger.info("%-4s 单模型均值    RMSE=%.4f ± %.4f", split, np.mean(rmse), np.std(rmse))
        for name in ("model", "persistence"):
            met = result[split][name]
            label = f"集成({len(args.seeds)}个)" if name == "model" and len(args.seeds) > 1 else name
            logger.info("%-4s %-11s RMSE=%.4f MAE=%.4f R2=%.4f PeakMAE=%.4f 夜间非零率=%.2f%%",
                        split, label, met["RMSE"], met["MAE"], met["R2"], met["Peak_MAE"],
                        night_rate[name] * 100)
    test = result["test"]
    skill = 1 - test["model"]["RMSE"] / test["persistence"]["RMSE"]
    logger.info("测试集: 模型 RMSE 比持续性基准低 %.1f%%", skill * 100)

    metrics_file = PREDICTIONS_DIR / f"h{h}_{m}{tag}_metrics.json"
    fig_file = PRED_FIGURES_DIR / f"h{h}_{m}{tag}_test_curve.png"
    metrics_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_test(df, h, m, test, fig_file)
    logger.info("预测结果: %s | 图: %s", PREDICTIONS_DIR / f"h{h}_{m}{tag}_test.csv", fig_file)


if __name__ == "__main__":
    main()
