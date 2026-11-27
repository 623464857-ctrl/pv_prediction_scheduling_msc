"""
预测 P12: PIEM 峰值阈值 τ (P_threshold) × 峰值权重系数 λ (peak_lambda) 网格实验。

背景:
    L_peak = mean( W(y) · (y - ŷ)² ),  W(y) = 1 + λ · clip((y - τ)/(P_rated - τ), 0, 1)
    τ = peak_threshold (p.u., 默认 0.7), λ = peak_lambda (默认 1.5)。
    τ 决定"哪些样本算峰值", λ 决定"峰值样本被加权多少"。

流程 (每个 (τ, λ) 组合独立跑一遍):
    1. 训练: 复用 optuna 搜索出来的超参, 只换 PIEM 损失里的 (τ, λ), 形态与生产一致 (残差)。
    2. 评估: val / test 上做集成预测 + 物理投影, 算 RMSE/MAE/R2/MAPE + 峰值指标。
    3. 峰值指标同时算两份: 组合自身的 τ, 以及所有组合统一的参考阈值 (默认 0.7),
       否则不同 τ 下的 Peak_MAE 统计子集不同, 无法横向比较。

产物 (全部按组合分目录, 不覆盖既有的 h{H}_{mode}_seed{S}.pt):
    result/prediction/grid_tau_lambda/models/{combo}/h{H}/...
    result/prediction/grid_tau_lambda/predictions/{combo}/h{H}/{val,test}.csv
    result/prediction/grid_tau_lambda/predictions/{combo}/h{H}/metrics.json
    result/prediction/grid_tau_lambda/summary.csv          (逐组合指标汇总)
    result/prediction/grid_tau_lambda/summary.json

用法:
    python -m experiments.prediction.p12_tau_lambda_grid
    python -m experiments.prediction.p12_tau_lambda_grid --mode piem_asym
    python -m experiments.prediction.p12_tau_lambda_grid --taus 0.7 --lambdas 1.5 --horizons 1
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import (PRED_RESULT_DIR, compute_metrics, setup_logger)
from experiments.prediction import p5_train, p6_evaluate
from experiments.prediction import piem  # noqa: F401  (确保 piem 可用)

GRID_DIR = PRED_RESULT_DIR / "grid_tau_lambda"


def combo_name(tau: float, lam: float) -> str:
    """组合目录名: tau0.60_lam1.00"""
    return f"tau{tau:.2f}_lam{lam:.2f}"


def patch_paths(models_dir: Path):
    """把 p5_train / p6_evaluate 的模型路径重定向到本组合的目录。

    p5_train.train / p6_evaluate.predict_split 都按 (horizon, mode, seed, residual)
    解析模型文件, 这里替换成固定目录, 从而让每个 (τ, λ) 组合各存一套模型。
    """
    def model_path(horizon, mode, seed, residual=False, **kw):
        tag = "_res" if residual else ""
        return models_dir / f"h{horizon}_{mode}_seed{seed}{tag}.pt"

    def cfg_path(horizon, mode, seed, residual=False, **kw):
        tag = "_res" if residual else ""
        return models_dir / f"h{horizon}_{mode}_seed{seed}{tag}_piem.json"

    p5_train.model_path = model_path
    p5_train.piem_config_path = cfg_path
    p6_evaluate.model_path = model_path
    p6_evaluate.piem_config_path = cfg_path
    return model_path, cfg_path


def eval_combo(horizon: int, mode: str, seeds: list[int], residual: bool,
               tau: float, lam: float, ref_threshold: float,
               out_pred_dir: Path, logger) -> dict:
    """在 val/test 上评估一个组合, 返回该组合的指标字典。"""
    out_pred_dir.mkdir(parents=True, exist_ok=True)
    result = {"horizon": horizon, "mode": mode, "seeds": seeds, "residual": residual,
              "tau": tau, "peak_lambda": lam, "ref_threshold": ref_threshold,
              "splits": {}}
    for split in ("val", "test"):
        df, per_seed, proj_stage, per_seed_proj, thr = p6_evaluate.predict_split(
            horizon, mode, seeds, split, residual=residual)
        df.to_csv(out_pred_dir / f"{split}.csv", index=False)
        y_true = df["y_true"].to_numpy()
        y_pred = df["y_pred"].to_numpy()
        y_pers = df["y_persist"].to_numpy()

        met_ref = compute_metrics(y_true, y_pred, extra=True, p_threshold=ref_threshold)
        met_tau = compute_metrics(y_true, y_pred, extra=True, p_threshold=tau)
        met_pers = compute_metrics(y_true, y_pers, extra=True, p_threshold=ref_threshold)

        night = piem.solar_elevation(df["timestamp"].to_numpy()) <= 0
        night_rate = float(np.mean(np.abs(y_pred[night]) > 1e-6)) if night.any() else float("nan")

        seed_rmse = [r["RMSE"] for r in per_seed]
        result["splits"][split] = {
            "ensemble": {"ref": met_ref, "own_tau": met_tau},
            "persistence": met_pers,
            "per_seed": per_seed,
            "per_seed_RMSE_mean": float(np.mean(seed_rmse)),
            "per_seed_RMSE_std": float(np.std(seed_rmse)),
            "projection_stage": proj_stage,
            "per_seed_projection": per_seed_proj,
            "night_nonzero_rate": night_rate,
            "night_rows": int(night.sum()),
            "peak_threshold": thr,
        }
        logger.info("  H=%d %s tau=%.2f lam=%.2f | %s RMSE=%.4f MAE=%.4f R2=%.4f "
                    "PeakMAE@0.7=%.4f PeakMAE@τ=%.4f",
                    horizon, mode, tau, lam, split, met_ref["RMSE"], met_ref["MAE"],
                    met_ref["R2"], met_ref["Peak_MAE"], met_tau["Peak_MAE"])
    (out_pred_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description="τ (P_threshold) × λ (peak_lambda) 网格实验")
    parser.add_argument("--taus", type=float, nargs="+", default=[0.6, 0.7, 0.8],
                        help="峰值阈值 τ (p.u.)")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[1.0, 1.5, 2.0],
                        help="峰值权重系数 λ (满发处权重 = 1 + λ)")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 4, 16],
                        choices=[1, 4, 16])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--mode", type=str, default="piem",
                        choices=["piem", "piem_asym"],
                        help="被网格的损失模式 (τ/λ 只对峰值感知分支生效)")
    parser.add_argument("--form", type=str, default="residual", choices=["residual", "direct"])
    parser.add_argument("--ref-threshold", type=float, default=0.7,
                        help="所有组合统一的参考峰值阈值 (用于横向比较 Peak_MAE)")
    parser.add_argument("--lambda-phy", type=float, default=0.1)
    parser.add_argument("--irradiance", type=str, default="ghi_cs")
    parser.add_argument("--out", type=str, default=str(GRID_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("p12_grid", "p12_tau_lambda_grid.log")
    residual = args.form == "residual"

    logger.info("=== grid start: tau=%s lam=%s H=%s seeds=%s mode=%s form=%s ===",
                args.taus, args.lambdas, args.horizons, args.seeds, args.mode, args.form)

    all_results = []
    for tau in args.taus:
        for lam in args.lambdas:
            cname = combo_name(tau, lam)
            t0 = time.time()
            for horizon in args.horizons:
                models_dir = out_dir / "models" / cname / f"h{horizon}"
                models_dir.mkdir(parents=True, exist_ok=True)
                patch_paths(models_dir)
                piem_kwargs = {"peak_threshold": tau, "peak_lambda": lam,
                               "lambda_phy": args.lambda_phy,
                               "irradiance": args.irradiance}
                for seed in args.seeds:
                    p5_train.train(horizon, args.mode, seed, logger,
                                   residual=residual, piem_kwargs=piem_kwargs)
                res = eval_combo(horizon, args.mode, args.seeds, residual, tau, lam,
                                 args.ref_threshold,
                                 out_dir / "predictions" / cname / f"h{horizon}", logger)
                res["combo"] = cname
                all_results.append(res)
            logger.info(">>> 组合 %s 完成, 耗时 %.0fs", cname, time.time() - t0)

    # ---- 汇总 ----
    rows = []
    for res in all_results:
        for split, sp in res["splits"].items():
            ref, own = sp["ensemble"]["ref"], sp["ensemble"]["own_tau"]
            pers = sp["persistence"]
            rows.append({
                "combo": res["combo"], "tau": res["tau"], "peak_lambda": res["peak_lambda"],
                "mode": res["mode"], "horizon": res["horizon"],
                "form": "residual" if res["residual"] else "direct",
                "split": split,
                "RMSE": ref["RMSE"], "MAE": ref["MAE"], "MAPE": ref["MAPE"], "R2": ref["R2"],
                "Peak_MAE_ref": ref["Peak_MAE"], "Peak_N_ref": ref["Peak_N"],
                "Peak_MAE_own_tau": own["Peak_MAE"], "Peak_N_own_tau": own["Peak_N"],
                "per_seed_RMSE_mean": sp["per_seed_RMSE_mean"],
                "per_seed_RMSE_std": sp["per_seed_RMSE_std"],
                "persistence_RMSE": pers["RMSE"],
                "skill_vs_persistence": 1 - ref["RMSE"] / pers["RMSE"],
                "night_nonzero_rate": sp["night_nonzero_rate"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "summary.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("汇总已写入 %s", out_dir / "summary.csv")


if __name__ == "__main__":
    main()
