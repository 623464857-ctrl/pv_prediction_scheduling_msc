"""
权重改版前/后 结果对比脚本 (2026-11)

对比两套产物:
    旧版 (基线): result/prediction/archive/expweight_v1/predictions/
    新版 (本轮): result/prediction/predictions/two_stage_sigma3/

对每个实验单元 (H ∈ {1,4,16} × 形态 ∈ {direct, residual} × 模式 ∈ 5 个)
输出:
    1. 指标总表: RMSE / MAE / MAPE / R² / Peak_MAE 的旧值、新值、绝对差、相对变化
    2. 按天分块的配对 bootstrap: ΔRMSE / ΔMAE / ΔPeak_MAE 的点估计与 95% CI
       (重采样单元 = 自然日, 因为同一测试集在两版之间逐点配对)
    3. 机制诊断对比 (仅新版的物理可行性诊断见 ablation 汇总, 这里给出
       夜间非零率 / 峰值偏差方向 / 白天负值率等改版前后对照)

产物:
    result/prediction/comparison/weight_v1_vs_v3_metrics.csv
    result/prediction/comparison/weight_v1_vs_v3_bootstrap.csv
    result/prediction/comparison/weight_v1_vs_v3.md

用法:
    python -m scripts.compare_weight_versions
    python -m scripts.compare_weight_versions --old result/prediction/archive/expweight_v1/predictions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_RESULT_DIR = ROOT / "result" / "prediction"
OLD_DIR_DEFAULT = PRED_RESULT_DIR / "archive" / "expweight_v1" / "predictions"
NEW_DIR_DEFAULT = PRED_RESULT_DIR / "predictions" / "two_stage_sigma3"
OUT_DIR = PRED_RESULT_DIR / "comparison"

MODES = ["mse", "piem", "piem_asym", "piem_nophy", "piem_nopeak"]
HORIZONS = [1, 4, 16]
FORMS = [("", "direct"), ("_res", "residual")]
METRICS = ["MSE", "MAE", "RMSE", "MAPE", "R2", "Peak_MAE"]

N_BOOT = 5000
BOOT_SEED = 20261121
TOL = 1e-6


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def metrics_path(base: Path, h: int, mode: str, tag: str) -> Path:
    return base / f"h{h}_{mode}{tag}_metrics.json"


def csv_path(base: Path, h: int, mode: str, tag: str) -> Path:
    return base / f"h{h}_{mode}{tag}_test.csv"


def load_metrics(base: Path, h: int, mode: str, tag: str) -> dict | None:
    p = metrics_path(base, h, mode, tag)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def per_day_metrics(df: pd.DataFrame, p_threshold: float) -> dict:
    """逐自然日算 RMSE / MAE / Peak_MAE (bootstrap 的重采样单元)。"""
    d = df.copy()
    d["day"] = d["timestamp"].dt.date
    res: dict = {"RMSE": {}, "MAE": {}, "Peak_MAE": {}}
    for day, sub in d.groupby("day", sort=True):
        yt = sub["y_true"].to_numpy()
        e = sub["y_pred"].to_numpy() - yt
        res["RMSE"][day] = float(np.sqrt(np.mean(e ** 2)))
        res["MAE"][day] = float(np.mean(np.abs(e)))
        pk = yt > p_threshold
        res["Peak_MAE"][day] = float(np.mean(np.abs(e[pk]))) if pk.any() else float("nan")
    return res


def paired_bootstrap(d_new: dict, d_old: dict, n_boot: int = N_BOOT,
                     seed: int = BOOT_SEED) -> tuple:
    """按天分块的配对 bootstrap, 返回 (Δ=新-旧, CI 下界, CI 上界, 天数)。"""
    days = sorted(set(d_new) & set(d_old))
    if not days:
        return float("nan"), float("nan"), float("nan"), 0
    a = np.array([d_new[x] for x in days], dtype=float)
    b = np.array([d_old[x] for x in days], dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return (float(d.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)), int(d.size))


def night_stats(df: pd.DataFrame) -> dict:
    """夜间(太阳高度角<=0)非零率与白天负值率 (需要 piem.solar_elevation)。"""
    from experiments.prediction import piem
    ts = df["timestamp"].to_numpy()
    night = piem.solar_elevation(ts) <= 0
    y_pred = df["y_pred"].to_numpy()
    out = {
        "night_nonzero_rate": float(np.mean(np.abs(y_pred[night]) > TOL)) if night.any() else float("nan"),
        "negative_rate": float(np.mean(y_pred < -TOL)),
        "night_rows": int(night.sum()),
    }
    return out


def peak_bias(df: pd.DataFrame, p_threshold: float) -> dict:
    yt = df["y_true"].to_numpy()
    yp = df["y_pred"].to_numpy()
    pk = yt > p_threshold
    if not pk.any():
        return {"peak_bias": float("nan"), "peak_over_ratio": float("nan"),
                "peak_under_ratio": float("nan")}
    e = yp[pk] - yt[pk]
    return {"peak_bias": float(np.mean(e)),
            "peak_over_ratio": float(np.mean(e > TOL)),
            "peak_under_ratio": float(np.mean(e < -TOL))}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="权重改版前/后结果对比")
    ap.add_argument("--old", type=str, default=str(OLD_DIR_DEFAULT), help="旧版(基线)预测目录")
    ap.add_argument("--new", type=str, default=str(NEW_DIR_DEFAULT), help="新版(本轮)预测目录")
    ap.add_argument("--out", type=str, default=str(OUT_DIR), help="输出目录")
    args = ap.parse_args()

    old_dir, new_dir, out_dir = Path(args.old), Path(args.new), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict] = []
    boot_rows: list[dict] = []
    skip: list[str] = []

    for h in HORIZONS:
        for mode in MODES:
            for tag, form in FORMS:
                unit = f"h{h}_{mode}{tag}"
                mo = load_metrics(old_dir, h, mode, tag)
                mn = load_metrics(new_dir, h, mode, tag)
                if mo is None or mn is None:
                    skip.append(f"{unit} (缺旧版或新版 metrics)")
                    continue

                p_thr = float(mn.get("peak_threshold", 0.7))
                row = {"unit": unit, "horizon": h, "mode": mode, "form": form,
                       "peak_threshold": p_thr,
                       "old_seeds": mo.get("seeds"), "new_seeds": mn.get("seeds")}

                for split in ("val", "test"):
                    om = mo.get(split, {}).get("model", {})
                    nm = mn.get(split, {}).get("model", {})
                    for k in METRICS:
                        ov, nv = om.get(k), nm.get(k)
                        row[f"old_{split}_{k}"] = ov
                        row[f"new_{split}_{k}"] = nv
                        row[f"delta_{split}_{k}"] = (nv - ov) if (ov is not None and nv is not None) else None
                        if split == "test" and ov not in (None, 0) and nv is not None:
                            row[f"rel_{split}_{k}"] = (nv - ov) / abs(ov) * 100.0

                # 持久性基准 (同一测试集, 两版应一致, 用于校验测试集对齐)
                op = mo.get("test", {}).get("persistence", {})
                np_ = mn.get("test", {}).get("persistence", {})
                row["old_test_persistence_RMSE"] = op.get("RMSE")
                row["new_test_persistence_RMSE"] = np_.get("RMSE")
                metric_rows.append(row)

                # ---- 逐点配对 bootstrap ----
                co = csv_path(old_dir, h, mode, tag)
                cn = csv_path(new_dir, h, mode, tag)
                if not (co.exists() and cn.exists()):
                    skip.append(f"{unit} (缺旧版或新版 test.csv)")
                    continue
                do = pd.read_csv(co, parse_dates=["timestamp"])
                dn = pd.read_csv(cn, parse_dates=["timestamp"])
                if len(do) != len(dn):
                    skip.append(f"{unit} (两版 test.csv 行数不同: {len(do)} vs {len(dn)})")
                    continue
                if not np.allclose(do["y_true"].to_numpy(), dn["y_true"].to_numpy()):
                    skip.append(f"{unit} (两版 y_true 不一致, 疑似测试集不同)")
                    continue
                if not np.array_equal(do["timestamp"].to_numpy(), dn["timestamp"].to_numpy()):
                    skip.append(f"{unit} (两版时间轴不一致)")
                    continue

                pd_old = per_day_metrics(do, p_thr)
                pd_new = per_day_metrics(dn, p_thr)
                for k in ("RMSE", "MAE", "Peak_MAE"):
                    d, lo, hi, nday = paired_bootstrap(pd_new[k], pd_old[k])
                    boot_rows.append({
                        "unit": unit, "horizon": h, "mode": mode, "form": form,
                        "metric": k, "delta_new_minus_old": d,
                        "ci95_lo": lo, "ci95_hi": hi, "n_days": nday,
                        "significant": bool(np.isfinite(lo) and (lo > 0 or hi < 0)),
                    })

                # 机制诊断对照
                for label, df in (("old", do), ("new", dn)):
                    ns = night_stats(df)
                    pb = peak_bias(df, p_thr)
                    for k, v in {**ns, **pb}.items():
                        metric_rows[-1][f"{label}_{k}"] = v

    mdf = pd.DataFrame(metric_rows)
    bdf = pd.DataFrame(boot_rows)
    mdf.to_csv(out_dir / "weight_v1_vs_v3_metrics.csv", index=False, encoding="utf-8-sig")
    if len(bdf):
        bdf.to_csv(out_dir / "weight_v1_vs_v3_bootstrap.csv", index=False, encoding="utf-8-sig")

    # ---- Markdown ----
    lines: list[str] = []
    lines.append("# 权重改版前 vs 改版后: 结果对比\n")
    lines.append(f"- 旧版(基线)目录: `{old_dir}`")
    lines.append(f"- 新版(本轮)目录: `{new_dir}`")
    lines.append(f"- 测试集指标: test 集; 显著性: 按自然日分块的配对 bootstrap "
                 f"({N_BOOT} 次重采样, 95% CI)\n")

    lines.append("## 1. 测试集主指标对比 (Δ = 新 - 旧, 负值表示改版后更优)\n")
    lines.append("| 单元 | 形态 | RMSE 旧 | RMSE 新 | ΔRMSE | Δ% | MAE 旧 | MAE 新 | ΔMAE | "
                 "Peak_MAE 旧 | Peak_MAE 新 | ΔPeak_MAE |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in mdf.iterrows():
        def g(k, fmt="{:.5f}"):
            v = r.get(k)
            return fmt.format(v) if v is not None and np.isfinite(v) else "-"
        lines.append(
            f"| {r['unit']} | {r['form']} | {g('old_test_RMSE')} | {g('new_test_RMSE')} | "
            f"{g('delta_test_RMSE')} | {g('rel_test_RMSE', '{:+.2f}%')} | "
            f"{g('old_test_MAE')} | {g('new_test_MAE')} | {g('delta_test_MAE')} | "
            f"{g('old_test_Peak_MAE')} | {g('new_test_Peak_MAE')} | {g('delta_test_Peak_MAE')} |")

    if len(bdf):
        lines.append("\n## 2. 配对 bootstrap 显著性 (Δ = 新 - 旧; CI 不跨 0 即显著)\n")
        lines.append("| 单元 | 形态 | 指标 | Δ | CI95 下界 | CI95 上界 | 天数 | 显著 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for _, r in bdf.iterrows():
            sig = "是" if r["significant"] else "否"
            lines.append(
                f"| {r['unit']} | {r['form']} | {r['metric']} | {r['delta_new_minus_old']:+.5f} | "
                f"{r['ci95_lo']:+.5f} | {r['ci95_hi']:+.5f} | {int(r['n_days'])} | {sig} |")

    lines.append("\n## 3. 机制诊断对照\n")
    cols = ["unit", "form", "old_night_nonzero_rate", "new_night_nonzero_rate",
            "old_negative_rate", "new_negative_rate",
            "old_peak_bias", "new_peak_bias",
            "old_peak_over_ratio", "new_peak_over_ratio"]
    have = [c for c in cols if c in mdf.columns]
    lines.append("| " + " | ".join(have) + " |")
    lines.append("|" + "---|" * len(have))
    for _, r in mdf.iterrows():
        vals = []
        for c in have:
            v = r.get(c)
            if c in ("unit", "form"):
                vals.append(str(v))
            elif v is None or not np.isfinite(v):
                vals.append("-")
            else:
                vals.append(f"{v:.5f}")
        lines.append("| " + " | ".join(vals) + " |")

    if skip:
        lines.append("\n## 4. 跳过 / 数据缺失的单元\n")
        for s in skip:
            lines.append(f"- {s}")

    (out_dir / "weight_v1_vs_v3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"对比完成: {out_dir/'weight_v1_vs_v3.md'}")
    if skip:
        print(f"跳过 {len(skip)} 个单元:")
        for s in skip:
            print("  -", s)


if __name__ == "__main__":
    main()
