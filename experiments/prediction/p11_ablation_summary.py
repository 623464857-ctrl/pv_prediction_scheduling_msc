"""
PIEM 消融实验汇总脚本 (2026-11)。

把四个臂 (mse / piem / piem_nophy / piem_nopeak) 在实验单元
(H=1/4/16 × 直接预测/残差预测) 上的测试集结果汇总成:

    1. 主表          : RMSE / MAE / MAPE / R² / Peak_MAE / 夜间非零率
    2. 机制诊断表    : 白天预测越界率 / 触顶率 / 白天归零率 / 负值率 / 实测超包络率
    3. 损失分项占比  : λ_phy·L_phy 占总损失的比例 (来自 *_history.json)
    4. 显著性检验    : 按天分块的配对 bootstrap (自然日为块, 5000 次重采样, 95% CI)

口径说明:
    - 四个臂的 P_cs 完全相同 (都是 ghi_cs 口径), 因此 P_cs 只算一次, 供所有臂的诊断使用;
      P_cs 必须由 piem.build_p_cs 复算, 不在这里另写一份几何/温度/逆变器实现。
    - 残差形态与直接形态共用同一份 X_test.npy 与 test_timestamps.csv, 所以 P_cs 一致。
    - 消融臂 piem_nophy 在评估时不做硬投影, 因此它的 y_pred 可能超过 P_cs ——
      这正是要量化的机制诊断结果。

形态过滤 (--forms):
    residual (默认) : 只汇总残差预测的 3 个单元 (H=1/4/16), 即本项目生产模型的口径。
    direct           : 只汇总直接预测的 3 个单元 (历史对照口径)。
    both             : 汇总全部 6 个单元 (完整析因设计)。
    产物文件名按形态加后缀: forms=both 写 ablation_summary.md / ablation_metrics.csv /
    ablation_bootstrap.csv / ablation_summary.json; forms=residual 写 *_residual.*,
    forms=direct 写 *_direct.* —— 不同口径互不覆盖。

用法:
    python -m experiments.prediction.p11_ablation_summary                # 残差形态 (默认)
    python -m experiments.prediction.p11_ablation_summary --forms both    # 完整 6 单元
    python -m experiments.prediction.p11_ablation_summary --forms direct  # 仅直接形态

产物:
    result/prediction/ablation/ablation_summary.md          (--forms both)
    result/prediction/ablation/ablation_metrics.csv
    result/prediction/ablation/ablation_bootstrap.csv
    result/prediction/ablation/ablation_summary.json
    result/prediction/ablation/ablation_summary_residual.md  (--forms residual, 默认)
    result/prediction/ablation/ablation_metrics_residual.csv
    result/prediction/ablation/ablation_bootstrap_residual.csv
    result/prediction/ablation/ablation_summary_residual.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.common import MODELS_DIR, PREDICTIONS_DIR, PRED_RESULT_DIR, sample_dir
from experiments.prediction import piem

# ---------------------------------------------------------------------------
# 臂定义: (模式名, 展示名, use_physical, use_peak_weight)
# ---------------------------------------------------------------------------
ARMS = [
    ("piem",        "A 完整模型",        True,  True),
    ("piem_nophy",  "B 去物理一致性",     False, True),
    ("piem_nopeak", "C 去峰值感知",       True,  False),
    ("mse",         "D 两者皆去(对照)",   False, False),
]
ARM_BY_MODE = {m: (label, up, upk) for m, label, up, upk in ARMS}

UNITS = [(h, res) for h in (1, 4, 16) for res in (False, True)]
METRICS = ("RMSE", "MAE", "Peak_MAE")

# 形态: False = 直接预测, True = 残差预测
FORM_LABEL = {False: "直接", True: "残差"}
FORM_KEY = {False: "direct", True: "residual"}
FORM_CHOICES = ("residual", "direct", "both")

N_BOOT = 5000
BOOT_SEED = 20261121
OUT_DIR = PRED_RESULT_DIR / "ablation"

TOL = 1e-6          # 判定"贴住包络 / 等于 0"的容差


def build_units(forms: str) -> list[tuple[int, bool]]:
    """按形态选择实验单元。

    forms = "residual" -> 3 个残差单元 (本项目生产模型口径, 默认)
    forms = "direct"   -> 3 个直接单元 (历史对照口径)
    forms = "both"     -> 全部 6 个单元 (完整析因设计)
    """
    if forms == "both":
        return list(UNITS)
    res = forms == "residual"
    return [(h, res) for h in (1, 4, 16)]


def out_paths(forms: str) -> dict:
    """不同形态口径写不同文件名, 互不覆盖。"""
    suffix = "" if forms == "both" else f"_{forms}"
    return {
        "md": OUT_DIR / f"ablation_summary{suffix}.md",
        "metrics_csv": OUT_DIR / f"ablation_metrics{suffix}.csv",
        "boot_csv": OUT_DIR / f"ablation_bootstrap{suffix}.csv",
        "json": OUT_DIR / f"ablation_summary{suffix}.json",
    }


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------
def arm_tag(residual: bool) -> str:
    return "_res" if residual else ""


def metrics_path(mode: str, h: int, residual: bool) -> Path:
    return PREDICTIONS_DIR / f"h{h}_{mode}{arm_tag(residual)}_metrics.json"


def csv_path(mode: str, h: int, residual: bool) -> Path:
    return PREDICTIONS_DIR / f"h{h}_{mode}{arm_tag(residual)}_test.csv"


def load_test_df(mode: str, h: int, residual: bool) -> pd.DataFrame | None:
    path = csv_path(mode, h, residual)
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def build_p_cs_test(h: int) -> tuple:
    """复算测试集的 P_cs (n, H), 与 p6_evaluate / 训练时同一份实现。

    返回 (p_cs, target_ts): target_ts 用于校验各臂预测 CSV 的时间轴与 P_cs 对齐。
    """
    d = sample_dir(h)
    X = np.load(d / "X_test.npy")
    sp = json.loads((d / "scaler_params.json").read_text(encoding="utf-8"))
    first_ts = pd.to_datetime(pd.read_csv(d / "test_timestamps.csv")["timestamp"]).to_numpy()
    target_ts = first_ts[:, None] + np.arange(h) * np.timedelta64(15, "m")
    cfg = piem.PIEMConfig()          # 默认即 ghi_cs 口径, 与训练时一致
    builder = piem.PcsBuilder(cfg, sp["x_mean"], sp["x_std"], sp["feature_cols"])
    ta, ghi = builder.last_frame_weather(X)
    return builder.build(target_ts, ta, ghi), target_ts


# ---------------------------------------------------------------------------
# 诊断指标
# ---------------------------------------------------------------------------
def feasibility_diagnostics(df: pd.DataFrame, p_cs_flat: np.ndarray) -> dict:
    y_true = df["y_true"].to_numpy()
    y_pred = df["y_pred"].to_numpy()
    night = piem.solar_elevation(df["timestamp"].to_numpy()) <= 0
    day = ~night
    excess = np.maximum(0.0, y_pred - p_cs_flat)
    out = {
        "day_samples": int(day.sum()),
        "night_samples": int(night.sum()),
        "violation_rate_day": float(np.mean(excess[day] > TOL)) if day.any() else float("nan"),
        "mean_excess_day": float(np.mean(excess[day])) if day.any() else float("nan"),
        "max_excess_day": float(np.max(excess[day])) if day.any() else float("nan"),
        "clip_rate_day": float(np.mean(np.abs(y_pred[day] - p_cs_flat[day]) < TOL)) if day.any() else float("nan"),
        "day_zero_rate": float(np.mean(np.abs(y_pred[day]) < TOL)) if day.any() else float("nan"),
        "negative_rate": float(np.mean(y_pred < -TOL)),
        "night_nonzero_rate": float(np.mean(np.abs(y_pred[night]) > TOL)) if night.any() else float("nan"),
        "true_exceed_rate_day": float(np.mean(y_true[day] > p_cs_flat[day] + TOL)) if day.any() else float("nan"),
    }
    return out


def peak_bias_stats(df: pd.DataFrame, p_threshold: float) -> dict:
    """峰值点 (y_true >= P_threshold) 上的偏差方向统计。"""
    y_true = df["y_true"].to_numpy()
    y_pred = df["y_pred"].to_numpy()
    pk = y_true > p_threshold
    if not pk.any():
        return {"peak_bias": float("nan"), "peak_over_ratio": float("nan"),
                "peak_under_ratio": float("nan")}
    e = y_pred[pk] - y_true[pk]
    return {
        "peak_bias": float(np.mean(e)),
        "peak_over_ratio": float(np.mean(e > TOL)),
        "peak_under_ratio": float(np.mean(e < -TOL)),
    }


def per_day_metrics(df: pd.DataFrame, p_threshold: float) -> dict:
    """逐自然日算 RMSE / MAE / Peak_MAE (bootstrap 的重采样单元)。"""
    df = df.copy()
    df["day"] = df["timestamp"].dt.date
    res = {m: {} for m in METRICS}
    for day, sub in df.groupby("day", sort=True):
        yt = sub["y_true"].to_numpy()
        e = sub["y_pred"].to_numpy() - yt
        res["RMSE"][day] = float(np.sqrt(np.mean(e ** 2)))
        res["MAE"][day] = float(np.mean(np.abs(e)))
        pk = yt > p_threshold
        res["Peak_MAE"][day] = float(np.mean(np.abs(e[pk]))) if pk.any() else float("nan")
    return res


def paired_bootstrap(d1: dict, d2: dict, n_boot: int = N_BOOT,
                     seed: int = BOOT_SEED) -> tuple:
    """按天分块的配对 bootstrap: 返回 (点估计, CI 下界, CI 上界, 天数)。"""
    days = sorted(set(d1) & set(d2))
    a = np.array([d1[x] for x in days], dtype=float)
    b = np.array([d2[x] for x in days], dtype=float)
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


def bootstrap_interaction(m1: dict, m2: dict, m3: dict, m4: dict,
                           n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple:
    """交互项 (A−C) − (B−D) 的按天配对 bootstrap。"""
    days = sorted(set(m1) & set(m2) & set(m3) & set(m4))
    a = np.array([m1[x] for x in days], dtype=float)
    c = np.array([m2[x] for x in days], dtype=float)
    b = np.array([m3[x] for x in days], dtype=float)
    d = np.array([m4[x] for x in days], dtype=float)
    ok = np.isfinite(a) & np.isfinite(c) & np.isfinite(b) & np.isfinite(d)
    a, c, b, d = a[ok], c[ok], b[ok], d[ok]
    if a.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    dd = (a - c) - (b - d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, dd.size, size=(n_boot, dd.size))
    means = dd[idx].mean(axis=1)
    return (float(dd.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)), int(dd.size))


# ---------------------------------------------------------------------------
# 损失分项占比 (来自训练历史)
# ---------------------------------------------------------------------------
def loss_parts(h: int, mode: str, residual: bool, seed: int = 42) -> dict:
    stem = f"h{h}_{mode}_seed{seed}" + ("_res" if residual else "")
    hist_path = MODELS_DIR / f"{stem}_history.json"
    cfg_path = MODELS_DIR / f"{stem}_piem.json"
    if not hist_path.exists():
        return {}
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    if not hist:
        return {}
    last = hist[-1]
    parts = last.get("train_parts") or {}
    if not parts:
        return {"val_loss": last.get("val_loss")}
    lam = 0.1
    if cfg_path.exists():
        lam = float(json.loads(cfg_path.read_text(encoding="utf-8")).get("lambda_phy", 0.1))
    total = float(parts.get("total", 0.0))
    phy = float(parts.get("phy", 0.0))
    peak = float(parts.get("peak", 0.0))
    return {
        "train_total": total,
        "train_peak": peak,
        "train_phy": phy,
        "phy_share_pct": (lam * phy / total * 100.0) if total > 0 else float("nan"),
        "val_loss": last.get("val_loss"),
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="PIEM 消融实验汇总",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forms", type=str, default="residual", choices=FORM_CHOICES,
                        help="汇总哪些形态: residual=只汇总残差预测 (默认, 生产模型口径); "
                             "direct=只汇总直接预测 (历史对照); both=全部 6 个单元")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    units = build_units(args.forms)
    paths = out_paths(args.forms)

    rows: list[dict] = []
    boot_rows: list[dict] = []
    p_cs_cache: dict = {}
    per_day_cache: dict = {}

    for h, res in units:
        p_cs = p_cs_cache.get((h, res))
        if p_cs is None:
            p_cs, target_ts = build_p_cs_test(h)
            p_cs_cache[(h, res)] = (p_cs, target_ts)
        p_cs, target_ts = p_cs_cache[(h, res)]
        p_cs_flat = p_cs.ravel()

        for mode, label, up, upk in ARMS:
            df = load_test_df(mode, h, res)
            mfile = metrics_path(mode, h, res)
            if df is None or not mfile.exists():
                print(f"[跳过] 缺产物: {mode} H={h} residual={res}")
                continue
            mj = json.loads(mfile.read_text(encoding="utf-8"))
            met = mj["test"]["model"]
            p_thr = float(mj.get("peak_threshold", 0.7))

            # 校验时间轴与 P_cs 对齐 (样本主序 x 预测步): CSV 的行序必须是
            # "样本 i 的第 1..H 步" 这样连续展开, 否则 P_cs.ravel() 会与 y_pred 错位
            csv_ts = pd.to_datetime(df["timestamp"]).to_numpy()
            expected_ts = target_ts.ravel()
            if not np.array_equal(csv_ts, expected_ts):
                raise RuntimeError(
                    f"{mode} H={h} residual={res}: 预测 CSV 的时间轴与 P_cs 不对齐, "
                    f"无法安全地做逐点物理可行性诊断")

            diag = feasibility_diagnostics(df, p_cs_flat)
            diag.update(peak_bias_stats(df, p_thr))
            rmse_seeds = [r["RMSE"] for r in mj["test"].get("per_seed", [])]
            diag["rmse_seed_std"] = float(np.std(rmse_seeds)) if rmse_seeds else float("nan")
            row = {
                "horizon": h, "residual": res, "mode": mode, "arm": label,
                "use_physical": up, "use_peak_weight": upk,
                "projection_stage": mj.get("projection_stage"),
                "RMSE": met["RMSE"], "MAE": met["MAE"], "MAPE": met["MAPE"],
                "R2": met["R2"], "Peak_MAE": met.get("Peak_MAE"),
                "Peak_N": met.get("Peak_N"),
                "night_nonzero_rate": mj["test"].get("night_nonzero_rate", {}).get("model"),
            }
            row.update(diag)
            row.update(loss_parts(h, mode, res))
            rows.append(row)

            per_day_cache[(h, res, mode)] = per_day_metrics(df, p_thr)

    # ---- 显著性: 按天分块的配对 bootstrap ----
    comparisons = [
        ("piem", "piem_nophy", "物理一致性净效应(有峰值感知): A−B"),
        ("piem", "piem_nopeak", "峰值感知净效应(有物理一致性): A−C"),
        ("piem_nophy", "mse", "峰值感知净效应(无物理一致性): B−D"),
        ("piem_nopeak", "mse", "物理一致性净效应(无峰值感知): C−D"),
        ("piem", "mse", "总体效应: A−D"),
        ("piem_nophy", "piem_nopeak", "交互项参考: B−C"),
    ]
    for h, res in units:
        for m1, m2, name in comparisons:
            k1, k2 = (h, res, m1), (h, res, m2)
            if k1 not in per_day_cache or k2 not in per_day_cache:
                continue
            for metric in METRICS:
                est, lo, hi, ndays = paired_bootstrap(
                    per_day_cache[k1][metric], per_day_cache[k2][metric])
                boot_rows.append({
                    "horizon": h, "residual": res, "comparison": name,
                    "arm_a": m1, "arm_b": m2, "metric": metric,
                    "delta": est, "ci_low": lo, "ci_high": hi, "days": ndays,
                    "significant": bool(np.isfinite(lo) and np.isfinite(hi)
                                        and (lo > 0 or hi < 0)),
                })
        # 交互项 (A−C) − (B−D)
        ka, kc, kb, kd = ((h, res, m) for m in ("piem", "piem_nopeak", "piem_nophy", "mse"))
        if all(k in per_day_cache for k in (ka, kc, kb, kd)):
            for metric in METRICS:
                est, lo, hi, ndays = bootstrap_interaction(
                    per_day_cache[ka][metric], per_day_cache[kc][metric],
                    per_day_cache[kb][metric], per_day_cache[kd][metric])
                boot_rows.append({
                    "horizon": h, "residual": res,
                    "comparison": "交互项: (A−C)−(B−D)",
                    "arm_a": "piem", "arm_b": "piem_nophy", "metric": metric,
                    "delta": est, "ci_low": lo, "ci_high": hi, "days": ndays,
                    "significant": bool(np.isfinite(lo) and np.isfinite(hi)
                                        and (lo > 0 or hi < 0)),
                })

    df_rows = pd.DataFrame(rows)
    df_boot = pd.DataFrame(boot_rows)
    df_rows.to_csv(paths["metrics_csv"], index=False, encoding="utf-8-sig")
    df_boot.to_csv(paths["boot_csv"], index=False, encoding="utf-8-sig")
    paths["json"].write_text(
        json.dumps({"forms": args.forms, "metrics": rows, "bootstrap": boot_rows},
                   indent=2, ensure_ascii=False),
        encoding="utf-8")

    # ---- markdown 报告 ----
    md: list[str] = []
    md.append("# PIEM 消融实验汇总\n")
    md.append(f"臂: " + " | ".join(f"{m} ({l})" for m, l, _, _ in ARMS) + "\n")
    forms_desc = ("H=1/4/16 × 直接/残差" if args.forms == "both"
                  else f"H=1/4/16 × {FORM_LABEL[units[0][1]]}")
    md.append(f"形态口径: {args.forms} | 实验单元: {len(units)} ({forms_desc}), "
              f"种子 42/43/44 集成, bootstrap 重采样 {N_BOOT} 次\n")

    md.append("\n## 1. 主表 (测试集, 3 种子集成, p.u.)\n")
    header = "| H | 形态 | 臂 | RMSE | MAE | MAPE(%) | R² | Peak_MAE | 夜间非零率 |"
    md.append(header + "\n|---|---|---|---|---|---|---|---|---|")
    for h, res in units:
        for mode, label, _, _ in ARMS:
            sub = df_rows[(df_rows.horizon == h) & (df_rows.residual == res) &
                          (df_rows["mode"] == mode)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            form = "残差" if res else "直接"
            md.append(f"| {h} | {form} | {label} | {r['RMSE']:.5f} | {r['MAE']:.5f} | "
                      f"{r['MAPE']:.2f} | {r['R2']:.4f} | {r['Peak_MAE']:.5f} | "
                      f"{r['night_nonzero_rate'] * 100:.2f}% |")

    md.append("\n## 2. 机制诊断 (物理可行性)\n")
    md.append("| H | 形态 | 臂 | 白天越界率 | 白天触顶率 | 白天归零率 | 负值率 | 实测超包络率 | λ_phy 占比 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for h, res in units:
        for mode, label, _, _ in ARMS:
            sub = df_rows[(df_rows.horizon == h) & (df_rows.residual == res) &
                          (df_rows["mode"] == mode)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            form = "残差" if res else "直接"
            share = r.get("phy_share_pct")
            share_s = f"{share:.2f}%" if share is not None and np.isfinite(share) else "—"
            md.append(f"| {h} | {form} | {label} | {r['violation_rate_day'] * 100:.2f}% | "
                      f"{r['clip_rate_day'] * 100:.2f}% | {r['day_zero_rate'] * 100:.2f}% | "
                      f"{r['negative_rate'] * 100:.2f}% | {r['true_exceed_rate_day'] * 100:.2f}% | {share_s} |")

    md.append("\n## 3. 峰值偏差方向 (y_true >= P_threshold 的样本)\n")
    md.append("| H | 形态 | 臂 | 峰值偏差 | 高估占比 | 低估占比 | 单种子 RMSE 标准差 |")
    md.append("|---|---|---|---|---|---|---|")
    for h, res in units:
        for mode, label, _, _ in ARMS:
            sub = df_rows[(df_rows.horizon == h) & (df_rows.residual == res) &
                          (df_rows["mode"] == mode)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            form = "残差" if res else "直接"
            md.append(f"| {h} | {form} | {label} | {r['peak_bias']:+.5f} | "
                      f"{r['peak_over_ratio'] * 100:.1f}% | {r['peak_under_ratio'] * 100:.1f}% | "
                      f"{r['rmse_seed_std']:.5f} |")

    md.append("\n## 4. 显著性 (按天分块配对 bootstrap, 95% CI)\n")
    md.append("| H | 形态 | 比较 | 指标 | Δ | 95% CI | 显著 |")
    md.append("|---|---|---|---|---|---|---|")
    for _, b in df_boot.iterrows():
        form = "残差" if b["residual"] else "直接"
        sig = "**是**" if b["significant"] else "否"
        md.append(f"| {b['horizon']} | {form} | {b['comparison']} | {b['metric']} | "
                  f"{b['delta']:+.5f} | [{b['ci_low']:+.5f}, {b['ci_high']:+.5f}] | {sig} |")

    paths["md"].write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"汇总完成 (forms={args.forms}) -> {paths['md']}")
    print(df_rows[["horizon", "residual", "mode", "RMSE", "MAE", "Peak_MAE",
                   "violation_rate_day", "night_nonzero_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
