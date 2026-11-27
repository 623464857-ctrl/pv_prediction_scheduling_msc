"""
汇总 τ (P_threshold) × λ (peak_lambda) 网格实验结果, 并给出推荐参数。

输入:  P12 产出的 summary.csv (+ 各组合的 test 预测 CSV, 用于配对 bootstrap 显著性检验)

输出:  <grid_dir>/summary_report.md   完整表格 + 推荐结论
       <grid_dir>/bootstrap.csv       与基准组合 (tau0.70_lam1.50) 的配对 bootstrap 对比

用法:
    python scripts/summarize_tau_lambda.py --grid result/prediction/grid_tau_lambda_piem
    python scripts/summarize_tau_lambda.py --grid result/prediction/grid_tau_lambda_piem \
        --grid2 result/prediction/grid_tau_lambda_piem_asym
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_COMBO = "tau0.70_lam1.50"
N_BOOT = 2000


def md_table(df: pd.DataFrame, floatfmt: str = "%.4f") -> str:
    """把 DataFrame 转成 markdown 表格 (不依赖 tabulate)。"""
    if df.empty:
        return "(空)"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt % v)
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pivot(df: pd.DataFrame, metric: str, split: str, horizons: list[int]) -> str:
    """把 metric 透视成 (行=τ, 列=λ) 的 markdown 表, 每个 horizon 一段。"""
    out = []
    for h in horizons:
        sub = df[(df["split"] == split) & (df["horizon"] == h)]
        if sub.empty:
            continue
        piv = sub.pivot(index="tau", columns="peak_lambda", values=metric)
        out.append(f"**H = {h} ({split})**\n")
        out.append(md_table(piv.reset_index()))
        out.append("")
    return "\n".join(out)


def paired_bootstrap(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray,
                     group_ids: np.ndarray, mask: np.ndarray | None = None,
                     n_boot: int = N_BOOT, seed: int = 0):
    """配对 bootstrap: 返回 (指标差, 95% CI 下界, 95% CI 上界)。

    - 重采样单元是**样本** (group_ids 相同的多行属于同一个输入窗口),
      避免把同一时刻的多步预测当成独立样本而低估方差。
    - 指标差 = 该组合 − 基准组合; mask 给定时只在 mask 内统计 (用于峰值子集)。
    - 指标用 MAE (与 report 里的 Peak_MAE 同口径)。
    """
    rng = np.random.default_rng(seed)
    groups = np.unique(group_ids)
    rows_of_group = {g: np.flatnonzero(group_ids == g) for g in groups}

    def stat(pred, sel):
        return float(np.mean(np.abs(pred[sel] - y_true[sel])))

    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([rows_of_group[g] for g in pick])
        if mask is not None:
            idx = idx[mask[idx]]
            if idx.size == 0:
                continue
        diffs.append(stat(p_a, idx) - stat(p_b, idx))
    diffs = np.array(diffs)
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def rmse_diff(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> float:
    """MSE 差 (不 bootstrap, 仅给出点估计)。"""
    return float(np.mean((p_a - y_true) ** 2) - np.mean((p_b - y_true) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=str, required=True, help="网格结果目录 (含 summary.csv)")
    ap.add_argument("--grid2", type=str, default=None, help="第二个网格目录 (例如 piem_asym)")
    ap.add_argument("--baseline", type=str, default=BASE_COMBO, help="基准组合目录名")
    args = ap.parse_args()

    grids = [Path(args.grid)]
    if args.grid2:
        grids.append(Path(args.grid2))
    dfs = []
    for g in grids:
        df = pd.read_csv(g / "summary.csv")
        df["grid"] = g.name
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    horizons = sorted(df["horizon"].unique())

    lines = ["# τ (P_threshold) × λ (peak_lambda) 网格实验结果", ""]
    lines.append(f"网格目录: {', '.join(str(g) for g in grids)}")
    lines.append(f"组合数: {df['combo'].nunique()} | 步长: {horizons} | "
                 f"seed 数: {df['seeds'].iloc[0] if 'seeds' in df else '-'}")
    lines.append("")

    for grid_name, gdf in df.groupby("grid"):
        mode = gdf["mode"].iloc[0]
        lines.append(f"## 一、{grid_name} (mode={mode}, 形态=残差)")
        lines.append("")
        lines.append("### 1.1 test 集 RMSE (越低越好)")
        lines.append(pivot(gdf, "RMSE", "test", horizons))
        lines.append("### 1.2 test 集 MAE")
        lines.append(pivot(gdf, "MAE", "test", horizons))
        lines.append("### 1.3 test 集 R²")
        lines.append(pivot(gdf, "R2", "test", horizons))
        lines.append("### 1.4 test 集 峰值 MAE (统一按 y_true > 0.7 统计, 越低越好)")
        lines.append(pivot(gdf, "Peak_MAE_ref", "test", horizons))
        lines.append("### 1.5 val 集 RMSE (用于确认 test 排名不是偶然)")
        lines.append(pivot(gdf, "RMSE", "val", horizons))
        lines.append("### 1.6 test 集相对持续性基准的技巧评分")
        lines.append(pivot(gdf, "skill_vs_persistence", "test", horizons))
        lines.append("")

    # ---- 排名: 各 horizon 内按 test RMSE 排名, 再按 horizon 平均 ----
    lines.append("## 二、组合排名 (test RMSE, 每个 horizon 内排名后取平均)")
    lines.append("")
    rank_rows = []
    for grid_name, gdf in df.groupby("grid"):
        te = gdf[gdf["split"] == "test"]
        for h in horizons:
            sub = te[te["horizon"] == h].copy()
            sub["rank"] = sub["RMSE"].rank()
            for _, r in sub.iterrows():
                rank_rows.append({"grid": grid_name, "combo": r["combo"], "horizon": h,
                                  "RMSE": r["RMSE"], "rank": int(r["rank"]),
                                  "Peak_MAE_ref": r["Peak_MAE_ref"]})
    rdf = pd.DataFrame(rank_rows)
    agg = (rdf.groupby(["grid", "combo"])
           .agg(mean_rank=("rank", "mean"), worst_rank=("rank", "max"),
                mean_RMSE=("RMSE", "mean"), mean_Peak_MAE=("Peak_MAE_ref", "mean"))
           .reset_index().sort_values(["grid", "mean_rank"]))
    lines.append(md_table(agg.round(4)))
    lines.append("")

    # ---- bootstrap: 与基准组合对比 ----
    boot_rows = []
    for grid_name, grid_path in zip(df["grid"].unique(), grids):
        base_csv = grid_path / "predictions" / args.baseline
        if not base_csv.exists():
            continue
        combos = sorted(p.name for p in (grid_path / "predictions").iterdir() if p.is_dir())
        for combo in combos:
            if combo == args.baseline:
                continue
            for h in horizons:
                b_test = base_csv / f"h{h}" / "test.csv"
                c_test = grid_path / "predictions" / combo / f"h{h}" / "test.csv"
                if not b_test.exists() or not c_test.exists():
                    continue
                b = pd.read_csv(b_test)
                c = pd.read_csv(c_test)
                if not np.allclose(b["y_true"].to_numpy(), c["y_true"].to_numpy()):
                    continue
                y = b["y_true"].to_numpy()
                pb = b["y_pred"].to_numpy()
                pc = c["y_pred"].to_numpy()
                peak_mask = y > 0.7
                # 样本分组: CSV 是长表 (每个输入窗口 H 行), 按行号 // H 还原样本 id
                group_ids = np.arange(len(y)) // h
                d_mae = paired_bootstrap(y, pc, pb, group_ids, None)
                d_peak = paired_bootstrap(y, pc, pb, group_ids, peak_mask)
                boot_rows.append({
                    "grid": grid_name, "combo": combo, "baseline": args.baseline,
                    "horizon": h,
                    "d_MSE_mean": rmse_diff(y, pc, pb),
                    "d_MAE_mean": d_mae[0], "d_MAE_ci_lo": d_mae[1], "d_MAE_ci_hi": d_mae[2],
                    "d_Peak_MAE_mean": d_peak[0], "d_Peak_MAE_ci_lo": d_peak[1],
                    "d_Peak_MAE_ci_hi": d_peak[2],
                })
    if boot_rows:
        bdf = pd.DataFrame(boot_rows)
        bdf.to_csv(grids[0] / "bootstrap.csv", index=False, encoding="utf-8-sig")
        lines.append("## 三、与基准组合的配对 bootstrap (2000 次, 以样本行为重采样单元)")
        lines.append("")
        lines.append("`d_MAE_mean` = 该组合 − 基准组合的 MAE 差, 负值表示更好; "
                     "CI 不含 0 表示差异在 95% 水平上显著。")
        lines.append("")
        lines.append(md_table(bdf.round(4)))
        lines.append("")

    out = grids[0] / "summary_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告已写入 {out}")
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
