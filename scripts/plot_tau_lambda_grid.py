"""
为 τ×λ 网格实验画热力图 (test 集): 上排 RMSE, 下排峰值 MAE (统一按 y_true > 0.7 统计)。

用法:
    python scripts/plot_tau_lambda_grid.py --grid result/prediction/grid_tau_lambda_piem
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "SimHei", "Microsoft YaHe"]
plt.rcParams["axes.unicode_minus"] = False


def heatmap(ax, piv, title, fmt="{:.4f}", cmap="YlGnBu_r"):
    data = piv.to_numpy(dtype=float)
    im = ax.imshow(data, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(piv.columns)), [f"λ={c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [f"τ={i:g}" for i in piv.index])
    ax.set_title(title, fontsize=10)
    lo, hi = np.nanmin(data), np.nanmax(data)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if v > lo + 0.55 * (hi - lo) else "black")
    ax.figure.colorbar(im, ax=ax, fraction=0.046)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=str, required=True)
    args = ap.parse_args()
    grid = Path(args.grid)
    df = pd.read_csv(grid / "summary.csv")
    te = df[df["split"] == "test"]
    horizons = sorted(te["horizon"].unique())
    mode = te["mode"].iloc[0]

    fig, axes = plt.subplots(2, len(horizons), figsize=(4.2 * len(horizons), 7))
    axes = np.atleast_2d(axes)
    for k, h in enumerate(horizons):
        sub = te[te["horizon"] == h]
        heatmap(axes[0][k], sub.pivot(index="tau", columns="peak_lambda", values="RMSE"),
                f"H={h} test RMSE")
        heatmap(axes[1][k], sub.pivot(index="tau", columns="peak_lambda", values="Peak_MAE_ref"),
                f"H={h} test Peak MAE (y>0.7)")
    fig.suptitle(f"{mode}: τ (P_threshold) × λ (peak_lambda) 网格 —— test 集", fontsize=12)
    fig.tight_layout()
    out = grid / "grid_heatmaps.png"
    fig.savefig(out, dpi=150)
    print(f"图已写入 {out}")


if __name__ == "__main__":
    main()
