"""
损失函数实验综合分析 (2026-11-23)

统一口径重算三组实验的指标 (MAE / MASE / RMSE / Peak RMSE / R2), 并输出对比表:
    A. 消融实验     : mse / piem / piem_asym / piem_nophy / piem_nopeak  (v3 权重, 残差 + 直接形态)
    B. 修改前后     : v1 指数权重 (archive/expweight_v1) vs v3 分段线性权重 (阈值以下=1, 满发=1+λ)
    C. τ×λ 网格     : τ∈{0.6,0.7,0.8} × λ∈{1.0,1.5,2.0}, 两种损失模式各一套

指标定义
    MAE / RMSE / R2   : 与 experiments.common.compute_metrics 同口径 (3 种子集成)
    Peak RMSE          : 仅在峰值样本 (y_true > 0.7) 上算 RMSE
    MASE               : MAE / MAE_naive, 分母 = 训练段"一步朴素预测"(ŷ_t = y_{t-1}) 的 MAE,
                         与 H 无关的固定基准取自各步长自己的训练段 (见 naive_mae_by_horizon)
    MAPE / Peak MAE    : 附带给出, 便于与既有报告交叉核对

产物:
    result/prediction/analysis_loss/metrics_all.csv     全部指标 (长表)
    result/prediction/analysis_loss/tables.md            全部对比表 (markdown)
    result/prediction/analysis_loss/naive_baseline.json  MASE 分母

用法:
    python scripts/analysis_loss_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import CLEANED_CSV, CAPACITY_KW, LOOKBACK  # noqa: E402

PRED = ROOT / "result" / "prediction"
NEW_DIR = PRED / "predictions" / "two_stage_sigma3"
OLD_DIR = PRED / "archive" / "expweight_v1" / "predictions"
GRID_DIRS = {"piem": PRED / "grid_tau_lambda_piem",
              "piem_asym": PRED / "grid_tau_lambda_piem_asym"}
OUT_DIR = PRED / "analysis_loss"

MODES = ["mse", "piem", "piem_asym", "piem_nophy", "piem_nopeak"]
HORIZONS = [1, 4, 16]
FORMS = [("", "direct"), ("_res", "residual")]
PEAK_THRESHOLD = 0.7
TAUS = [0.6, 0.7, 0.8]
LAMBDAS = [1.0, 1.5, 2.0]


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def compute_all(y_true: np.ndarray, y_pred: np.ndarray,
                naive_mae: float) -> dict:
    """一次算齐 MAE / MASE / RMSE / Peak RMSE / R2 (+ MAPE / Peak MAE)。"""
    y_true = np.ravel(y_true)
    y_pred = np.ravel(y_pred)
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    mask = np.abs(y_true) > 0.01
    peak = y_true > PEAK_THRESHOLD
    out = {
        "MAE": mae,
        "MASE": mae / naive_mae if naive_mae > 0 else float("nan"),
        "RMSE": float(np.sqrt(mse)),
        "Peak_RMSE": float(np.sqrt(np.mean(err[peak] ** 2))) if peak.any() else float("nan"),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
        "MAPE": float(np.mean(np.abs(err[mask] / y_true[mask])) * 100) if mask.any() else float("nan"),
        "Peak_MAE": float(np.mean(np.abs(err[peak]))) if peak.any() else float("nan"),
        "Peak_N": int(peak.sum()),
        "N": int(y_true.size),
    }
    return out


def naive_mae_by_horizon() -> dict[int, float]:
    """MASE 分母: 训练段上"一步朴素预测"(ŷ_t = y_{t-1}) 的 MAE。

    训练段 = 该步长的训练样本所覆盖的目标时刻区间 (与 p3 的切分一致):
        行区间 [lookback, lookback + n_train + H - 1)
    """
    df = pd.read_csv(CLEANED_CSV, parse_dates=["timestamp"])
    p = (df["power_kw"] / CAPACITY_KW).to_numpy(dtype=float)
    out = {}
    for h in HORIZONS:
        meta = json.loads((PRED / "samples" / "two_stage_sigma3" /
                           f"h{h}_lb{LOOKBACK[h]}" / "meta.json").read_text(encoding="utf-8"))
        lb, n_train = meta["lookback"], meta["n_train"]
        seg = p[lb: lb + n_train + h - 1]
        out[h] = float(np.mean(np.abs(np.diff(seg))))
    return out


def load_series(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    return df


# ---------------------------------------------------------------------------
# 采集
# ---------------------------------------------------------------------------
def collect() -> pd.DataFrame:
    naive = naive_mae_by_horizon()
    rows = []

    # ---- A / B: 消融与修改前后 (v1 vs v3) ----
    for version, base in (("v1_exp", OLD_DIR), ("v3_piecewise", NEW_DIR)):
        for mode in MODES:
            for h in HORIZONS:
                for tag, form in FORMS:
                    csv = base / f"h{h}_{mode}{tag}_test.csv"
                    if not csv.exists():
                        continue
                    df = load_series(csv)
                    m = compute_all(df["y_true"].to_numpy(), df["y_pred"].to_numpy(), naive[h])
                    rows.append({"set": "ablation+weight", "version": version, "mode": mode,
                                 "form": form, "horizon": h, "tau": np.nan, "peak_lambda": np.nan,
                                 "src": str(csv.relative_to(ROOT)), **m})

    # ---- C: τ×λ 网格 ----
    for mode, gdir in GRID_DIRS.items():
        if not gdir.exists():
            continue
        for tau in TAUS:
            for lam in LAMBDAS:
                combo = f"tau{tau:.2f}_lam{lam:.2f}"
                for h in HORIZONS:
                    csv = gdir / "predictions" / combo / f"h{h}" / "test.csv"
                    if not csv.exists():
                        continue
                    df = load_series(csv)
                    m = compute_all(df["y_true"].to_numpy(), df["y_pred"].to_numpy(), naive[h])
                    rows.append({"set": "grid", "version": f"grid_{mode}", "mode": mode,
                                 "form": "residual", "horizon": h, "tau": tau, "peak_lambda": lam,
                                 "src": str(csv.relative_to(ROOT)), **m})
    return pd.DataFrame(rows), naive


# ---------------------------------------------------------------------------
# 表格
# ---------------------------------------------------------------------------
def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    if df.empty:
        return "(空)"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("—" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


METRIC_ORDER = ["MAE", "MASE", "RMSE", "Peak_RMSE", "R2"]


def metric_table(df: pd.DataFrame, row_keys: list[str], horizon: int,
                 subset: pd.DataFrame) -> str:
    sub = subset[subset["horizon"] == horizon]
    if sub.empty:
        return "(空)"
    piv = sub.pivot_table(index=row_keys, values=METRIC_ORDER, aggfunc="first")
    piv = piv.reindex(columns=METRIC_ORDER)
    piv = piv.reset_index()
    return md_table(piv)


def delta_table(sub: pd.DataFrame, keys: list[str], base_keys: dict) -> str:
    """相对基准行的对比表: 每个指标给出 基准值 / 本值 / 相对变化%。

    base_keys: 需要比较的列名到基准取值的映射, 例如 {"tau":0.7,"peak_lambda":1.5}。
    """
    rows = []
    for _, r in sub.iterrows():
        base = sub
        for k, v in base_keys.items():
            base = base[base[k] == v]
        if base.empty:
            continue
        b = base.iloc[0]
        row = {k: r[k] for k in keys}
        for m in METRIC_ORDER:
            row[f"{m}_base"] = b[m]
            row[f"{m}"] = r[m]
            row[f"{m}_rel%"] = (r[m] - b[m]) / abs(b[m]) * 100 if b[m] else float("nan")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def build_tables(df: pd.DataFrame) -> str:
    out = []
    ab = df[df["set"] == "ablation+weight"]
    res = ab[(ab["version"] == "v3_piecewise") & (ab["form"] == "residual")]

    out.append("## 表 1 消融实验 (v3 分段线性权重, 残差形态 = 生产形态)\n")
    for h in HORIZONS:
        out.append(f"### H = {h}\n")
        out.append(metric_table(df, ["mode"], h, res))
        out.append("")

    out.append("## 表 2 消融实验 (v3, 直接预测形态, 历史对照)\n")
    for h in HORIZONS:
        out.append(f"### H = {h}\n")
        out.append(metric_table(df, ["mode"], h, ab[(ab["version"] == "v3_piecewise") &
                                                    (ab["form"] == "direct")]))
        out.append("")

    # ---- 表 3: v1 指数权重 vs v3 分段线性权重 (长表, 每行一个 mode×H×形态) ----
    out.append("## 表 3 损失函数修改前后 (指数权重 v1 → 分段线性权重 v3)\n")
    for form in ("residual", "direct"):
        rows = []
        sub = ab[ab["form"] == form]
        for mode in MODES:
            for h in HORIZONS:
                v1 = sub[(sub["version"] == "v1_exp") & (sub["mode"] == mode) &
                         (sub["horizon"] == h)]
                v3 = sub[(sub["version"] == "v3_piecewise") & (sub["mode"] == mode) &
                         (sub["horizon"] == h)]
                if v1.empty or v3.empty:
                    continue
                a, b = v1.iloc[0], v3.iloc[0]
                row = {"mode": mode, "H": h}
                for m in METRIC_ORDER:
                    row[f"{m}_v1"] = a[m]
                    row[f"{m}_v3"] = b[m]
                    row[f"d{m}"] = b[m] - a[m]
                    row[f"d{m}_pct"] = (b[m] - a[m]) / abs(a[m]) * 100 if a[m] else float("nan")
                rows.append(row)
        out.append(f"### 形态 = {form}\n")
        out.append(md_table(pd.DataFrame(rows)))
        out.append("")

    # ---- 表 4: τ×λ 网格 ----
    out.append("## 表 4 τ×λ 网格 (残差形态)\n")
    for mode in GRID_DIRS:
        g = df[df["version"] == f"grid_{mode}"]
        if g.empty:
            continue
        out.append(f"### {mode}\n")
        for h in HORIZONS:
            sub = g[g["horizon"] == h]
            piv = sub.pivot_table(index=["tau", "peak_lambda"], values=METRIC_ORDER,
                                  aggfunc="first").reset_index()
            out.append(f"#### H = {h}\n")
            out.append(md_table(piv))
            out.append("")

    out.append("## 表 5 τ×λ 网格相对基准 (τ=0.7, λ=1.5) 的相对变化 % (负值 = 更好)\n")
    for mode in GRID_DIRS:
        g = df[df["version"] == f"grid_{mode}"]
        if g.empty:
            continue
        out.append(f"### {mode}\n")
        for h in HORIZONS:
            sub = g[g["horizon"] == h]
            out.append(f"#### H = {h}\n")
            out.append(delta_table(sub, ["tau", "peak_lambda"], {"tau": 0.7, "peak_lambda": 1.5}))
            out.append("")
    return "\n".join(out)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, naive = collect()
    df.to_csv(OUT_DIR / "metrics_all.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "naive_baseline.json").write_text(
        json.dumps({str(k): v for k, v in naive.items()}, indent=2), encoding="utf-8")
    tables = build_tables(df)
    (OUT_DIR / "tables.md").write_text(tables, encoding="utf-8")
    print("MASE 分母 (训练段一步朴素 MAE):", {k: round(v, 6) for k, v in naive.items()})
    print(f"指标行数: {len(df)} -> {OUT_DIR / 'metrics_all.csv'}")
    print(f"表格 -> {OUT_DIR / 'tables.md'}")


if __name__ == "__main__":
    main()
