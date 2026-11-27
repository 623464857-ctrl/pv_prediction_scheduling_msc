"""
消融实验的旧版 vs 新版对比 (2026-11)

对比两份 p11 汇总:
    旧版(基线): result/prediction/archive/expweight_v1/ablation/ablation_summary_{forms}.json
    新版(本轮): result/prediction/ablation/ablation_summary_{forms}.json

对每个实验单元 (H × 形态 × 消融臂) 输出主指标与机制诊断的旧值/新值/差值,
并保留 p11 已经算好的按天配对 bootstrap (新版侧)。

产物:
    result/prediction/comparison/ablation_v1_vs_v3_{forms}.csv
    result/prediction/comparison/ablation_v1_vs_v3_{forms}.md

用法:
    python -m scripts.compare_ablation_versions --forms both
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_RESULT_DIR = ROOT / "result" / "prediction"
OLD_DIR = PRED_RESULT_DIR / "archive" / "expweight_v1" / "ablation"
NEW_DIR = PRED_RESULT_DIR / "ablation"
OUT_DIR = PRED_RESULT_DIR / "comparison"

ARM_ORDER = ["piem", "piem_nophy", "piem_nopeak", "mse"]
ARM_LABEL = {"piem": "A 完整模型", "piem_nophy": "B 去物理一致性",
             "piem_nopeak": "C 去峰值感知", "mse": "D 两者皆去(对照)"}
MAIN_METRICS = ["RMSE", "MAE", "MAPE", "R2", "Peak_MAE"]
DIAG_METRICS = ["violation_rate_day", "clip_rate_day", "day_zero_rate", "negative_rate",
                "night_nonzero_rate", "true_exceed_rate_day",
                "peak_bias", "peak_over_ratio", "peak_under_ratio",
                "phy_share_pct", "rmse_seed_std"]


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    j = json.loads(path.read_text(encoding="utf-8"))
    return j.get("metrics", [])


def key_of(r: dict) -> tuple:
    return (int(r["horizon"]), bool(r["residual"]), r["mode"])


def main() -> None:
    ap = argparse.ArgumentParser(description="消融实验旧新对比")
    ap.add_argument("--forms", type=str, default="both", choices=("residual", "direct", "both"))
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    suffix = "" if args.forms == "both" else f"_{args.forms}"
    old_rows = load(OLD_DIR / f"ablation_summary{suffix}.json")
    new_rows = load(NEW_DIR / f"ablation_summary{suffix}.json")
    if not old_rows or not new_rows:
        raise SystemExit(f"缺少汇总文件: old={len(old_rows)} new={len(new_rows)}")

    old_map = {key_of(r): r for r in old_rows}
    new_map = {key_of(r): r for r in new_rows}
    keys = sorted(set(old_map) & set(new_map), key=lambda k: (k[0], not k[1], ARM_ORDER.index(k[2])))

    rows: list[dict] = []
    for k in keys:
        o, n = old_map[k], new_map[k]
        row = {"horizon": k[0], "form": "residual" if k[1] else "direct",
               "mode": k[2], "arm": ARM_LABEL.get(k[2], o.get("arm", ""))}
        for m in MAIN_METRICS + DIAG_METRICS:
            ov, nv = o.get(m), n.get(m)
            row[f"old_{m}"] = ov
            row[f"new_{m}"] = nv
            row[f"delta_{m}"] = (nv - ov) if (ov is not None and nv is not None) else None
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / f"ablation_v1_vs_v3{suffix}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    lines: list[str] = []
    lines.append(f"# 消融实验: 改版前 vs 改版后 (forms={args.forms})\n")
    lines.append(f"- 旧版(基线): `{OLD_DIR / ('ablation_summary' + suffix + '.json')}`")
    lines.append(f"- 新版(本轮): `{NEW_DIR / ('ablation_summary' + suffix + '.json')}`")
    lines.append("- Δ = 新 - 旧; 负的 RMSE/MAE/Peak_MAE 表示改版后更优\n")

    lines.append("## 1. 主指标\n")
    lines.append("| H | 形态 | 消融臂 | RMSE 旧 | RMSE 新 | ΔRMSE | Δ% | MAE 旧 | MAE 新 | ΔMAE | "
                 "Peak_MAE 旧 | Peak_MAE 新 | ΔPeak_MAE | R² 旧 | R² 新 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        def g(c, f="{:.5f}"):
            v = r.get(c)
            return f.format(v) if v is not None and np.isfinite(v) else "-"
        rel = r.get("delta_RMSE")
        ov = r.get("old_RMSE")
        reltxt = f"{rel / abs(ov) * 100:+.2f}%" if (rel is not None and ov) else "-"
        lines.append(
            f"| {r['horizon']} | {r['form']} | {r['arm']} | {g('old_RMSE')} | {g('new_RMSE')} | "
            f"{g('delta_RMSE')} | {reltxt} | {g('old_MAE')} | {g('new_MAE')} | {g('delta_MAE')} | "
            f"{g('old_Peak_MAE')} | {g('new_Peak_MAE')} | {g('delta_Peak_MAE')} | "
            f"{g('old_R2')} | {g('new_R2')} |")

    lines.append("\n## 2. 机制诊断\n")
    lines.append("| H | 形态 | 消融臂 | 越界率 旧 | 越界率 新 | 触顶率 旧 | 触顶率 新 | "
                 "夜间非零率 旧 | 夜间非零率 新 | 峰值偏差 旧 | 峰值偏差 新 | λ_phy 占比 旧 | λ_phy 占比 新 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        def g(c, f="{:.5f}"):
            v = r.get(c)
            return f.format(v) if v is not None and np.isfinite(v) else "-"
        lines.append(
            f"| {r['horizon']} | {r['form']} | {r['arm']} | {g('old_violation_rate_day')} | "
            f"{g('new_violation_rate_day')} | {g('old_clip_rate_day')} | {g('new_clip_rate_day')} | "
            f"{g('old_night_nonzero_rate')} | {g('new_night_nonzero_rate')} | "
            f"{g('old_peak_bias')} | {g('new_peak_bias')} | {g('old_phy_share_pct', '{:.3f}')} | "
            f"{g('new_phy_share_pct', '{:.3f}')} |")

    md_path = OUT_DIR / f"ablation_v1_vs_v3{suffix}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"消融对比完成 -> {md_path} / {csv_path} ({len(df)} 个单元)")


if __name__ == "__main__":
    main()
