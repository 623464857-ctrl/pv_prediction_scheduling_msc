"""
汇总各步长的最终指标 (MSE / MAPE / RMSE / R2)

读取 result/prediction/predictions/<配置后缀>/h{H}_optuna{,_res}_metrics.json,
把"直接预测"和"残差预测"两组、验证集和测试集的结果打成一张表。

python -m experiments.prediction.p8_summary_metrics
python -m experiments.prediction.p8_summary_metrics --config two_stage_sigma3
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import PREDICTIONS_DIR

HORIZONS = (1, 4, 16)
MODES = [("直接预测", ""), ("残差预测", "_res")]
METRICS = ["MSE", "MAPE", "RMSE", "R2"]


def collect(config: str) -> list[dict]:
    base = PREDICTIONS_DIR if not config else PREDICTIONS_DIR.parent / config
    rows = []
    for h in HORIZONS:
        for label, suffix in MODES:
            f = base / f"h{h}_optuna{suffix}_metrics.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            for split in ("val", "test"):
                m = d[split]["model"]
                rows.append({"horizon": h, "mode": label, "split": split,
                             "seeds": d.get("seeds"), **m})
    return rows


def print_table(rows: list[dict]) -> None:
    header = "%-4s %-10s %-5s %-12s %-11s %-10s %-9s" % ("H", "模式", "集", "MSE", "MAPE(%)", "RMSE", "R2")
    print(header)
    print("-" * len(header))
    for r in rows:
        print("%-4d %-10s %-5s %-12.6f %-11.3f %-10.5f %-9.4f"
              % (r["horizon"], r["mode"], r["split"], r["MSE"], r["MAPE"], r["RMSE"], r["R2"]))


def print_persistence(config: str) -> None:
    base = PREDICTIONS_DIR if not config else PREDICTIONS_DIR.parent / config
    print("\n持续性基准 (测试集, 单位 power_pu):")
    for h in HORIZONS:
        f = base / f"h{h}_optuna_metrics.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        m = d["test"]["persistence"]
        print("  H=%-3d MSE=%.6f  MAPE=%.3f%%  RMSE=%.5f  R2=%.4f"
              % (h, m["MSE"], m["MAPE"], m["RMSE"], m["R2"]))


def main():
    parser = argparse.ArgumentParser(description="汇总各步长最终指标")
    parser.add_argument("--config", type=str, default="",
                        help="配置后缀 (如 two_stage_sigma3); 留空用 common 里的当前后缀")
    args = parser.parse_args()
    rows = collect(args.config)
    if not rows:
        print("没有找到指标文件, 请先运行 p6_evaluate")
        return
    print_table(rows)
    print_persistence(args.config)


if __name__ == "__main__":
    main()
