"""固化一次消融实验结果 (不可变快照 + 校验清单)。

背景:
    消融实验产物 (result/prediction/ablation/*) 会被下一次重跑直接覆盖,
    无法回答"三个月前那次实验到底跑出了什么、对应的是哪一批模型权重"。
    本脚本把一次运行的产物冻结成带日期的快照, 并对上游关键文件
    (模型权重 / PIEM 配置 / 测试集预测) 计算 SHA-256, 形成可追溯链条:

        快照目录/
            ablation_*.csv|json|md      <- 汇总口径产物 (原样拷贝)
            MANIFEST.csv                 <- 快照文件 + 上游文件的 SHA-256
            MANIFEST.md                  <- 人读版清单

用法:
    python -m scripts.record_ablation_results --date 20261127
    python -m scripts.record_ablation_results --date 20261127 --note "改版后正式重跑"
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "result" / "prediction"
ABLATION_DIR = PRED / "ablation"
MODELS_DIR = PRED / "models" / "two_stage_sigma3"
PREDS_DIR = PRED / "predictions" / "two_stage_sigma3"

MODES = ["mse", "piem", "piem_asym", "piem_nophy", "piem_nopeak"]
HORIZONS = [1, 4, 16]
SEEDS = [42, 43, 44]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_snapshot_files() -> list[Path]:
    """消融汇总产物 (拷贝进快照)。"""
    return sorted(p for p in ABLATION_DIR.iterdir()
                  if p.is_file() and p.name.startswith("ablation_"))


def collect_upstream_files() -> list[Path]:
    """上游关键产物: 模型权重 / PIEM 配置 / 测试集预测 / 指标 json。"""
    files: list[Path] = []
    for h in HORIZONS:
        for mode in MODES:
            for form in ("", "_res"):
                tag = f"h{h}_{mode}{form}"
                for seed in SEEDS:
                    files += [
                        MODELS_DIR / f"{tag}_seed{seed}.pt",
                        MODELS_DIR / f"{tag}_seed{seed}_piem.json",
                        MODELS_DIR / f"{tag}_seed{seed}_history.json",
                    ]
                files += [
                    PREDS_DIR / f"{tag}_test.csv",
                    PREDS_DIR / f"{tag}_val.csv",
                    PREDS_DIR / f"{tag}_metrics.json",
                ]
    return [p for p in files if p.exists()]


def main() -> None:
    ap = argparse.ArgumentParser(description="固化消融实验结果快照")
    ap.add_argument("--date", type=str, default=datetime.now().strftime("%Y%m%d"),
                    help="快照日期标签 (YYYYMMDD)")
    ap.add_argument("--note", type=str, default="", help="快照备注")
    args = ap.parse_args()

    out_dir = ABLATION_DIR / "records" / args.date
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, str, str, str]] = []  # (类别, 相对路径, SHA256, 字节数)

    snap_files = collect_snapshot_files()
    for src in snap_files:
        dst = out_dir / src.name
        shutil.copy2(src, dst)
        rows.append(("snapshot", dst.relative_to(ROOT).as_posix(),
                     sha256(dst), str(dst.stat().st_size)))

    up_files = collect_upstream_files()
    for src in up_files:
        rows.append(("upstream", src.relative_to(ROOT).as_posix(),
                     sha256(src), str(src.stat().st_size)))

    manifest = out_dir / "MANIFEST.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as f:
        f.write("category,path,sha256,bytes\n")
        for cat, path, digest, size in rows:
            f.write(f"{cat},{path},{digest},{size}\n")

    md = out_dir / "MANIFEST.md"
    lines = [
        f"# 消融实验结果快照 {args.date}\n",
        f"- 固化时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 备注：{args.note or '(无)'}",
        f"- 快照产物：{len(snap_files)} 个（ablation_* 汇总文件，原样拷贝）",
        f"- 上游关键文件：{len(up_files)} 个（模型权重 / PIEM 配置 / 训练历史 / 测试集预测 / 指标 json）",
        "- 校验方式：对 MANIFEST.csv 中的路径重算 SHA-256 应完全一致\n",
        "## 快照文件\n",
        "| 文件 | SHA-256 | 字节 |",
        "|---|---|---|",
    ]
    for cat, path, digest, size in rows:
        if cat == "snapshot":
            lines.append(f"| `{path}` | `{digest[:16]}…` | {size} |")
    lines += ["\n## 上游文件（前 20 条，完整清单见 MANIFEST.csv）\n",
              "| 文件 | SHA-256 | 字节 |", "|---|---|---|"]
    for cat, path, digest, size in rows:
        if cat == "upstream":
            lines.append(f"| `{path}` | `{digest[:16]}…` | {size} |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"快照已写入: {out_dir}")
    print(f"  快照文件 {len(snap_files)} 个, 上游文件 {len(up_files)} 个")
    print(f"  清单: {manifest}")


if __name__ == "__main__":
    main()
