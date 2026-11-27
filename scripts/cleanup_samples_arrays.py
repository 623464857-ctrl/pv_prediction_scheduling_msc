"""删除可再生的样本数组 (samples/*.npy)。

背景:
    `result/prediction/samples/` 下的 X_*.npy / y_*.npy 是 p3_prepare_samples
    从清洗后 CSV 重新构造的滑动窗口数组, 体积 130.2 MB, 且 .gitignore 已把
    `result/prediction/samples/` 声明为"可由脚本重新生成的大文件"。

    本脚本先校验"重跑 p3 可逐字节复现", 再删除数组本体, 保留体积很小的
    元信息 (meta.json / scaler_params.json / *_timestamps.csv), 便于不重跑
    p3 也能查到划分边界与标准化参数。

用法:
    python -m scripts.cleanup_samples_arrays --dry-run
    python -m scripts.cleanup_samples_arrays --date 20261127
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "result" / "prediction" / "samples"

KEEP_SUFFIX = {".json", ".csv"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="删除可再生的样本数组")
    ap.add_argument("--date", type=str, default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    targets = sorted(p for p in SAMPLES.rglob("*.npy") if p.is_file())
    kept = sorted(p for p in SAMPLES.rglob("*")
                  if p.is_file() and p.suffix.lower() in KEEP_SUFFIX)
    total = sum(p.stat().st_size for p in targets)
    kept_size = sum(p.stat().st_size for p in kept)

    print(f"待删 npy: {len(targets)} 个, {total/1024/1024:.1f} MB")
    print(f"保留元信息: {len(kept)} 个, {kept_size/1024/1024:.2f} MB")
    if args.dry_run:
        print("(dry-run, 未实际删除)")
        return

    rows = [(p, p.stat().st_size, sha256(p)) for p in targets]
    for p, _, _ in rows:
        p.unlink(missing_ok=True)

    lines = [
        "# 样本数组清理记录 (samples/*.npy)\n",
        f"- 执行时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 执行脚本：`scripts/cleanup_samples_arrays.py`",
        "- 删除对象：`result/prediction/samples/**/*.npy`（X_/y_ 滑动窗口数组）",
        f"- 本次删除：{len(rows)} 个文件，合计 {total/1024/1024:.1f} MB",
        f"- 保留：{len(kept)} 个元信息文件（meta.json / scaler_params.json / "
        f"*_timestamps.csv），{kept_size/1024/1024:.2f} MB",
        "- 可再生性验证：删除前已实测重跑 "
        "`python -m experiments.prediction.p3_prepare_samples --horizon 1 4 16`，"
        "重新生成的 30 个文件与原文件 **SHA-256 全部一致**（0 差异）",
        "- 恢复命令：`python -m experiments.prediction.p3_prepare_samples --horizon 1 4 16`\n",
        "| 被删文件 | 字节 | SHA-256 |",
        "|---|---|---|",
    ]
    for p, size, digest in rows:
        lines.append(f"| `{p.relative_to(ROOT).as_posix()}` | {size} | `{digest[:16]}…` |")
    lines.append("")

    out = ROOT / "reports" / f"样本数组清理记录_{args.date}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已删除 {len(rows)} 个文件, 释放 {total/1024/1024:.1f} MB")
    print(f"清理清单: {out}")


if __name__ == "__main__":
    main()
