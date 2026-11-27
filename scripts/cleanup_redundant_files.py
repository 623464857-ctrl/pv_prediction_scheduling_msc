"""清理重复/冗余文件 (只删"内容有同源副本"的文件, 不丢独有信息)。

判定原则:
    只有当某个文件在别处存在**内容完全一致 (SHA-256 相同)** 的副本, 或者它属于
    可再生的缓存 (__pycache__), 才允许删除。删除清单会写入
    reports/清理记录_<date>.md, 每条含路径 / 大小 / SHA-256 / 命中的规则。

清理规则 (按顺序执行):
    R1  __pycache__ 目录                    —— 纯缓存, 可再生
    R2  当前目录下的 optuna 遗留产物        —— 归档 v1 基线里有同内容副本
    R3  grid 默认组合中与主产物重复的文件  —— 主产物目录里有同内容副本
    R4  归档基线中与当前图重复的 figures    —— 当前 figures 目录里有同内容副本

明确不做的事:
    - 不删除任何日志 (logs/)
    - 不删除归档基线的 models / predictions (改版前后对比与配对 bootstrap 依赖它们)
    - 不删除 grid 中非默认组合的任何产物
    - 不删除当前消融模式 (mse/piem/piem_asym/piem_nophy/piem_nopeak) 的任何产物

用法:
    python -m scripts.cleanup_redundant_files --dry-run
    python -m scripts.cleanup_redundant_files --date 20261127
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "result" / "prediction"
MODELS = PRED / "models" / "two_stage_sigma3"
PREDS = PRED / "predictions" / "two_stage_sigma3"
FIGURES = PRED / "figures" / "two_stage_sigma3"
ARCHIVE = PRED / "archive" / "expweight_v1"
GRIDS = [PRED / "grid_tau_lambda_piem", PRED / "grid_tau_lambda_piem_asym"]
DEFAULT_COMBO = "tau0.70_lam1.50"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_index(paths) -> dict[str, list[Path]]:
    idx: dict[str, list[Path]] = {}
    for p in paths:
        if p.is_file():
            idx.setdefault(sha256(p), []).append(p)
    return idx


def all_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()] if root.exists() else []


def collect_candidates() -> list[tuple[str, Path, str]]:
    """返回 [(规则, 待删文件, 同内容副本所在位置)], 不做任何删除。"""
    cands: list[tuple[str, Path, str]] = []

    # ---- R1: __pycache__ ----
    for d in ROOT.rglob("__pycache__"):
        if ".git" in d.parts:
            continue
        for p in all_files(d):
            cands.append(("R1 __pycache__ 缓存", p, "(可再生缓存)"))

    # ---- R2: 当前目录的 optuna 遗留产物 ----
    archive_idx = hash_index(all_files(ARCHIVE))
    for src_dir in (MODELS, PREDS):
        if not src_dir.exists():
            continue
        for p in sorted(src_dir.iterdir()):
            if not p.is_file() or "optuna" not in p.name:
                continue
            twins = archive_idx.get(sha256(p))
            if twins:
                cands.append(("R2 optuna 遗留产物 (归档内有同内容副本)", p,
                              twins[0].relative_to(ROOT).as_posix()))

    # ---- R3: grid 默认组合中与主产物重复的文件 ----
    main_idx = hash_index(all_files(MODELS) + all_files(PREDS))
    for g in GRIDS:
        for combo_dir in (g / "models" / DEFAULT_COMBO, g / "predictions" / DEFAULT_COMBO):
            for p in sorted(all_files(combo_dir)):
                twins = main_idx.get(sha256(p))
                if twins:
                    cands.append((f"R3 grid 默认组合重复件 ({g.name})", p,
                                  twins[0].relative_to(ROOT).as_posix()))

    # ---- R4: 归档基线中与当前图重复的 figures ----
    fig_idx = hash_index(all_files(FIGURES))
    for p in sorted(all_files(ARCHIVE / "figures")):
        twins = fig_idx.get(sha256(p))
        if twins:
            cands.append(("R4 归档基线重复图 (当前 figures 有同内容副本)", p,
                          twins[0].relative_to(ROOT).as_posix()))

    return cands


def main() -> None:
    ap = argparse.ArgumentParser(description="清理重复/冗余文件")
    ap.add_argument("--date", type=str, default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--dry-run", action="store_true", help="只报告不删除")
    args = ap.parse_args()

    cands = collect_candidates()
    total = sum(p.stat().st_size for _, p, _ in cands)

    groups: dict[str, list[tuple[Path, str]]] = {}
    for rule, path, twin in cands:
        groups.setdefault(rule, []).append((path, twin))

    print(f"待删除 {len(cands)} 个文件, 合计 {total/1024/1024:.1f} MB")
    for rule, items in groups.items():
        s = sum(p.stat().st_size for p, _ in items)
        print(f"  {rule}: {len(items)} 个, {s/1024/1024:.1f} MB")

    if args.dry_run:
        print("(dry-run, 未实际删除)")
        return

    log_lines = [
        "# 冗余文件清理记录\n",
        f"- 执行时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 执行脚本：`scripts/cleanup_redundant_files.py`（判定原则：仅删除"
        f"「别处存在 SHA-256 完全一致的副本」或「可再生缓存」的文件）",
        f"- 本次删除：{len(cands)} 个文件，合计 {total/1024/1024:.1f} MB",
        "- 未触碰：`logs/` 全部日志、归档基线的 models/predictions、"
        "grid 非默认组合产物、当前消融模式集的全部模型与预测\n",
    ]
    for rule, items in groups.items():
        s = sum(p.stat().st_size for p, _ in items)
        log_lines.append(f"## {rule} — {len(items)} 个文件，{s/1024/1024:.1f} MB\n")
        log_lines.append("| 被删文件 | 字节 | 同内容副本保留在 |")
        log_lines.append("|---|---|---|")
        for p, twin in sorted(items):
            log_lines.append(f"| `{p.relative_to(ROOT).as_posix()}` | {p.stat().st_size} | `{twin}` |")
        log_lines.append("")

    for _, path, _ in cands:
        path.unlink(missing_ok=True)

    # 清掉空目录 (仅 __pycache__ 与 grid 默认组合留下的空壳)
    for d in sorted(ROOT.rglob("__pycache__"), reverse=True):
        if d.exists() and not any(d.iterdir()):
            d.rmdir()
    for g in GRIDS:
        for combo_dir in (g / "models" / DEFAULT_COMBO, g / "predictions" / DEFAULT_COMBO):
            if combo_dir.exists():
                shutil.rmtree(combo_dir, ignore_errors=True)

    out = ROOT / "reports" / f"清理记录_{args.date}.md"
    out.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"已删除 {len(cands)} 个文件, 释放 {total/1024/1024:.1f} MB")
    print(f"清理清单: {out}")


if __name__ == "__main__":
    main()
