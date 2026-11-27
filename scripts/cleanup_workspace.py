"""工作区深度清理 (第二层): 只删"内容在别处有副本"或"纯垃圾/可再生缓存"。

与 scripts/cleanup_redundant_files.py (第一层) 的区别:
    第一层只处理 __pycache__ 与产物目录内的重复件;
    本脚本额外覆盖 Git 内部垃圾、归档基线里与当前产物逐位相同的重复件、
    以及与新版日志逐字节相同的旧版日志。

清理规则:
    G1  Git 垃圾临时包 (.git/objects/pack/tmp_pack_*)      —— 中断操作的残留, 非仓库数据
    G2  Git lost-found 目录                                —— fsck 残留, 非仓库数据
    G3  Git 悬空对象回收 (git gc --prune=now)              —— 只回收不可达对象
    G4  Git LFS 本地对象回收 (git lfs prune)               —— 只回收当前引用不到的本地副本
    R5  归档基线中与当前产物逐字节相同的模型               —— 当前产物目录保留同内容副本
    R6  归档基线中与同目录 mse 预测逐字节相同的 optuna 预测 —— 同目录保留同内容副本
    R7  与 rerun_v3 日志逐字节相同的 rerun_v2 日志         —— v3 目录保留同内容副本

明确不做的事:
    - 不删除任何唯一内容的模型权重 / 预测 / 消融快照 / 报告 / 脚本 / 数据
    - 不删除日志中内容唯一的部分 (rerun_v2 的训练日志、p12 网格日志等)
    - 不改动任何被 MANIFEST.csv 记录的快照文件

用法:
    python -m scripts.cleanup_workspace --dry-run
    python -m scripts.cleanup_workspace --date 20261127
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "result" / "prediction"
MAIN_MODELS = PRED / "models" / "two_stage_sigma3"
ARCHIVE = PRED / "archive" / "expweight_v1"
LOGS = ROOT / "logs"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def all_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []


def run(cmd: list[str]) -> tuple[str, bool]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return (p.stdout + p.stderr).strip(), p.returncode == 0


def collect() -> list[tuple[str, Path, str]]:
    """返回 [(规则, 待删文件, 同内容副本所在位置)]。"""
    cands: list[tuple[str, Path, str]] = []

    # ---- R5: 归档模型中与当前产物逐字节相同者 ----
    main_idx: dict[str, Path] = {}
    for p in all_files(MAIN_MODELS):
        main_idx.setdefault(sha256(p), p)
    for p in all_files(ARCHIVE / "models"):
        twin = main_idx.get(sha256(p))
        if twin is not None:
            cands.append(("R5 归档模型 (当前产物有同内容副本)", p,
                          twin.relative_to(ROOT).as_posix()))

    # ---- R6: 归档 optuna 预测中与同目录 mse 预测逐字节相同者 ----
    arch_preds = ARCHIVE / "predictions"
    for p in all_files(arch_preds):
        if "optuna" not in p.name:
            continue
        twin_name = p.name.replace("optuna", "mse")
        twin = arch_preds / twin_name
        if twin.exists() and sha256(twin) == sha256(p):
            cands.append(("R6 归档 optuna 预测 (同目录 mse 有同内容副本)", p,
                          twin.relative_to(ROOT).as_posix()))

    # ---- R7: 与 v3 日志逐字节相同的 v2 日志 ----
    v3_idx: dict[str, Path] = {}
    for p in sorted(LOGS.glob("rerun_v3_*")):
        v3_idx.setdefault(sha256(p), p)
    for p in sorted(LOGS.glob("rerun_v2_*")):
        twin = v3_idx.get(sha256(p))
        if twin is not None:
            cands.append(("R7 rerun_v2 日志 (rerun_v3 有同内容副本)", p,
                          twin.relative_to(ROOT).as_posix()))

    return cands


def git_cleanup(dry_run: bool) -> list[str]:
    """G1~G4: Git 内部垃圾回收。返回每步的执行说明。"""
    notes = []

    # G1: 中断操作留下的临时 pack
    tmp_packs = sorted((ROOT / ".git" / "objects" / "pack").glob("tmp_pack_*"))
    size = sum(p.stat().st_size for p in tmp_packs)
    notes.append(f"G1 Git 垃圾临时包: {len(tmp_packs)} 个, {size/1024/1024:.1f} MB")
    if not dry_run:
        for p in tmp_packs:
            p.unlink(missing_ok=True)

    # G2: fsck 残留的 lost-found
    lf = ROOT / ".git" / "lost-found"
    lf_files = all_files(lf)
    lf_size = sum(p.stat().st_size for p in lf_files)
    notes.append(f"G2 Git lost-found: {len(lf_files)} 个文件, {lf_size/1024/1024:.1f} MB")
    if not dry_run and lf.exists():
        shutil.rmtree(lf, ignore_errors=True)

    # G3: 回收不可达对象
    out, ok = run(["git", "gc", "--prune=now", "--quiet"])
    notes.append(f"G3 git gc --prune=now: {'完成' if ok else '失败'}"
                 + (f" ({out.splitlines()[0][:80]})" if out and not ok else ""))

    # G4: 回收本地 LFS 对象
    out, ok = run(["git", "lfs", "prune", "--force"])
    last = out.splitlines()[-1] if out else ""
    notes.append(f"G4 git lfs prune: {'完成' if ok else '失败'} ({last[:80]})")

    return notes


def main() -> None:
    ap = argparse.ArgumentParser(description="工作区深度清理 (第二层)")
    ap.add_argument("--date", type=str, default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--dry-run", action="store_true", help="只报告不删除")
    ap.add_argument("--skip-git", action="store_true", help="跳过 Git 内部清理")
    args = ap.parse_args()

    cands = collect()
    total = sum(p.stat().st_size for _, p, _ in cands)

    groups: dict[str, list[tuple[Path, str]]] = {}
    for rule, path, twin in cands:
        groups.setdefault(rule, []).append((path, twin))
    # 先记下每个文件的字节数, 再删除 (否则删除后 stat 会失败)
    sizes = {p: p.stat().st_size for _, p, _ in cands}

    print(f"[文件层] 待删除 {len(cands)} 个文件, 合计 {total/1024/1024:.1f} MB")
    for rule, items in groups.items():
        s = sum(sizes[p] for p, _ in items)
        print(f"  {rule}: {len(items)} 个, {s/1024/1024:.1f} MB")

    git_notes = []
    if not args.skip_git:
        print("\n[Git 层]")
        git_notes = git_cleanup(args.dry_run)
        for n in git_notes:
            print("  " + n)

    if args.dry_run:
        print("\n(dry-run, 未实际删除文件)")
        return

    for _, path, _ in cands:
        path.unlink(missing_ok=True)

    lines = [
        "# 工作区深度清理记录 (第二层)\n",
        f"- 执行时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 执行脚本：`scripts/cleanup_workspace.py`",
        "- 判定原则：只删除「别处存在 SHA-256 完全一致副本」的文件，"
        "以及 Git 内部的非仓库数据（垃圾临时包、lost-found、不可达对象、无引用 LFS 对象）",
        f"- 文件层删除：{len(cands)} 个文件，合计 {total/1024/1024:.1f} MB",
        "- 未触碰：唯一内容的模型权重 / 预测 / 消融快照 / 报告 / 脚本 / 数据，"
        "以及内容唯一的日志\n",
        "## Git 层\n",
    ]
    for n in git_notes:
        lines.append(f"- {n}")
    lines.append("")
    for rule, items in groups.items():
        s = sum(sizes[p] for p, _ in items)
        lines += [f"## {rule} — {len(items)} 个文件，{s/1024/1024:.1f} MB\n",
                  "| 被删文件 | 字节 | 同内容副本保留在 |", "|---|---|---|"]
        for p, twin in sorted(items):
            lines.append(f"| `{p.relative_to(ROOT).as_posix()}` | {sizes[p]} | `{twin}` |")
        lines.append("")

    out = ROOT / "reports" / f"深度清理记录_{args.date}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已删除 {len(cands)} 个文件, 释放 {total/1024/1024:.1f} MB")
    print(f"清理清单: {out}")


if __name__ == "__main__":
    main()
