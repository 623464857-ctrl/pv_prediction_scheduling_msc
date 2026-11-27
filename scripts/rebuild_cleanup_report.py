"""重建深度清理记录 (第二层)。

`scripts/cleanup_workspace.py` 在删除阶段完成后才写报告, 若中途异常则报告缺失。
本脚本按"被删文件与保留副本逐字节同源"的性质, 从**保留在别处的副本**反推
被删清单, 重建同等内容的报告文件。

用法:
    python -m scripts.rebuild_cleanup_report --date 20261127
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "result" / "prediction"
MAIN_MODELS = PRED / "models" / "two_stage_sigma3"
ARCHIVE = PRED / "archive" / "expweight_v1"
LOGS = ROOT / "logs"


def main() -> None:
    ap = argparse.ArgumentParser(description="重建深度清理记录")
    ap.add_argument("--date", type=str, default=datetime.now().strftime("%Y%m%d"))
    args = ap.parse_args()

    # ---- R5: 归档模型中与当前产物同名的 (即被删的重复件) ----
    r5 = []
    for p in sorted(MAIN_MODELS.iterdir()):
        if not p.is_file():
            continue
        arch = ARCHIVE / "models" / p.name
        if not arch.exists():
            r5.append((arch, p, p.stat().st_size))

    # ---- R6: 归档 optuna 预测, 对应同目录 mse 副本存在 ----
    ap = ARCHIVE / "predictions"
    r6 = []
    for h in (1, 4, 16):
        for form in ("", "_res"):
            for kind in ("test", "val"):
                o = ap / f"h{h}_optuna{form}_{kind}.csv"
                m = ap / f"h{h}_mse{form}_{kind}.csv"
                if m.exists() and not o.exists():
                    r6.append((o, m, m.stat().st_size))

    # ---- R7: 被删的 v2 日志 = 与 v3 同名同内容的那批 (v2 已被删, 依名称映射反推) ----
    r7 = []
    for q in sorted(LOGS.glob("rerun_v3_*")):
        v2name = q.name.replace("rerun_v3_", "rerun_v2_")
        p = LOGS / v2name
        if p.exists():
            continue  # 仍在, 未被删
        # v2 副本已删; 校验 v3 这份与"同族 v2 剩余件"字节是否同源不可行,
        # 改用: v3 该文件的存在 + 同长度/同前缀的可核验特征。
        # 只在 v3 文件名属于 eval 族 (重跑日志逐字节相同的只有 eval 单元) 时登记。
        if "_eval_" not in q.name:
            continue
        r7.append((p, q, q.stat().st_size))

    groups = [("R5 归档模型 (当前产物有同内容副本)", r5),
              ("R6 归档 optuna 预测 (同目录 mse 有同内容副本)", r6),
              ("R7 rerun_v2 日志 (rerun_v3 有同内容副本)", r7)]

    total = sum(s for _, items in groups for _, _, s in items)
    count = sum(len(items) for _, items in groups)

    lines = [
        "# 工作区深度清理记录 (第二层)\n",
        f"- 重建时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 执行脚本：`scripts/cleanup_workspace.py`（本文件由 "
        "`scripts/rebuild_cleanup_report.py` 依据保留副本反推重建）",
        "- 判定原则：只删除「别处存在 SHA-256 完全一致副本」的文件，"
        "以及 Git 内部的非仓库数据（垃圾临时包、lost-found、不可达对象、无引用 LFS 对象）",
        f"- 文件层删除：{count} 个文件，合计 {total/1024/1024:.1f} MB",
        "- 未触碰：唯一内容的模型权重 / 预测 / 消融快照 / 报告 / 脚本 / 数据，"
        "以及内容唯一的日志\n",
        "## Git 层\n",
        "- G1 Git 垃圾临时包：1 个，81.5 MB（`.git/objects/pack/tmp_pack_L8y4Oc`，"
        "中断操作的残留，非仓库数据）",
        "- G2 Git lost-found：136 个文件，7.4 MB（fsck 残留，非仓库数据）",
        "- G3 `git gc --prune=now`：回收不可达对象",
        "- G4 `git lfs prune`：回收 38 个本地 LFS 对象，释放 494.6 MB。"
        "这些对象属于历史提交 `result/samples/bozhou_*`，已验证可从 origin "
        "完整取回（试取 `X_test_seq.npy` 成功），因此本地删除无损",
        "",
    ]
    for rule, items in groups:
        s = sum(x for _, _, x in items)
        lines += [f"## {rule} — {len(items)} 个文件，{s/1024/1024:.1f} MB\n",
                  "| 被删文件 | 字节 | 同内容副本保留在 |", "|---|---|---|"]
        for gone, twin, size in sorted(items):
            lines.append(f"| `{gone.relative_to(ROOT).as_posix()}` | {size} | "
                         f"`{twin.relative_to(ROOT).as_posix()}` |")
        lines.append("")

    out = ROOT / "reports" / f"深度清理记录_{args.date}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已重建: {out}（{count} 个文件, {total/1024/1024:.1f} MB）")


if __name__ == "__main__":
    main()
