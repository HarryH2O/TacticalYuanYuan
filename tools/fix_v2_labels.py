# -*- coding: utf-8 -*-
"""fix_v2_labels.py —— 修正 v2 里的标签错误，产出 v3 的修正版单轮语料。

已确认的错误（v2 审计结果）：
  REFUSE 530 条里有 33 条其实是**问情报**（"几个人""报个坐标""还剩多少人"），
  被错标成 REFUSE，导致模型把"问数量"学成"拒绝回答"（留出集 `他们几个人` → `REFUSE/没法数`）。

处理：
  · 这些行**直接剔除**，不再重标 —— 因为 v3 已用教师新说法补了 260 条干净的 REPORT_ENEMY，
    重标只会把"看不清/数不了"这种坏回复带进 REPORT_ENEMY。
  · 其余行原样保留。

用法：
    python tools/fix_v2_labels.py
        --src corpus/merged/tactical_v2.jsonl
        --out corpus/merged/tactical_v3_single.jsonl
"""
import argparse
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# 判据：user 在问"几个/多少/坐标/在哪/有人吗"，却被标成 REFUSE
ASK_PAT = re.compile(r"几个|多少|几人|几个人|坐标|在哪|哪儿|哪边|有人|人多|多远|还剩|剩几|数数")
CMD_RE = re.compile(r"<cmd>([A-Z_]+)")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "corpus", "merged", "tactical_v2.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "corpus", "merged", "tactical_v3_single.jsonl"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    kept, dropped = [], []
    for line in io.open(args.src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        turns = o.get("turns") or []
        if len(turns) < 2:
            kept.append(o)
            continue
        u = turns[0].get("text", "")
        a = turns[1].get("text", "")
        m = CMD_RE.search(a)
        intent = m.group(1) if m else ""

        bad = (intent == "REFUSE" and ASK_PAT.search(u))
        if bad:
            dropped.append((u, a))
        else:
            kept.append(o)

    print("读入 %d 条 | 剔除错标 %d 条 | 保留 %d 条"
          % (len(kept) + len(dropped), len(dropped), len(kept)))
    print("剔除样例（前 10）:")
    for u, a in dropped[:10]:
        print("   %-24s -> %s" % (u, a))

    if args.dry_run:
        return 0

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("-> %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
