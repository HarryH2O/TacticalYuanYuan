# -*- coding: utf-8 -*-
"""merge_v3.py —— 合并 v3 训练集，按 user 文本去重。

来源：
  corpus/merged/tactical_v3_single.jsonl   v2 剔除 126 条错标 REFUSE 后的 5205 条
  corpus/seed/V3_lowfreq.jsonl             8 低频意图 × 40 教师原话
  corpus/seed/V3_bulk.jsonl                1959 条受控变形
  corpus/seed/M_multiturn.jsonl            1200 条多轮会话

去重键：
  · 单轮：归一化后的 user 文本（去状态前缀、去语气词、去标点）
  · 多轮：整条会话的 user 拼接（多轮不参与单轮去重，单独统计）
  优先级：V3_lowfreq > V3_bulk > tactical_v3_single（教师原话最干净）

用法：
    python tools/merge_v3.py --out corpus/merged/tactical_v3.jsonl
"""
import argparse
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FILLER = "啊呗呢呀啦嘛哦哈吧么的了"
PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")


def norm(t):
    t = PREFIX_RE.sub("", t).strip()
    for ch in "，。！？、,.!?~ 　":
        t = t.replace(ch, "")
    return "".join(c for c in t if c not in FILLER)


def load(p):
    out = []
    if not os.path.exists(p):
        return out
    for line in io.open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "corpus", "merged", "tactical_v3.jsonl"))
    args = ap.parse_args()

    S = os.path.join(ROOT, "corpus")
    sources = [
        ("lowfreq", os.path.join(S, "seed", "V3_lowfreq.jsonl")),
        ("bulk", os.path.join(S, "seed", "V3_bulk.jsonl")),
        ("v3_single", os.path.join(S, "merged", "tactical_v3_single.jsonl")),
    ]

    seen = set()
    merged = []
    stats = []
    for name, p in sources:
        rows = load(p)
        kept = 0
        for o in rows:
            turns = o.get("turns") or []
            if len(turns) < 2:
                continue
            k = norm(turns[0].get("text", ""))
            if len(k) < 2 or k in seen:
                continue
            seen.add(k)
            merged.append(o)
            kept += 1
        stats.append((name, len(rows), kept))

    # 多轮单独加入（不参与单轮去重）
    multi = load(os.path.join(S, "seed", "M_multiturn.jsonl"))
    merged.extend(multi)

    # 意图分布
    dist = {}
    CMD_RE = re.compile(r"<cmd>([A-Z_]+)")
    for o in merged:
        for t in o["turns"]:
            if t.get("role") == "assistant":
                m = CMD_RE.search(t.get("text", ""))
                if m:
                    dist[m.group(1)] = dist.get(m.group(1), 0) + 1

    for name, n, kept in stats:
        print("%-12s 读入 %5d -> 保留 %5d" % (name, n, kept))
    print("多轮        %5d 条（%d 轮合计）" % (len(multi), sum(len(o["turns"]) for o in multi)))
    print("总计 %d 条" % len(merged))
    print("\n意图分布（按 assistant 轮计）:")
    for k, v in sorted(dist.items(), key=lambda x: -x[1]):
        print("  %-16s %d" % (k, v))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for o in merged:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("\n-> %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
