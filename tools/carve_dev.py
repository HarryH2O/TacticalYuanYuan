# -*- coding: utf-8 -*-
"""carve_dev.py —— 从训练语料里切出一份**真正未见**的 dev 集，用于挑 epoch。

为什么需要它：
  v16 之前一直用 `holdout_v3_clean.jsonl` 挑 epoch（best.pt 不可信，val_loss 与
  意图正确率不相关 —— val 里闲聊/回放占比高、又只有 35 窗）。用留出集选型等于
  让评测集参与训练决策，报出来的 96% 是乐观值。

做法：
  从 `corpus/merged/tactical_v17_prepped.jsonl` 里按意图分层抽 N 条**单轮**样本，
  与 holdout 文本零重叠，写成 dev 集；剩下的写成训练集。训练集与 dev 集互斥。

用法：
    python tools/carve_dev.py \
        --src corpus/merged/tactical_v17_prepped.jsonl \
        --dev-out eval/dev_v17_clean.jsonl \
        --train-out corpus/merged/tactical_v17_train.jsonl \
        --per-intent 12 \
        --holdout eval/holdout_v17.jsonl eval/holdout_v3_clean.jsonl
"""
import argparse
import collections
import io
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# 零重叠留出集优先；holdout_v3_clean.jsonl 已污染，但仍要排除，避免再进 dev。
HOLDOUT = [os.path.join(ROOT, "eval", "holdout_v17.jsonl"),
           os.path.join(ROOT, "eval", "holdout_v3_clean.jsonl")]

CMD_RE = re.compile(r"<cmd>(.*?)(?:<eos>|$)")
SKIP_INTENTS = {"CHAT"}          # 闲聊是自由生成，槽位/意图口径不同，不进 dev
R = random.Random(20261206)


def parse_cmd(text):
    m = CMD_RE.search(text)
    if not m:
        return None, []
    parts = m.group(1).split()
    if not parts:
        return None, []
    return parts[0], parts[1:]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        ROOT, "corpus", "merged", "tactical_v17_prepped.jsonl"))
    ap.add_argument("--dev-out", default=os.path.join(ROOT, "eval", "dev_v17_clean.jsonl"))
    ap.add_argument("--train-out", default=os.path.join(
        ROOT, "corpus", "merged", "tactical_v17_train.jsonl"))
    ap.add_argument("--per-intent", type=int, default=10)
    ap.add_argument("--holdout", nargs="+", default=HOLDOUT,
                    help="这些留出集的 prompt 一律不进 dev（可给多个）")
    args = ap.parse_args()

    banned = set()
    for hp in args.holdout:
        n0 = len(banned)
        for ln in io.open(hp, encoding="utf-8"):
            ln = ln.strip()
            if ln:
                banned.add(json.loads(ln)["prompt"])
        print("留出集 %s 收 %d 条" % (os.path.basename(hp), len(banned) - n0))
    print("holdout 文本共 %d 条，dev 集将排除这些句子" % len(banned))

    rows = []
    for ln in io.open(args.src, encoding="utf-8"):
        ln = ln.strip()
        if ln:
            rows.append(json.loads(ln))
    print("读入 %d 条" % len(rows))

    # 按意图分组（只收单轮、有明确 cmd、且不在 holdout 里的）
    buckets = collections.defaultdict(list)
    for r in rows:
        turns = r.get("turns") or []
        if len(turns) != 2:
            continue
        u, a = turns[0], turns[1]
        if u.get("role") != "user" or a.get("role") != "assistant":
            continue
        text = u["text"]
        if text in banned:
            continue
        intent, slots = parse_cmd(a["text"])
        if not intent or intent in SKIP_INTENTS:
            continue
        buckets[intent].append((r, text, intent, slots))

    dev, dev_ids = [], set()
    for intent in sorted(buckets):
        pool = buckets[intent]
        R.shuffle(pool)
        take = pool[:args.per_intent]
        for r, text, it, slots in take:
            dev.append({"id": "DEV-" + r["id"], "prompt": text,
                        "expect_intent": it, "expect_slots": slots})
            dev_ids.add(r["id"])

    # 训练集 = 全部 - dev；并把 dev 的 user 文本从多轮样本里一并剔除，
    # 否则同一句话会以「多轮里的一轮」形式留在训练集里，dev 分数偏高。
    dev_texts = set(d["prompt"] for d in dev)
    kept = []
    for r in rows:
        if r["id"] in dev_ids:
            continue
        if any(t.get("role") == "user" and t.get("text") in dev_texts
               for t in (r.get("turns") or [])):
            continue
        kept.append(r)

    with io.open(args.dev_out, "w", encoding="utf-8", newline="\n") as fh:
        for d in dev:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    with io.open(args.train_out, "w", encoding="utf-8", newline="\n") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    cnt = collections.Counter(d["expect_intent"] for d in dev)
    print("\ndev %d 条 -> %s" % (len(dev), args.dev_out))
    for k, v in sorted(cnt.items(), key=lambda x: -x[1]):
        print("  %-18s %d" % (k, v))
    print("\n训练集 %d 条（原 %d，切掉 %d）-> %s" % (
        len(kept), len(rows), len(rows) - len(kept), args.train_out))


if __name__ == "__main__":
    main()
