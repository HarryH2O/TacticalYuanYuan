# -*- coding: utf-8 -*-
"""check_label_conflict.py —— 交叉标签冲突检查（v5 语料工程的关键守卫）。

为什么需要：
  sft_v7 的意图准确率只有 56.7%，探针里出现「撤」→MOVE_TO、「别乱跑」→FOLLOW、
  「你去打自己人」→SUPPRESS 这类错误。逐条追查发现根因不是模型容量，而是**同一个
  user 文本在语料里被标注成多个互斥意图** —— 模型只能学到平均，必然猜错。

  旧语料（A_/B_/C_/D_/M_/N_/S_/T_/V3_）是既成事实，几百到几千条，改不动也不该改；
  新语料（G_*）是补丁，**必须服从旧语料的多数标签**，不许引入新冲突。

判定规则：
  · 按 (user 文本) 归并所有 seed 文件里的 (user -> intent) 配对；
  · 某 user 出现 >=2 种意图，且每种都有 >=MIN_EACH 条 -> 记为硬冲突；
  · 若冲突方里有 NEW_PREFIX 开头的文件，说明是新语料引入的，必须修；
  · 输出可直接执行的删除清单（从新语料里剔除这些 user）。

用法：
    python tools/check_label_conflict.py            # 只报告
    python tools/check_label_conflict.py --strict   # 有新语料引入的冲突就非 0 退出
"""
import argparse
import collections
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEED = os.path.join(ROOT, "corpus", "seed")

# 已弃用的旧闲聊语料：里面大量「有人吗/你怎么样」被标成 CHAT，与战术语料冲突，
# mix_corpus 已经不再读它，冲突统计也必须排除，否则永远修不完。
SKIP = {"E_chitchat.jsonl"}

NEW_PREFIX = ("G_",)
MIN_EACH = 1


def collect():
    """-> {user: {intent: Counter(file -> n)}}"""
    m = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for f in sorted(os.listdir(SEED)):
        if not f.endswith(".jsonl") or f in SKIP:
            continue
        for ln in io.open(os.path.join(SEED, f), encoding="utf-8"):
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            last_user = None
            for t in row.get("turns") or []:
                role = t.get("role")
                if role == "user":
                    last_user = t.get("text") or ""
                elif role == "assistant" and last_user is not None:
                    a = t.get("text") or ""
                    i = a.find("<cmd>")
                    intent = "CHAT" if i < 0 else a[i + 5:].split(" ")[0].split("<")[0]
                    m[last_user][intent][f] += 1
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="有新语料引入的冲突则非 0 退出")
    ap.add_argument("--show", type=int, default=40, help="最多打印多少条")
    args = ap.parse_args(argv)

    m = collect()
    hard = []       # (user, {intent: {file: n}})
    new_bad = []    # 新语料参与的冲突
    for user, by_intent in m.items():
        # 过滤掉样本量过小的意图（1 条噪声不足以定性）
        sig = {i: dict(c) for i, c in by_intent.items() if sum(c.values()) >= MIN_EACH}
        if len(sig) < 2:
            continue
        hard.append((user, sig))
        if any(f.startswith(NEW_PREFIX) for c in sig.values() for f in c):
            new_bad.append((user, sig))

    print("硬冲突 user 数：%d（其中新语料参与 %d 条）" % (len(hard), len(new_bad)))
    print()
    if new_bad:
        print("---- 新语料引入的冲突（必须修） ----")
        for user, sig in new_bad[:args.show]:
            parts = []
            for i, c in sorted(sig.items(), key=lambda kv: -sum(kv[1].values())):
                parts.append("%s=%d(%s)" % (i, sum(c.values()), ",".join(c)))
            print("  %-14s %s" % (user, "  ".join(parts)))
        print()
        print("建议：从 G_* 里删除下列 user")
        for user, _ in new_bad:
            print("    %s" % user)
    else:
        print("新语料零冲突。")

    if args.strict and new_bad:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
