# -*- coding: utf-8 -*-
"""filter_replay.py —— 从回放语料里剔除「客服腔」样本。

背景：
  R_replay.jsonl 是基座自己的对话语料，用来防灾难性遗忘（占混合语料的 20%）。
  但里面有 58 条（1882 轮里的 3%）是客服/助手人格，例如：
      「您好，有什么可以帮您的？」「在的，很高兴为您服务，请问有什么可以帮您？」
  实测探针 `在吗` → `在的，请问有什么可以帮您`，就是这个污染源。
  3% 的占比足以让 20M 参数的模型在短问候上选中它，必须剔掉。

做法：只删命中客服腔的 assistant 轮所在的整条样本（不拆多轮，避免语义断裂）。
输出到 R_replay_clean.jsonl，mix_corpus.py 优先读它，读不到才回退原文件。

用法：
    python tools/filter_replay.py
    python tools/filter_replay.py --dry-run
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

# 客服腔 / 助手人格标记。宁可多删几条，也不要让「为您服务」进训练集。
SERVICE_PAT = [
    "有什么可以帮", "为您服务", "请问需要", "很高兴为您", "很高兴认识您",
    "我可以帮您", "需要我帮", "随时为您", "您的助手", "智能助手",
    "作为AI", "作为 AI", "我是一个AI", "纯文本AI", "AI程序", "人工智能助手",
]

# 自我暴露：模型不该说自己是「程序」「模型」「AI」
SELF_EXPOSE = ["我是一个程序", "我是模型", "语言模型", "算法", "代码写的"]

# 基座人设：MiniYuanYuan 的预训练人格是「沅沅」，一个百科问答助手。
# SFT 只跑 12 epoch、学习率 2e-4，抹不掉 2 epoch 预训练灌进去的身份，
# v8 采样里 `你好，你是谁？` 仍然答「我叫沅沅，是个纯文本的AI」。
# 这里把基座人设相关的整条样本剔掉（不拆多轮），再用 G_chat 的「小铁」人设
# 正面覆盖 —— 只删不补会让模型对「你叫啥」类问题失去方向，反而更容易回退到基座人格。
BASE_PERSONA = ["沅沅", "沅陵", "沅水", "龙舟之乡",
                "罗马", "古希腊", "元老院", "公元前", "帝国分裂", "朝代",
                "百科", "史料", "文献记载", "据记载", "资料来源"]


def hits(text):
    out = []
    for w in SERVICE_PAT:
        if w in text:
            out.append(w)
    for w in SELF_EXPOSE:
        if w in text:
            out.append(w)
    for w in BASE_PERSONA:
        if w in text:
            out.append(w)
    return out


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="剔除回放语料里的客服腔")
    ap.add_argument("--src", default=os.path.join(SEED, "R_replay.jsonl"))
    ap.add_argument("--out", default=os.path.join(SEED, "R_replay_clean.jsonl"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not os.path.exists(args.src):
        raise SystemExit("找不到 %s" % args.src)

    kept, dropped = [], []
    turns_in = turns_out = 0
    reasons = collections.Counter()

    for line in io.open(args.src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        bad = []
        for t in o.get("turns") or []:
            if t.get("role") == "assistant":
                turns_in += 1
                h = hits(t.get("text") or "")
                if h:
                    bad.extend(h)
        if bad:
            dropped.append((o.get("id"), bad))
            for b in bad:
                reasons[b] += 1
            continue
        kept.append(o)
        turns_out += sum(1 for t in o.get("turns") or [] if t.get("role") == "assistant")

    print("读入 %s" % args.src)
    print("  保留 %d 条 / %d 轮" % (len(kept), turns_out))
    print("  剔除 %d 条（原 %d 轮，占 %.2f%%）"
          % (len(dropped), turns_in, 100.0 * len(dropped) / max(1, len(kept) + len(dropped))))
    for w, n in reasons.most_common():
        print("    %-16s %d" % (w, n))

    if dropped:
        print("\n剔除样例（前 8）：")
        for sid, bad in dropped[:8]:
            print("    %-22s %s" % (sid, ",".join(bad)))

    if args.dry_run:
        print("\n--dry-run，未写文件")
        return 0

    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("\n写出 -> %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
