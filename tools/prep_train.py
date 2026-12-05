# -*- coding: utf-8 -*-
"""prep_train.py —— 把 seed 语料转成训练可用的 jsonl（去掉 assistant 尾部 <eos>）。

为什么需要这一步：
  seed 文件里 assistant.text 以 `<eos>` 结尾（方便人读、方便 check_seed 校验）。
  但 MiniYuanYuan/tools/data.py 的 encode_row 会在整条样本末尾**自己补**一个 `<eos>`，
  如果 corpus 里也带一个，序列就变成 `…<eos><sep><eos>`，模型会学到"连续两个结束符"。
  所以训练前必须剥掉。

同时做三件事：
  1. 打乱顺序（按固定 seed，可复现），避免同类样本扎堆。
  2. 校验每个样本能无损 round-trip（encode→decode 必须还原）。
  3. 统计 token 长度分布，给出 max-len 建议。

用法：
    python tools/prep_train.py                       # 默认读 corpus/seed/*.jsonl
    python tools/prep_train.py --out corpus/merged/tactical_v1.jsonl
"""
import argparse
import glob
import io
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "MiniYuanYuan", "tools"))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="*", default=None,
                    help="输入 jsonl；默认 corpus/seed/*.jsonl（排除 EX_ 开头）")
    ap.add_argument("--out", default=os.path.join(ROOT, "corpus", "merged", "tactical_v1.jsonl"))
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max-len", type=int, default=1088)
    args = ap.parse_args()

    srcs = args.src or [p for p in sorted(glob.glob(os.path.join(ROOT, "corpus", "seed", "*.jsonl")))
                        if not os.path.basename(p).startswith("EX_")]
    if not srcs:
        raise SystemExit("没有找到输入文件")

    from tokenizer import Tokenizer
    import data as datamod
    tk = Tokenizer()

    rows = []
    dropped_eos = 0
    for p in srcs:
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            # v3：多轮 —— 所有 assistant 轮的尾部 <eos> 都要剥（encode_row 只在整条末尾补一个）
            for t in o["turns"]:
                if t.get("role") == "assistant":
                    a = t["text"]
                    if a.endswith("<eos>"):
                        t["text"] = a[: -len("<eos>")]
                        dropped_eos += 1
            rows.append(o)

    random.Random(args.seed).shuffle(rows)

    # round-trip + 长度统计
    # 注意：分词器把 " " 映射成 <space> token，decode 出来是字面量 "<space>"，
    # 所以比较前必须把 <space>/<newline> 还原成空白字符，否则 100% 误报。
    def unmap(s):
        return s.replace("<space>", " ").replace("<newline>", "\n")

    bad = []
    lens = []
    for o in rows:
        for t in o["turns"]:
            ids, unk = tk.encode_with_report(t["text"])
            if unk:
                bad.append((o["id"], t["text"], unk))
            if unmap(tk.decode(ids)) != t["text"]:
                bad.append((o["id"], t["text"], ["roundtrip"]))
        lens.append(len(datamod.encode_row(o, tk)[0]))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for o in rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    lens.sort()
    n = len(lens)
    over = sum(1 for x in lens if x > args.max_len)
    print("输入 %d 个文件 ｜ 输出 %d 条 -> %s" % (len(srcs), len(rows), args.out))
    print("剥掉尾部 <eos>：%d 条" % dropped_eos)
    print("序列长度：min %d ｜ p50 %d ｜ p90 %d ｜ p99 %d ｜ max %d"
          % (lens[0], lens[n // 2], lens[int(n * 0.9)], lens[int(n * 0.99)], lens[-1]))
    print("超过 --max-len(%d) 的样本：%d 条（%.2f%%）" % (args.max_len, over, 100.0 * over / n))
    if bad:
        print("!! round-trip / unk 问题 %d 处：" % len(bad))
        for b in bad[:10]:
            print("   ", b)
        return 1
    print("round-trip 与 unk 检查：全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
