"""diag_train_vs_holdout.py —— 区分「欠拟合」还是「泛化不足」。

做法：从训练语料里随机抽 N 条（这些是模型见过的），跑同一套判分。
  · 训练集准确率也低  → 欠拟合（容量/步数/语料本身有问题）
  · 训练集高、留出低  → 泛化不足（说法多样性不够，需增广）
"""

import argparse
import io
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MINI = os.path.join(ROOT, "MiniYuanYuan")
sys.path.insert(0, MINI)
sys.path.insert(0, os.path.join(MINI, "tools"))
sys.path.insert(0, os.path.join(MINI, "moxing"))

CONFIG = os.path.join(MINI, "configs",
                      "m12l_d384_stdgqa_kv2_bicrossgate1152_share2_w1088.json")
VOCAB = os.path.join(MINI, "corpus", "vocab_v2.json")
CORPUS = os.path.join(ROOT, "corpus", "merged", "tactical_v2.jsonl")


def parse_cmd(text):
    text = text.replace("<space>", " ").replace("<newline>", " ")
    if "<cmd>" not in text:
        return text.replace("<sep>", "").strip(), None, []
    head, tail = text.split("<cmd>", 1)
    tail = tail.split("<eos>")[0]
    parts = tail.split()
    if not parts:
        return head.replace("<sep>", "").strip(), None, []
    return head.replace("<sep>", "").strip(), parts[0], parts[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import torch
    from model_p4 import LMP4, cfg_p4
    from tokenizer import Tokenizer

    torch.set_num_threads(args.threads)
    with io.open(VOCAB, encoding="utf-8") as f:
        vd = json.load(f)
    with io.open(CONFIG, encoding="utf-8") as f:
        raw = json.load(f)
    raw.pop("_说明", None)
    raw["vocab_size"] = vd["total"]
    raw["eos_token_id"] = 3
    raw["attn_backend"] = "math"
    raw["grad_checkpoint"] = False
    cfg = cfg_p4(**raw)
    model = LMP4(cfg)
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state)
    model.eval()
    tk = Tokenizer(vd)

    rows = []
    with io.open(CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n]

    per_intent = {}
    n_ok = 0
    t0 = time.time()
    for r in rows:
        u = r["turns"][0]["text"]
        a = r["turns"][1]["text"]
        _, exp_i, exp_s = parse_cmd(a)
        prompt = "<bos><user>" + u + "<sep><assistant>"
        ids = torch.tensor([tk.encode(prompt)], dtype=torch.long)
        with torch.no_grad():
            g = model.generate(ids, max_new_tokens=48, temperature=0.0,
                               top_p=1.0, top_k=0, eos_token_id=[tk.eos_id],
                               do_sample=False, repetition_penalty=1.1,
                               no_repeat_ngram_size=3, context_len=ids.shape[1])
        out = tk.decode([int(x) for x in g["new_tokens"]],
                        skip_special_tokens=False).split("<eos>")[0]
        _, got_i, _ = parse_cmd(out)
        ok = got_i == exp_i
        n_ok += ok
        st = per_intent.setdefault(exp_i, [0, 0])
        st[1] += 1
        if ok:
            st[0] += 1

    dt = time.time() - t0
    print("=" * 60)
    print("训练集抽样（模型见过）｜ %d 条 ｜ %.1fs" % (len(rows), dt))
    print("意图正确 %d/%d (%.1f%%)" % (n_ok, len(rows), 100.0 * n_ok / len(rows)))
    print("-" * 60)
    for k in sorted(per_intent, key=lambda x: per_intent[x][0] / per_intent[x][1]):
        ok, tot = per_intent[k]
        print("  %-16s %2d/%-2d  %5.1f%%" % (k, ok, tot, 100.0 * ok / tot))


if __name__ == "__main__":
    main()
