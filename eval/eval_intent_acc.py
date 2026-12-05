"""eval_intent_acc.py —— 带标准答案的意图正确率评测。

与 tools/eval_sft.py 的区别（重要）：
  eval_sft.py 只判断「意图名是否在 24 个枚举内」——只要格式对就是 100%，
  哪怕答错意图也算通过，所以它**无法证明模型答对了**。
  本脚本拿留出集里的标准答案比对，测的是真实正确率。

用法：
    python eval/eval_intent_acc.py --weights runs/sft_v16/chosen_ep8.pt
    python eval/eval_intent_acc.py --weights out/sft_v16_int8.tcbw   # Java 侧见下

判分口径：
  intent_ok  意图完全一致
  slots_ok   期望槽位是前缀（"方位" 匹配 "方位东北"）；空期望表示不检查
  exact      两者都过
"""

import argparse
import io
import json
import os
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
# 默认用零重叠留出集：与训练语料 user 文本交集 0（tools/check_splits.py 核验）。
# eval/intent_holdout.jsonl（72 条）已有 60 条进了训练语料，只能当回归测试。
HOLDOUT = os.path.join(HERE, "holdout_v17.jsonl")


def load_model(weights_path, threads=1):
    import torch
    from model_p4 import LMP4, cfg_p4  # noqa
    from tokenizer import Tokenizer  # noqa

    torch.set_num_threads(threads)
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
    ck = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state)
    model.eval()
    return model, Tokenizer(vd)


def parse_cmd(text):
    text = text.replace("<space>", " ").replace("<newline>", " ")
    if "<cmd>" not in text:
        return text.replace("<sep>", "").strip(), None, []
    head, tail = text.split("<cmd>", 1)
    tail = tail.split("<eos>")[0]
    # <sep> 是训练格式里的合法分隔符（data.py 会在 assistant 段末尾补一个），
    # 模型因此稳定输出「意图<sep>」。不把它当空白切，意图名会变成 REGROUP<sep>。
    tail = tail.replace("<sep>", " ")
    parts = tail.split()
    if not parts:
        return head.replace("<sep>", "").strip(), None, []
    return head.replace("<sep>", "").strip(), parts[0], parts[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--holdout", default=HOLDOUT,
                    help="留出集路径；默认 eval/holdout_v17.jsonl")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0, help="0 = 贪心，与线上一致")
    ap.add_argument("--show-errors", action="store_true")
    args = ap.parse_args()

    import torch

    cases = []
    with io.open(args.holdout, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))

    model, tk = load_model(args.weights, args.threads)

    n_intent = n_slot = n_exact = 0
    per_intent = {}
    errors = []
    t0 = time.time()
    total_tok = 0

    for c in cases:
        prompt = "<bos><user>" + c["prompt"] + "<sep><assistant>"
        ids = torch.tensor([tk.encode(prompt)], dtype=torch.long)
        with torch.no_grad():
            r = model.generate(
                ids, max_new_tokens=48,
                temperature=args.temp, top_p=1.0, top_k=0,
                eos_token_id=[tk.eos_id],
                do_sample=False,               # 必须显式关采样
                repetition_penalty=1.1,
                no_repeat_ngram_size=3,
                context_len=ids.shape[1],
            )
        new = [int(x) for x in r["new_tokens"]]
        total_tok += len(new)
        out = tk.decode(new, skip_special_tokens=False).split("<eos>")[0]
        head, intent, slots = parse_cmd(out)

        exp_i = c["expect_intent"]
        ok_i = intent == exp_i
        exp_s = c.get("expect_slots") or []
        ok_s = ok_i and all(any(s.startswith(e) for s in slots) for e in exp_s)
        ok_e = ok_i and ok_s

        n_intent += ok_i
        n_slot += ok_s
        n_exact += ok_e
        st = per_intent.setdefault(exp_i, [0, 0])
        st[1] += 1
        if ok_e:
            st[0] += 1
        else:
            errors.append((c["id"], c["prompt"], exp_i, intent, slots, head))

    n = len(cases)
    dt = time.time() - t0
    print("=" * 72)
    print("权重 %s ｜ 样本 %d ｜ 线程 %d ｜ 贪心=%s" % (
        os.path.basename(args.weights), n, args.threads, args.temp == 0))
    print("意图正确 %d/%d (%.1f%%)" % (n_intent, n, 100.0 * n_intent / n))
    print("槽位正确 %d/%d (%.1f%%)" % (n_slot, n, 100.0 * n_slot / n))
    print("完全正确 %d/%d (%.1f%%)" % (n_exact, n, 100.0 * n_exact / n))
    print("生成 %d token / %.2fs / %.2f ms/token" % (
        total_tok, dt, dt * 1000.0 / max(1, total_tok)))
    print("-" * 72)
    for k in sorted(per_intent, key=lambda x: per_intent[x][0] / per_intent[x][1]):
        ok, tot = per_intent[k]
        flag = "" if ok == tot else "   <<<"
        print("  %-16s %2d/%-2d  %5.1f%%%s" % (k, ok, tot, 100.0 * ok / tot, flag))
    if args.show_errors and errors:
        print("-" * 72)
        print("错例：")
        for eid, p, ei, gi, sl, rp in errors:
            print("  %-12s %-18s 期望 %-16s 实际 %-16s 槽位 %s ｜ %s" % (
                eid, p, ei, gi, sl, rp))


if __name__ == "__main__":
    main()
