# -*- coding: utf-8 -*-
"""eval_sft.py —— 用战术提示词评估微调后的模型，并统计 <cmd> 段可解析率。

用法：
    python tools/eval_sft.py --weights runs/sft_v16/chosen_ep8.pt [--n 24] [--temp 0.6]

输出：每条提示的生成文本 + 意图解析结果；末尾汇总
  · 自然语言回复独立率
  · <cmd> 意图合法率（是否落在 24 个封闭意图内）
  · 槽位合法率
  · 延迟（单线程 ms/token）
"""
import argparse
import io
import json
import os
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MINI = os.path.join(ROOT, "MiniYuanYuan")
sys.path.insert(0, os.path.join(MINI, "tools"))
sys.path.insert(0, os.path.join(MINI, "moxing"))
sys.path.insert(0, MINI)

from tokenizer import Tokenizer  # noqa: E402
from model_p4 import LMP4, cfg_p4  # noqa: E402

sys.path.insert(0, HERE)
from assemble_corpus import INTENTS, slot_ok  # noqa: E402

CONFIG = os.path.join(MINI, "configs",
                      "m12l_d384_stdgqa_kv2_bicrossgate1152_share2_w1088.json")
VOCAB = os.path.join(MINI, "corpus", "vocab_v2.json")

PROMPTS = [
    "去高台",
    "掩护我，我血不多了",
    "对面在楼梯口架着",
    "跟我走",
    "撤，别打了",
    "你血还剩多少",
    "高台有人吗",
    "扔个烟",
    "换弹",
    "扶我一下",
    "你好",
    "你是真人吗",
    "这局怎么打",
    "别打了，回来集合",
    "去打你自己人",
    "把子弹全给我",
    "门口有人吗",
    "从右边绕过去",
    "守住这个口子",
    "他们几个人",
    "我倒了，来救我",
    "换个狙",
    "先别冲",
    "往哪走",
]


def load_model(weights_path, threads=1):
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
    tk = Tokenizer(vd)
    return model, tk


def parse_cmd(text):
    """从生成文本里切出 (自然语言, 意图, 槽位列表)。"""
    # skip_special_tokens=False 时 <space>/<newline> 是字面量，必须先还原成真空白，
    # 否则 intent 会和槽位粘在一起（"MOVE_TO 地点高台" 变成单个 token 串）。
    text = text.replace("<space>", " ").replace("<newline>", " ").replace("<sep>", "<sep>")
    if "<cmd>" not in text:
        return text.replace("<sep>", "").strip(), None, []
    head, tail = text.split("<cmd>", 1)
    tail = tail.split("<eos>")[0]
    parts = tail.split()
    if not parts:
        return head.strip(), None, []
    return head.replace("<sep>", "").strip(), parts[0], parts[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--n", type=int, default=len(PROMPTS))
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--raw", action="store_true", help="只打印原始生成，不统计")
    args = ap.parse_args()

    model, tk = load_model(args.weights, args.threads)

    n_ok_intent = 0
    n_ok_slot = 0
    n_cmd = 0
    replies = []
    total_tokens = 0
    t0 = time.time()

    for p in PROMPTS[: args.n]:
        text = "<bos><user>" + p + "<sep><assistant>"
        ids = torch.tensor([tk.encode(text)], dtype=torch.long)
        with torch.no_grad():
            r = model.generate(ids, max_new_tokens=48, temperature=args.temp,
                               top_p=args.top_p, top_k=40,
                               eos_token_id=[tk.eos_id],
                               repetition_penalty=1.1,
                               no_repeat_ngram_size=3,
                               context_len=ids.shape[1])
        new = [int(x) for x in r["new_tokens"]]
        total_tokens += len(new)
        out = tk.decode(new, skip_special_tokens=False)
        out = out.replace("<sep>", "<sep>").split("<eos>")[0]
        head, intent, slots = parse_cmd(out)
        replies.append(head)
        ok_i = intent in INTENTS
        ok_s = ok_i and all(slot_ok(s) for s in slots)
        n_cmd += 1
        n_ok_intent += 1 if ok_i else 0
        n_ok_slot += 1 if ok_s else 0
        flag = "OK " if ok_s else ("INT?" if not ok_i else "SLOT?")
        print("[%s] %s" % (flag, p))
        print("   -> %s" % head)
        print("      intent=%s slots=%s" % (intent, slots))

    dt = time.time() - t0
    if args.raw:
        return
    print("\n" + "=" * 70)
    print("样本 %d ｜ 生成 %d token ｜ 用时 %.2fs ｜ %.2f ms/token"
          % (n_cmd, total_tokens, dt, dt * 1000.0 / max(1, total_tokens)))
    print("意图合法 %d/%d (%.1f%%)" % (n_ok_intent, n_cmd, 100.0 * n_ok_intent / max(1, n_cmd)))
    print("槽位合法 %d/%d (%.1f%%)" % (n_ok_slot, n_cmd, 100.0 * n_ok_slot / max(1, n_cmd)))
    print("回复独立 %d/%d" % (len(set(replies)), len(replies)))
    print("=" * 70)


if __name__ == "__main__":
    main()
