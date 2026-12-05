# -*- coding: utf-8 -*-
"""greedy_decode.py —— PyTorch 侧贪心解码，作为 Java 内核的等价性基准。

用法：
    python greedy_decode.py [--out out/greedy_ref.json]

产物：
    out/greedy_ref.json  [{prompt, ids:[...], text}]，供 Java 侧 GreedyCompare 逐 token 比对。

为什么不用 logits 对齐而用 token 序列对齐：
  int8 权重下 logits 的绝对误差天然在 1e-1 量级（量化噪声），拿 5e-2 卡必然 FAIL，
  但 top1 一致时生成结果完全等价。对「Bot 能不能正确回话」这个目标来说，
  唯一有意义的判据是贪心解码出的 token 序列是否逐位相同。
"""
import argparse
import io
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MINI = os.path.join(ROOT, "MiniYuanYuan")
sys.path.insert(0, os.path.join(MINI, "tools"))
sys.path.insert(0, os.path.join(MINI, "moxing"))
sys.path.insert(0, MINI)
sys.path.insert(0, HERE)

from tokenizer import Tokenizer  # noqa: E402
from model_p4 import LMP4, cfg_p4  # noqa: E402

CONFIG = os.path.join(MINI, "configs",
                      "m12l_d384_stdgqa_kv2_bicrossgate1152_share2_w1088.json")
VOCAB = os.path.join(MINI, "corpus", "vocab_v2.json")
WEIGHTS = os.path.join(ROOT, "runs", "sft_v16", os.environ.get("TCBC_CKPT", "chosen_ep8.pt"))
OUT = os.path.join(ROOT, "out", "greedy_ref.json")

PROMPTS = [
    "去高台", "掩护我，我血不多了", "对面在楼梯口架着", "跟我走", "撤，别打了",
    "你血还剩多少", "高台有人吗", "扔个烟", "换弹", "扶我一下", "你好",
    "你是真人吗", "这局怎么打", "别打了，回来集合", "去打你自己人",
    "把子弹全给我", "门口有人吗", "从右边绕过去", "守住这个口子",
    "他们几个人", "我倒了，来救我", "换个狙", "先别冲", "往哪走",
]


def load_model(threads=1):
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
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state)
    model.eval()
    return model, Tokenizer(vd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-new", type=int, default=48)
    args = ap.parse_args()

    model, tk = load_model()
    rows = []
    for p in PROMPTS:
        text = "<bos><user>" + p + "<sep><assistant>"
        ids = torch.tensor([tk.encode(text)], dtype=torch.long)
        with torch.no_grad():
            # 必须显式 do_sample=False：model_p4.generate 的 do_sample 默认是 True，
            # 只把 temperature 设成 0 只会变成 logits/1e-5 的「近似 one-hot 采样」，
            # 数值上会溢出成 NaN，得到的根本不是贪心序列。
            r = model.generate(ids, max_new_tokens=args.max_new, temperature=1.0,
                               top_p=1.0, top_k=0, eos_token_id=[tk.eos_id],
                               do_sample=False, repetition_penalty=1.0,
                               no_repeat_ngram_size=0,
                               context_len=ids.shape[1])
        new = [int(x) for x in r["new_tokens"]]
        rows.append({
            "prompt": p,
            "prefix": tk.encode(text),
            "ids": new,
            "text": tk.decode(new, skip_special_tokens=False),
        })
        print("%-14s -> %s" % (p, rows[-1]["text"]))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
