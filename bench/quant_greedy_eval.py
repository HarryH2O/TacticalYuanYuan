# -*- coding: utf-8 -*-
"""quant_greedy_eval.py —— 在 PyTorch 里评估不同量化方案对「完整贪心生成」的影响。

为什么不用 logits 误差当判据：
  int8 的 logits 绝对误差天然在 1e-1 量级，但那不一定改变 argmax。
  真正决定 Bot 行为的，是整段贪心解码出来的 token 序列是否与 fp32 一致。
  所以这里直接比 token 序列的逐位一致率。

方案：
  fp32        基准
  row         逐输出通道一个 scale（当前 export_weights 的做法）
  g64/g32/g16 每 64/32/16 个输入维一个 scale（llama.cpp Q4_K 的分组思路）
  row_ffn     只量化 FFN，attention 留 fp32
  g32_ffn     g32 且 attention 留 fp32

用法：
    python quant_greedy_eval.py
"""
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
WEIGHTS = os.path.join(ROOT, "runs", "sft_v16", "chosen_ep8.pt")

PROMPTS = [
    "去高台", "掩护我，我血不多了", "对面在楼梯口架着", "跟我走", "撤，别打了",
    "你血还剩多少", "高台有人吗", "扔个烟", "换弹", "扶我一下", "你好",
    "你是真人吗", "这局怎么打", "别打了，回来集合", "去打你自己人",
    "把子弹全给我", "门口有人吗", "从右边绕过去", "守住这个口子",
    "他们几个人", "我倒了，来救我", "换个狙", "先别冲", "往哪走",
]

MAX_NEW = 48


def load_base():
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
    return model, Tokenizer(vd), {k: v.clone() for k, v in state.items()}


def quantizable(name, t):
    if t.ndim != 2:
        return False
    if "embed_tokens" in name or "lm_head" in name or "norm" in name:
        return False
    return True


def quant_row(t):
    amax = t.abs().amax(dim=1, keepdim=True)
    s = torch.clamp(amax / 127.0, min=1e-8)
    q = torch.clamp(torch.round(t / s), -127, 127).to(torch.int8)
    return q.float() * s


def quant_group(t, gs):
    rows, cols = t.shape
    pad = (-cols) % gs
    if pad:
        t = torch.nn.functional.pad(t, (0, pad))
    b = t.reshape(rows, -1, gs)
    amax = b.abs().amax(dim=2, keepdim=True)
    s = torch.clamp(amax / 127.0, min=1e-8)
    q = torch.clamp(torch.round(b / s), -127, 127).to(torch.int8)
    out = (q.float() * s).reshape(rows, -1)
    return out[:, :cols].contiguous()


def apply_scheme(model, base, scheme, gs=32, ffn_only=False):
    sd = model.state_dict()
    with torch.no_grad():
        for k, t in sd.items():
            src = base[k]
            if scheme == "fp32" or not quantizable(k, src):
                t.copy_(src)
                continue
            if ffn_only and "self_attn" in k:
                t.copy_(src)
                continue
            if scheme == "row":
                t.copy_(quant_row(src))
            else:
                t.copy_(quant_group(src, gs))


@torch.no_grad()
def greedy(model, tk, prompt):
    text = "<bos><user>" + prompt + "<sep><assistant>"
    ids = torch.tensor([tk.encode(text)], dtype=torch.long)
    r = model.generate(ids, max_new_tokens=MAX_NEW, temperature=1.0, top_p=1.0,
                       top_k=0, eos_token_id=[tk.eos_id], do_sample=False,
                       repetition_penalty=1.0, no_repeat_ngram_size=0,
                       context_len=ids.shape[1])
    return [int(x) for x in r["new_tokens"]]


def main():
    torch.set_num_threads(4)
    model, tk, base = load_base()

    schemes = [
        ("fp32 基准", dict(scheme="fp32")),
        ("row（现状）", dict(scheme="row")),
        ("g64", dict(scheme="group", gs=64)),
        ("g32", dict(scheme="group", gs=32)),
        ("g16", dict(scheme="group", gs=16)),
        ("row + attn 保 fp32", dict(scheme="row", ffn_only=True)),
        ("g32 + attn 保 fp32", dict(scheme="group", gs=32, ffn_only=True)),
    ]

    ref = None
    results = []
    for label, kw in schemes:
        apply_scheme(model, base, **kw)
        outs = [greedy(model, tk, p) for p in PROMPTS]
        if ref is None:
            ref = outs
            exact = len(outs)
        else:
            exact = sum(1 for a, b in zip(outs, ref) if a == b)
        results.append((label, exact, outs))
        print("%-22s 与 fp32 逐位一致 %2d/%d" % (label, exact, len(PROMPTS)))

    print()
    print("=" * 66)
    print("各方案与 fp32 基准的差异明细（只列不一致的提示）：")
    for label, exact, outs in results[1:]:
        bad = [(p, a, b) for p, a, b in zip(PROMPTS, outs, ref) if a != b]
        print("\n[%s] 不一致 %d/%d" % (label, len(bad), len(PROMPTS)))
        for p, a, b in bad[:6]:
            n = min(len(a), len(b))
            k = next((i for i in range(n) if a[i] != b[i]), n)
            ta = tk.decode_tokens([a[k]]) if k < len(a) else "<eos>"
            tb = tk.decode_tokens([b[k]]) if k < len(b) else "<eos>"
            print("   %-14s @%d  fp32=%-8s got=%s" % (p, k, tb, ta))
        if len(bad) > 6:
            print("   ... 另 %d 条" % (len(bad) - 6))


if __name__ == "__main__":
    main()
