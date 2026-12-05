# -*- coding: utf-8 -*-
"""quant_experiment.py —— 比较不同 int8 量化粒度对模型输出的破坏程度。

背景：Java int8 内核与 PyTorch fp32 的贪心解码只有 10/24 逐位一致，而 Java fp32
内核是 24/24 —— 说明内核没问题，是「逐输出通道」这个量化粒度太粗，把 top1 打翻了。

本脚本在 numpy 里试几种方案，看哪种能把 top1 拉回 13/13：
  A. per-row（现状）：每行一个 scale，粒度最粗
  B. per-group gs=32/64：每 32/64 个输入维一个 scale（llama.cpp 的做法）
  C. 只量化 FFN、attn 留 fp32：折中

用法：
    python quant_experiment.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MINI = os.path.join(ROOT, "MiniYuanYuan")
sys.path.insert(0, HERE)

import ref_numpy as R

WEIGHTS = os.path.join(ROOT, "runs", "sft_v16", "chosen_ep8.pt")
TOKENS = [2, 5, 310, 500, 1200, 13, 3300, 5000, 7, 900, 1000, 14, 6000]


def load_fp32():
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    sd = {k: v.to(torch.float32).numpy() for k, v in ck["model"].items()}
    return ck["cfg"], sd


def is_quantizable(name, arr):
    if arr.ndim != 2:
        return False
    if "embed_tokens" in name or "lm_head" in name or "norm" in name:
        return False
    return True


def quant_row(arr):
    amax = np.abs(arr).max(axis=1, keepdims=True)
    s = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(arr / s), -127, 127).astype(np.int8)
    return q, s


def quant_group(arr, gs):
    """按输入维分组量化：把 cols 切成 gs 大小的块，每块独立算 scale。"""
    rows, cols = arr.shape
    pad = (-cols) % gs
    if pad:
        arr = np.pad(arr, ((0, 0), (0, pad)))
    blocks = arr.reshape(rows, -1, gs)
    amax = np.abs(blocks).max(axis=2, keepdims=True)
    s = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(blocks / s), -127, 127).astype(np.int8)
    return q.reshape(rows, -1)[:, :cols], s[:, :, 0], pad


class QuantWeights(R.Weights):
    """覆盖 Weights，按指定方案量化。"""

    def __init__(self, cfg, sd, scheme, gs=32, ffn_only=False):
        self.cfg = cfg
        self.w = {}
        self.scale = {}
        self.group = {}
        self.pad = {}
        for k, a in sd.items():
            a = a.astype(np.float32)
            if not (scheme != "fp32" and is_quantizable(k, a)):
                self.w[k] = a
                continue
            if ffn_only and "self_attn" in k:
                self.w[k] = a
                continue
            if scheme == "row":
                q, s = quant_row(a)
                self.w[k] = q
                self.scale[k] = s[:, 0]
            else:
                q, s, pad = quant_group(a, gs)
                self.w[k] = q
                self.scale[k] = s
                self.group[k] = gs
                self.pad[k] = pad

    def lin(self, x, name):
        W = self.w[name]
        if name not in self.scale:
            return x @ W.T
        if name in self.group:
            gs = self.group[name]
            pad = self.pad[name]
            cols = W.shape[1]
            xp = np.pad(x, ((0, 0), (0, pad))) if pad else x
            nb = xp.shape[1] // gs
            # (T, nb, gs) * (rows, nb, gs) -> 分组点积
            xb = xp.reshape(xp.shape[0], nb, gs)
            wb = W.reshape(W.shape[0], nb, gs).astype(np.float32)
            out = np.einsum("tbg,rbg->trb", xb, wb)          # (T, rows, nb)
            return (out * self.scale[name][None, :, :]).sum(axis=2)
        s = self.scale[name]
        return (x @ W.astype(np.float32).T) * s.T


def eval_scheme(cfg, sd, scheme, gs=32, ffn_only=False):
    w = QuantWeights(cfg, sd, scheme, gs, ffn_only)
    m = R.Model(w)
    out = []
    for i in range(len(TOKENS)):
        out.append(np.asarray(m.forward(TOKENS[: i + 1]), dtype=np.float32))
    return np.stack(out)


def main():
    cfg, sd = load_fp32()
    base = eval_scheme(cfg, sd, "fp32")
    print("基准 fp32 自身 argmax: %s" % [int(r.argmax()) for r in base])
    print()

    trials = [
        ("per-row（现状）", dict(scheme="row")),
        ("per-group gs=128", dict(scheme="group", gs=128)),
        ("per-group gs=64", dict(scheme="group", gs=64)),
        ("per-group gs=32", dict(scheme="group", gs=32)),
        ("per-group gs=16", dict(scheme="group", gs=16)),
        ("per-row + attn 留 fp32", dict(scheme="row", ffn_only=True)),
        ("gs=32 + attn 留 fp32", dict(scheme="group", gs=32, ffn_only=True)),
    ]
    print("%-24s %8s %8s %8s" % ("方案", "top1匹配", "max|Δ|", "均|Δ|"))
    print("-" * 54)
    for label, kw in trials:
        got = eval_scheme(cfg, sd, **kw)
        agree = sum(int(got[i].argmax() == base[i].argmax()) for i in range(len(TOKENS)))
        d = np.abs(got - base)
        print("%-24s %5d/%-2d %8.4f %8.4f"
              % (label, agree, len(TOKENS), d.max(), d.mean()))


if __name__ == "__main__":
    main()
