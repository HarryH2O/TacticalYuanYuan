# -*- coding: utf-8 -*-
"""verify_tcbw.py —— 校验 tcbw 权重文件里的数值是否等于「PyTorch 权重按 row 量化」。

动机：最早 Java int8 内核的贪心生成与 PyTorch fp32 只有 10/24 一致，但 PyTorch 自己
做 row 量化却有 23/24。既然内核 SIMD 与标量只差 8e-4、Java fp32 与 numpy fp32 只差 2e-5，
那问题只可能出在「Java 读到的 int8 权重」与「PyTorch 量化的 int8 权重」不是同一份。

修好导出后一致率升到 22/24（剩下两处见 INDEX.md 的量化一致性表），本脚本保留为
导出环节的回归检查：任何时候改 `tools/export_weights.py`，都该先跑它。

用法：
    python verify_tcbw.py out/sft_v16_int8.tcbw
"""
import json
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEIGHTS = os.path.join(ROOT, "runs", "sft_v16", "chosen_ep8.pt")


def read_tcbw(path):
    with open(path, "rb") as f:
        magic, ver, hlen = struct.unpack("<4sII", f.read(12))
        assert magic == b"TCBW", magic
        header = json.loads(f.read(hlen).decode("utf-8"))
        body = f.read()
    return header, body


def get(header, body, name):
    for t in header["tensors"]:
        if t["name"] == name:
            shape = tuple(t["shape"])
            n = int(np.prod(shape))
            if t["dtype"] == "i8":
                q = np.frombuffer(body, dtype=np.int8, count=n, offset=t["offset"])
                s = np.frombuffer(body, dtype=np.float32, count=shape[0],
                                  offset=t["scale_offset"])
                return q.reshape(shape).astype(np.float32) * s.reshape(-1, 1)
            if t["dtype"] == "f32":
                a = np.frombuffer(body, dtype=np.float32, count=n, offset=t["offset"])
                return a.reshape(shape)
    raise KeyError(name)


def row_quant(a):
    amax = np.abs(a).max(axis=1, keepdims=True)
    s = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(a / s), -127, 127)
    return (q * s).astype(np.float32)


def main():
    path = (sys.argv[1] if len(sys.argv) > 1
            else os.path.join(ROOT, "out", "sft_v16_int8.tcbw"))
    header, body = read_tcbw(path)
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    sd = {k: v.to(torch.float32).numpy() for k, v in ck["model"].items()}

    print("tcbw %s：%d 个张量" % (path, len(header["tensors"])))
    print()
    print("%-46s %-8s %10s %10s" % ("张量", "dtype", "max|Δ|", "判定"))
    print("-" * 80)

    worst = []
    for t in header["tensors"]:
        name = t["name"]
        src = t["alias_of"] if "alias_of" in t else name
        if src not in sd:
            print("%-46s %-8s %10s %10s" % (name, t["dtype"], "-", "源缺失"))
            continue
        got = get(header, body, name)
        ref = sd[src]
        if t["dtype"] == "i8":
            ref = row_quant(ref)
        d = np.abs(got - ref).max()
        rel = d / max(1e-9, np.abs(ref).max())
        ok = "OK" if rel < 1e-5 else ("近似" if rel < 1e-2 else "**不一致**")
        if rel >= 1e-5:
            worst.append((name, t["dtype"], d, rel, got.shape, ref.shape))
        print("%-46s %-8s %10.3e %10s" % (name, t["dtype"], d, ok))

    print()
    if not worst:
        print("结论：全部张量与「PyTorch 权重 + row 量化」一致")
        return
    print("结论：%d 个张量不一致" % len(worst))
    for name, dt, d, rel, gs, rs in worst:
        print("  %-46s %-4s max|Δ|=%.3e rel=%.2e  shape %s vs %s"
              % (name, dt, d, rel, gs, rs))


if __name__ == "__main__":
    main()
