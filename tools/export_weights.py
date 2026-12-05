# -*- coding: utf-8 -*-
"""export_weights.py —— 把 PyTorch 权重导出成 Java 内核能直接 mmap 的二进制。

为什么自己定格式：
  · 目标环境是 JVM（服务端/客户端），不能带 Python / ONNX Runtime；
  · 权重只有 ~20MB（int8），一次顺序读入即可，不需要任何反序列化框架；
  · 格式越简单，Java 侧越快、越不容易出错。

格式（小端）：
    magic   "TCBW"                    4 字节
    version u32 = 1                   4 字节
    hdr_len u32                       4 字节
    header  UTF-8 JSON，长度 hdr_len
    data    张量数据，按 header 里的 offset 顺序紧密排列

header JSON：
    {
      "config": {hidden_size, num_hidden_layers, num_attention_heads,
                 num_key_value_heads, head_dim, intermediate_size,
                 ffn_share_group, rms_norm_eps, rope_theta,
                 max_position_embeddings, vocab_size},
      "tensors": [ {"name","offset","shape","dtype"}, ... ]
    }
    dtype ∈ {"f32", "i8"}
    i8 张量额外带 "scale_offset"：逐输出通道（第 0 维）的 fp32 scale，长度 = shape[0]

用法：
    python tools/export_weights.py                          # fp32 参考版
    python tools/export_weights.py --int8 --out out/model.tcbw
    python tools/export_weights.py --int8 --qat              # 只量化 attn/ffn 线性层
"""
import argparse
import io
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEIGHTS = os.path.join(ROOT, "MiniYuanYuan", "weights", "m12l_d384_ep2_fp16.pt")
VOCAB = os.path.join(ROOT, "MiniYuanYuan", "corpus", "vocab_v2.json")
OUT_DIR = os.path.join(ROOT, "out")

# 这些张量参与 int8 量化（2D 线性层）；embed_tokens 与 lm_head 共享，必须留 fp32
def is_quantizable(name, arr):
    if arr.ndim != 2:
        return False
    if "embed_tokens" in name or "lm_head" in name:
        return False
    if "norm" in name:
        return False
    return True


def quantize_per_row(arr):
    """逐输出通道（第 0 维）对称量化，与 ref_numpy.py 完全一致。"""
    amax = np.abs(arr).max(axis=1, keepdims=True)
    s = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(arr / s), -127, 127).astype(np.int8)
    return q, s[:, 0]


def load_state(path=WEIGHTS):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {}
    for k, v in ck["model"].items():
        sd[k] = v.to(torch.float32).numpy()
    return ck["cfg"], sd


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--out", default="")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="强制 fp32（默认 int8 时也可用）")
    args = ap.parse_args(argv[1:])

    os.makedirs(OUT_DIR, exist_ok=True)
    use_int8 = args.int8 and not args.fp32
    out = args.out or os.path.join(OUT_DIR, "model_int8.tcbw" if use_int8 else "model_fp32.tcbw")

    print("读权重 %s" % os.path.basename(args.weights))
    cfg, sd = load_state(args.weights)

    tensors = []
    blobs = []
    cursor = 0
    written = {}   # 内容指纹 -> (offset, shape, dtype)，用于共享权重去重

    for name in sorted(sd, key=lambda n: (n != "model.embed_tokens.weight", n)):
        arr = sd[name]
        # tie_word_embeddings：lm_head 与 embed_tokens 是同一份权重，只存一份
        if name == "lm_head.weight" and "model.embed_tokens.weight" in written:
            off, shape, dtype = written["model.embed_tokens.weight"]
            tensors.append({"name": name, "offset": off, "shape": shape, "dtype": dtype,
                            "alias_of": "model.embed_tokens.weight"})
            continue
        if use_int8 and is_quantizable(name, arr):
            q, scale = quantize_per_row(arr)
            body = q.tobytes()
            sb = scale.astype(np.float32).tobytes()
            tensors.append({"name": name, "offset": cursor, "shape": list(q.shape),
                            "dtype": "i8", "scale_offset": cursor + len(body)})
            written[name] = (cursor, list(q.shape), "i8")
            blobs.append(body)
            blobs.append(sb)
            cursor += len(body) + len(sb)
        else:
            a = arr.astype(np.float32)
            body = a.tobytes()
            tensors.append({"name": name, "offset": cursor, "shape": list(a.shape),
                            "dtype": "f32"})
            written[name] = (cursor, list(a.shape), "f32")
            blobs.append(body)
            cursor += len(body)

    header = {
        "config": {
            "hidden_size": int(cfg["hidden_size"]),
            "num_hidden_layers": int(cfg["num_hidden_layers"]),
            "num_attention_heads": int(cfg["num_attention_heads"]),
            "num_key_value_heads": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg["head_dim"]),
            "intermediate_size": int(cfg["intermediate_size"]),
            "ffn_share_group": int(cfg["ffn_share_group"]),
            "rms_norm_eps": float(cfg["rms_norm_eps"]),
            "rope_theta": float(cfg["rope_theta"]),
            "max_position_embeddings": int(cfg["max_position_embeddings"]),
            "vocab_size": int(cfg["vocab_size"]),
        },
        "tensors": tensors,
    }
    hb = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    with open(out, "wb") as f:
        f.write(b"TCBW")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<I", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)

    size = os.path.getsize(out)
    n_i8 = sum(1 for t in tensors if t["dtype"] == "i8")
    print("导出 %s  %.2f MB  %d 个张量（int8 %d / f32 %d）"
          % (os.path.basename(out), size / 1e6, len(tensors), n_i8, len(tensors) - n_i8))

    # 同时导出词表（Java 侧最长匹配分词要用）
    with io.open(VOCAB, encoding="utf-8") as f:
        voc = json.load(f)
    vout = os.path.join(OUT_DIR, "vocab.json")
    with io.open(vout, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"tokens": voc["tokens"], "specials": voc.get("specials", {})},
                  f, ensure_ascii=False, separators=(",", ":"))
    print("导出 %s  %d 词" % (os.path.basename(vout), len(voc["tokens"])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
