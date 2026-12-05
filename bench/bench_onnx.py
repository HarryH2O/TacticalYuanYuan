# -*- coding: utf-8 -*-
"""ONNX 导出 + int8 量化 + 单核延迟/内存实测。"""
import ctypes
import json
import os
import sys
import time
from ctypes import wintypes

import numpy as np
import torch

torch.set_num_threads(1)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MY = os.path.join(ROOT, "MiniYuanYuan")
sys.path.insert(0, os.path.join(MY, "moxing"))
sys.path.insert(0, os.path.join(MY, "tools"))
from tokenizer import Tokenizer  # noqa: E402
from model_p4 import LMP4, cfg_p4  # noqa: E402


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


_K = ctypes.WinDLL("kernel32", use_last_error=True)
_P = ctypes.WinDLL("psapi", use_last_error=True)
_K.GetCurrentProcess.restype = wintypes.HANDLE
_P.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
_P.GetProcessMemoryInfo.restype = wintypes.BOOL


def rss():
    p = _PMC()
    p.cb = ctypes.sizeof(_PMC)
    _P.GetProcessMemoryInfo(_K.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.WorkingSetSize / 2 ** 20


class Wrap(torch.nn.Module):
    """只导出单步前向（带 KV cache），供 ONNX 使用。

    KV 布局沿用 Arena：每层 (xk, xv) 都是 [B, T, KVH, HD]；
    堆叠后 past_k/past_v = [L, B, T, KVH, HD]。
    """

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, past_k, past_v):
        n = past_k.shape[0]
        pkv = [(past_k[i], past_v[i]) for i in range(n)]
        out = self.m(input_ids, past_key_values=pkv, use_cache=True)
        present = out["past_key_values"]
        return (out["logits"][:, -1, :],
                *[p[0] for p in present], *[p[1] for p in present])


def _rms_norm_patch(x, shape, weight=None, eps=None):
    """ONNX 没有 rms_norm 算子，换成等价手写式（opset 17 可导出）。"""
    d = shape[-1]
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + (eps if eps is not None else 1e-6))
    if weight is not None:
        y = y * weight.to(y.dtype)
    return y


torch.nn.functional.rms_norm = _rms_norm_patch


def _sdpa_patch(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                enable_gqa=False, **kw):
    """ONNX 导出用：手写 SDPA（支持 GQA 与 causal）。"""
    import torch.nn.functional as F

    if enable_gqa and k.shape[1] != q.shape[1]:
        n_rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
    s = scale if scale is not None else (q.shape[-1] ** -0.5)
    att = torch.matmul(q, k.transpose(-2, -1)) * s
    if is_causal and attn_mask is None:
        n = q.shape[-2]
        m = k.shape[-2]
        mask = torch.ones(n, m, dtype=torch.bool, device=q.device).tril(diagonal=m - n)
        att = att.masked_fill(~mask, torch.finfo(att.dtype).min)
    if attn_mask is not None:
        att = att + attn_mask
    att = torch.softmax(att, dim=-1)
    return torch.matmul(att, v)


F_sdpa_orig = torch.nn.functional.scaled_dot_product_attention
torch.nn.functional.scaled_dot_product_attention = _sdpa_patch


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = LMP4(cfg_p4(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck["cfg"]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tk = Tokenizer(os.path.join(MY, "corpus", "vocab_v2.json"))
    m, cfg = load(os.path.join(MY, "weights", "m12l_d384_ep2_fp16.pt"))
    print("参数量 %.2f M" % (sum(p.numel() for p in m.parameters()) / 1e6))

    L = cfg["num_hidden_layers"]
    kvh = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    w = Wrap(m).eval()

    ids = torch.tensor([[tk.bos_id, tk.user_id] + tk.encode("你好") + [tk.sep_id]])
    pk = torch.zeros(L, 1, 0, kvh, hd)
    pv = torch.zeros(L, 1, 0, kvh, hd)
    out = os.path.join(ROOT, "out", "_tmp", "mini.onnx")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    names = ["logits"] + ["pk_%d" % i for i in range(L)] + ["pv_%d" % i for i in range(L)]
    torch.onnx.export(w, (ids, pk, pv), out, input_names=["ids", "pk", "pv"],
                      output_names=names, opset_version=23, dynamo=False,
                      dynamic_axes={"ids": {1: "t"}})
    print("onnx 导出 %.1f MB" % (os.path.getsize(out) / 2 ** 20))

    from onnxruntime.quantization import quantize_dynamic, QuantType
    qout = os.path.join(ROOT, "out", "_tmp", "mini_int8.onnx")
    quantize_dynamic(out, qout, weight_type=QuantType.QInt8)
    print("int8 onnx %.1f MB" % (os.path.getsize(qout) / 2 ** 20))

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(qout, so, providers=["CPUExecutionProvider"])
    print("onnxruntime %s 加载后 RSS %.0f MB" % (ort.__version__, rss()))

    # 逐 token 解码
    prompt = "<bos><user>%s<sep><assistant>" % "对面在B点架枪，我们该走哪条路？"
    toks = tk.encode(prompt)
    pk = np.zeros((L, 1, 0, kvh, hd), dtype=np.float32)
    pv = np.zeros((L, 1, 0, kvh, hd), dtype=np.float32)
    feed = {"ids": np.array([toks], dtype=np.int64), "pk": pk, "pv": pv}
    t = time.time()
    res = sess.run(None, feed)
    prefill_ms = (time.time() - t) * 1000
    print("prefill %d tok: %.1f ms" % (len(toks), prefill_ms))

    nxt = int(np.argmax(res[0][0]))
    pks = res[1:1 + L]
    pvs = res[1 + L:]
    out_ids = []
    lat = []
    for _ in range(24):
        feed = {"ids": np.array([[nxt]], dtype=np.int64),
                "pk": np.stack(pks), "pv": np.stack(pvs)}
        t = time.time()
        res = sess.run(None, feed)
        lat.append((time.time() - t) * 1000)
        nxt = int(np.argmax(res[0][0]))
        pks, pvs = res[1:1 + L], res[1 + L:]
        if nxt in (tk.eos_id, tk.sep_id):
            break
        out_ids.append(nxt)
    lat.sort()
    print("逐 token: 中位 %.2f ms  p90 %.2f ms  均值 %.2f ms  (n=%d)" %
          (lat[len(lat) // 2], lat[int(len(lat) * 0.9)], sum(lat) / len(lat), len(lat)))
    print("总耗时 %.0f ms（首 token %.1f + %d tok 解码）" %
          (prefill_ms + sum(lat), prefill_ms, len(lat)))
    print("峰值 RSS %.0f MB" % rss())
    print("回复:", tk.decode(out_ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()
