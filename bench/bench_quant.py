# -*- coding: utf-8 -*-
"""int8 动态量化 / 半精度 / 单线程 对比实测。"""
import ctypes
import json
import os
import sys
import time
from ctypes import wintypes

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
    return p.WorkingSetSize / 2 ** 20, p.PeakWorkingSetSize / 2 ** 20


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = LMP4(cfg_p4(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


@torch.inference_mode()
def run(model, tk, q, n=32):
    p = "<bos><user>%s<sep><assistant>" % q
    ids = torch.tensor([tk.encode(p)])
    t = time.time()
    out = model.generate(ids, max_new_tokens=n, temperature=0.0, do_sample=False,
                         eos_token_id=[tk.eos_id, tk.sep_id], repetition_penalty=1.08,
                         no_repeat_ngram_size=4, context_len=ids.shape[1])
    dt = time.time() - t
    new = out["new_tokens"] if isinstance(out, dict) else out[0][ids.shape[1]:]
    return dt, len(new), tk.decode(new, skip_special_tokens=True).strip()


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tk = Tokenizer(os.path.join(MY, "corpus", "vocab_v2.json"))
    path = os.path.join(MY, "weights", "m12l_d384_ep2_fp16.pt")

    print("=== fp32 (反量化) ===")
    m, ck = load(path)
    m = m.float()
    run(m, tk, "你好", 4)
    print("RSS %.0f MB" % rss()[0])
    dt, n, txt = run(m, tk, "对面在B点架枪，我们该走哪条路？", 32)
    print("fp32  %.2f ms/tok (%d tok)" % (dt / n * 1000, n))
    del m

    print("\n=== fp16 ===")
    m, ck = load(path)
    m = m.half()
    run(m, tk, "你好", 4)
    print("RSS %.0f MB" % rss()[0])
    dt, n, txt = run(m, tk, "对面在B点架枪，我们该走哪条路？", 32)
    print("fp16  %.2f ms/tok (%d tok)" % (dt / n * 1000, n))
    del m

    print("\n=== int8 动态量化 ===")
    m, ck = load(path)
    try:
        q = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        q.eval()
        run(q, tk, "你好", 4)
        print("RSS %.0f MB" % rss()[0])
        dt, n, txt = run(q, tk, "对面在B点架枪，我们该走哪条路？", 32)
        print("int8  %.2f ms/tok (%d tok)" % (dt / n * 1000, n))
        print("回复:", txt)
        sz = sum(t.numel() * t.element_size() for t in q.state_dict().values())
        print("int8 权重体积 %.1f MB" % (sz / 2 ** 20))
    except Exception as e:
        print("int8 失败:", type(e).__name__, e)


if __name__ == "__main__":
    main()
