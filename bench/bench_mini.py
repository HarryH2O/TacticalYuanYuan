# -*- coding: utf-8 -*-
"""MiniYuanYuan 单核 CPU 推理实测：延迟 / 内存 / 生成质量。"""
import ctypes
import io
import json
import os
import sys
import time

import torch
from ctypes import wintypes

torch.set_num_threads(1)  # 单核

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MY = os.path.join(ROOT, "MiniYuanYuan")
sys.path.insert(0, os.path.join(MY, "moxing"))
sys.path.insert(0, os.path.join(MY, "tools"))

from tokenizer import Tokenizer  # noqa: E402

OUT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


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


def rss_mb():
    """返回 (当前工作集 MB, 峰值工作集 MB)。"""
    p = _PMC()
    p.cb = ctypes.sizeof(_PMC)
    _P.GetProcessMemoryInfo(_K.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.WorkingSetSize / 2 ** 20, p.PeakWorkingSetSize / 2 ** 20


def load_single(path):
    from model_p4 import LMP4, cfg_p4
    from model_moe import LMMoE, cfg_moe
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    cls = LMMoE if cfg.get("arch_type") == "std_gqa_bicross_moe" else LMP4
    cf = cfg_moe if cls is LMMoE else cfg_p4
    m = cls(cf(**cfg))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def load_sharded(base):
    from model_p4 import LMP4, cfg_p4
    meta = json.load(open(os.path.join(base, "meta.json"), encoding="utf-8"))
    sd = {}
    for sh in meta["shards"]:
        sd.update(torch.load(os.path.join(base, sh), map_location="cpu", weights_only=True))
    m = LMP4(cfg_p4(**meta["cfg"]))
    m.load_state_dict(sd)
    m.eval()
    return m, meta


@torch.inference_mode()
def gen(model, tk, query, max_new=32, ctx=None, rep=1.08):
    p = "<bos>"
    if ctx:
        p += "<user>%s<sep>" % ctx
    p += "<user>%s<sep><assistant>" % query
    ids = torch.tensor([tk.encode(p)])
    out = model.generate(ids, max_new_tokens=max_new, temperature=0.0, do_sample=False,
                         eos_token_id=[tk.eos_id, tk.sep_id], repetition_penalty=rep,
                         no_repeat_ngram_size=4, context_len=ids.shape[1])
    new = out["new_tokens"] if isinstance(out, dict) else out[0][ids.shape[1]:]
    return tk.decode(new, skip_special_tokens=True).strip(), ids.shape[1], len(new)


def bench(model, tk, tag, n_tok=32):
    base = rss_mb()
    # warmup
    gen(model, tk, "你好", max_new=4)
    log("[%s] RSS 基线 %.0f MB (峰值 %.0f MB)" % (tag, base[0], base[1]))

    # 预填充延迟（不同提示长度）
    for q, name in [("你好", "短问"), ("你好，你是谁？", "常问"),
                    ("对面在B点架枪，我们该走哪条路？", "战术问")]:
        p = "<bos><user>%s<sep><assistant>" % q
        ids = torch.tensor([tk.encode(p)])
        t = time.time()
        with torch.inference_mode():
            model.generate(ids, max_new_tokens=1, do_sample=False, context_len=ids.shape[1])
        log("[%s] prefill %s (%d tok) %.1f ms" % (tag, name, ids.shape[1], (time.time() - t) * 1000))

    # 逐 token 延迟
    p = "<bos><user>%s<sep><assistant>" % "对面在B点架枪，我们该走哪条路？"
    ids = torch.tensor([tk.encode(p)])
    with torch.inference_mode():
        model.generate(ids, max_new_tokens=1, do_sample=False, context_len=ids.shape[1])  # warm
        t = time.time()
        out = model.generate(ids, max_new_tokens=n_tok, temperature=0.0, do_sample=False,
                             eos_token_id=[tk.eos_id, tk.sep_id], repetition_penalty=1.08,
                             no_repeat_ngram_size=4, context_len=ids.shape[1])
        dt = time.time() - t
    new = out["new_tokens"] if isinstance(out, dict) else out[0][ids.shape[1]:]
    log("[%s] 生成 %d tok 用时 %.0f ms -> %.2f ms/tok" % (tag, len(new), dt * 1000, dt / max(len(new), 1) * 1000))
    log("[%s] 生成后 RSS %.0f MB / 峰值 %.0f MB" % (tag, rss_mb()[0], rss_mb()[1]))
    return base


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tk = Tokenizer(os.path.join(MY, "corpus", "vocab_v2.json"))
    log("词表 %d" % len(tk))
    log("torch %s threads=%d" % (torch.__version__, torch.get_num_threads()))
    log("进程启动 RSS %.0f MB" % rss_mb()[0])

    model, ck = load_single(os.path.join(MY, "weights", "m12l_d384_ep2_fp16.pt"))
    log("=== 19.71M 加载后 RSS %.0f MB / 峰值 %.0f MB ===" % (rss_mb()[0], rss_mb()[1]))
    bench(model, tk, "19.7M")

    log("\n--- 对话质量抽样（19.7M）---")
    for q in ["你好，你是谁？", "对面在B点架枪，我们该走哪条路？", "掩护我，我血量不多了",
              "收到，跟我走", "敌人在哪？", "你先别开枪"]:
        r, _, n = gen(model, tk, q, max_new=40)
        log("Q: %s\nA: %s   (%d tok)" % (q, r, n))

    log("\n--- 战术语境（带 context）---")
    r, _, n = gen(model, tk, "我们该走哪条路？", max_new=40,
                  ctx="队友A：对面在B点架枪。队友B：我血量只剩一格。")
    log("A: %s (%d tok)" % (r, n))

    with io.open(os.path.join(ROOT, "out", "bench_result.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))


if __name__ == "__main__":
    main()
