"""多轮会话一致性检查：用与 Java ChatSession 完全相同的拼法跑 Python 侧。

目的：把「模型本身不会多轮」和「Java 拼串与训练不一致」区分开。
"""
import io
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "MiniYuanYuan", "tools"))
sys.path.insert(0, os.path.join(ROOT, "MiniYuanYuan", "moxing"))

from model_p4 import LMP4, cfg_p4  # noqa: E402
from tokenizer import Tokenizer    # noqa: E402

SCRIPT = [
    "东北那边几个人",
    "多远",
    "打他们",
    "我血不多了，掩护我",
    "先退一下",
    "退到哪",
    "路口集合",
    "谁还有烟",
    "门口扔个烟",
    "跟我上",
]


def assistant_segment(reply, intent, slots):
    s = (reply or "").strip() + "<sep><cmd>" + (intent or "CHAT")
    for x in slots or []:
        s += " " + x
    return s


def load(weights):
    vd = json.load(io.open(os.path.join(ROOT, "MiniYuanYuan", "corpus", "vocab_v2.json"),
                           encoding="utf-8"))
    raw = json.load(io.open(os.path.join(ROOT, "MiniYuanYuan/configs",
                                         "m12l_d384_stdgqa_kv2_bicrossgate1152_share2_w1088.json"),
                            encoding="utf-8"))
    raw.pop("_说明", None)
    raw["vocab_size"] = vd["total"]
    raw["eos_token_id"] = 3
    raw["attn_backend"] = "math"
    raw["grad_checkpoint"] = False
    cfg = cfg_p4(**raw)
    model = LMP4(cfg)
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.eval()
    return model, Tokenizer(vd)


def main():
    torch.set_num_threads(1)
    model, tk = load(os.path.join(ROOT, "runs/sft_v3/best.pt"))

    turns = []
    for i, p in enumerate(SCRIPT):
        body = "[血55 弹20] " + p
        s = "<bos>"
        for u, a in turns:
            s += "<user>" + u + "<sep><assistant>" + a + "<sep>"
        s += "<user>" + body + "<sep><assistant>"
        ids = torch.tensor([tk.encode(s)], dtype=torch.long)
        with torch.no_grad():
            r = model.generate(ids, max_new_tokens=48, temperature=1.0, top_p=1.0, top_k=0,
                               eos_token_id=[tk.eos_id], do_sample=False,
                               repetition_penalty=1.1, no_repeat_ngram_size=3,
                               context_len=ids.shape[1])
        text = tk.decode([int(x) for x in r["new_tokens"]],
                         skip_special_tokens=False).split("<eos>")[0]
        print("%2d hist=%d %-12s -> %s" % (i + 1, len(turns), p, text))
        head, _, tail = text.partition("<cmd>")
        toks = tail.replace("<sep>", " ").split()
        intent = toks[0] if toks else "CHAT"
        slots = toks[1:]
        turns.append((body, assistant_segment(head.replace("<sep>", "").strip(), intent, slots)))
        if len(turns) > 10:
            turns.pop(0)


if __name__ == "__main__":
    main()
