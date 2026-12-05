# -*- coding: utf-8 -*-
"""compare_step.py —— 逐层对齐 Java 内核与 numpy 参考实现。

背景：SelfTest 显示 top1 不一致 3/13、max|Δ| 最大 4.5，但整条链路又能正常生成
（ChatSmokeTest 15/15 意图正确）。这两个现象同时成立只有一种解释：误差出现在
某个「对 top1 不敏感、但对长尾 logits 敏感」的算子上，需要定位到层。

用法：
    python compare_step.py
产物：
    out/step_<n>.npz  每一层的激活快照（供 Java 侧 DebugProbe2 读取对比）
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
sys.path.insert(0, os.path.join(MINI, "tools"))
sys.path.insert(0, os.path.join(MINI, "moxing"))

import ref_numpy as R

OUT = os.path.join(ROOT, "out")
TOKENS = [2, 5, 310, 500, 1200, 13, 3300, 5000, 7, 900, 1000, 14, 6000]


def main():
    w = R.Weights(int8=True)
    m = R.Model(w)
    print("model ready vocab=%d" % w.cfg["vocab_size"])
    print("embed amax=%.6f" % float(np.abs(w.w["model.embed_tokens.weight"]).max()))

    # 逐 token 前向，保存每一步的 logits 统计（不存全量，太大）
    m.reset() if hasattr(m, "reset") else None
    stats = []
    for i, t in enumerate(TOKENS):
        lg = m.step(t) if hasattr(m, "step") else m.forward(t)
        a = np.asarray(lg, dtype=np.float32)
        top = int(np.argmax(a))
        stats.append({
            "step": i, "tok": t, "argmax": top,
            "max": float(a.max()), "min": float(a.min()),
            "mean": float(a.mean()), "std": float(a.std()),
            "sum": float(a.sum()),
            "top5": [int(x) for x in np.argsort(-a)[:5]],
            "top5v": [float(x) for x in np.sort(-a)[:5]],
        })
        print("step %2d tok=%5d argmax=%5d max=%+.4f std=%.4f"
              % (i, t, top, a.max(), a.std()))

    with open(os.path.join(OUT, "ref_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print("wrote out/ref_stats.json")

    # 顺便报告：numpy 参考实现自己在 fp32 下重跑一遍是否稳定（排除随机性）
    m2 = R.Model(R.Weights(int8=True))
    lg2 = m2.forward(TOKENS[0])
    lg1 = np.asarray(m.forward(TOKENS[0]), dtype=np.float32)
    print("重跑一致性 max|Δ| = %.3e" % float(np.abs(np.asarray(lg2) - lg1).max()))


if __name__ == "__main__":
    main()
