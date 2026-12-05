"""用 numpy 参考实现导出 logits，供 Java 内核做数值对齐。

用法：
    python dump_ref_logits.py
产物：
    out/ref_logits.bin   小端 float32，逐 token 前向后的最后一维 logits
    out/ref_logits.json  元信息（tokens / shape / 每步 argmax）
"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import ref_numpy as R

TOKENS = [2, 5, 310, 500, 1200, 13, 3300, 5000, 7, 900, 1000, 14, 6000]
# 精度可切换：对齐 Java fp32 内核时用 fp32，对齐 int8 内核时用 int8。
# 混着比没有意义 —— 量化噪声本身就在 1e-1 量级，会掩盖真正的实现错误。
INT8 = os.environ.get("TCBC_INT8", "1") != "0"
OUT_BIN = ROOT / "out" / ("ref_logits_fp32.bin" if not INT8 else "ref_logits.bin")
OUT_JSON = ROOT / "out" / ("ref_logits_fp32.json" if not INT8 else "ref_logits.json")


def main():
    w = R.Weights(int8=INT8)
    m = R.Model(w)
    print(f"model ready, vocab={w.cfg['vocab_size']} int8={INT8}")

    steps = []
    for i, tok in enumerate(TOKENS):
        # 参考实现是无状态的：每次把「到当前为止的整串」重算一遍，
        # 与 Java 侧增量 KV cache 的第 i 步等价（都是 pos=i 的下一 token 分布）。
        logits = m.forward(TOKENS[: i + 1])
        arr = np.asarray(logits, dtype=np.float32).reshape(-1)
        steps.append(arr)
        print(f"  step {i:2d} tok={tok:5d} argmax={int(arr.argmax()):5d} "
              f"max={float(arr.max()):+.4f} min={float(arr.min()):+.4f}")

    mat = np.stack(steps)
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_BIN, "wb") as f:
        f.write(mat.astype("<f4").tobytes())

    meta = {
        "tokens": TOKENS,
        "shape": list(mat.shape),
        "argmax": [int(r.argmax()) for r in mat],
        "max": [float(r.max()) for r in mat],
        "min": [float(r.min()) for r in mat],
    }
    OUT_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT_BIN} ({OUT_BIN.stat().st_size} bytes)")
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
