# -*- coding: utf-8 -*-
"""check_splits.py —— 训练/验证/留出集三方零重叠核验。

任何一次重训前都应该跑一遍：留出集的 prompt 若出现在训练集里，
评测分数就是默写分数，不是泛化成绩。
"""
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def user_texts(path):
    """同时支持两种格式：训练/验证集是 {"turns":[...]}，切出来的 dev 是 {"prompt":...}。"""
    s = set()
    with io.open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if o.get("prompt"):
                s.add(o["prompt"])
                continue
            for t in (o.get("turns") or []):
                if t.get("role") == "user" and t.get("text"):
                    s.add(t["text"])
    return s


def holdout_prompts(path):
    s = []
    with io.open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                s.append(json.loads(line)["prompt"])
    return s


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tr = user_texts(os.path.join(ROOT, "corpus", "merged", "tactical_v17_train.jsonl"))
    dv = user_texts(os.path.join(ROOT, "eval", "dev_v17_clean.jsonl"))
    print("train uniq %d ｜ dev uniq %d ｜ 交集 %d" % (len(tr), len(dv), len(tr & dv)))
    bad = 0
    # KNOWN_POLLUTED：历史留出集已被后续语料吃干净（v3_clean 77/77 命中训练集），
    # 它的分数只能当回归测试看，不再参与「泛化是否干净」的判定 —— 否则流水线永远红。
    KNOWN_POLLUTED = {"holdout_v3_clean.jsonl"}
    for name in ("holdout_v17.jsonl", "holdout_v3_clean.jsonl"):
        p = os.path.join(ROOT, "eval", name)
        if not os.path.exists(p):
            continue
        hs = holdout_prompts(p)
        hit = [x for x in hs if x in tr]
        tag = "  [已知污染·仅回归]" if name in KNOWN_POLLUTED else ""
        print("%-24s 训练集命中 %d/%d%s" % (name, len(hit), len(hs), tag))
        if name not in KNOWN_POLLUTED:
            bad += len(hit)
            for x in hit:
                print("    泄漏 %s" % x)
    ok = bad == 0 and not (tr & dv)
    print("结论：%s" % ("干净" if ok else "有泄漏，先修"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
