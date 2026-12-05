# -*- coding: utf-8 -*-
"""build_replay.py —— 从基座自己的语料里抽「回放集」，防止 SFT 灾难性遗忘。

为什么需要：
  sft_v3 只喂了 100% 战术语料（14672 轮全部带 <cmd>、正文中位 4 字），
  模型为降 loss 把输出分布整体压到「2-4 字 + 指令」，基座原本的长句生成能力
  被梯度冲掉 —— 这就是「战术模型连基本交流都做不到」的根因。

  回放（replay）是防遗忘的标准手段：把预训练/基座数据按一定比例混进 SFT，
  让模型在学新任务的同时持续见到旧分布，loss 梯度不会把旧能力冲垮。

数据源：`MiniYuanYuan/corpus/samples/*.jsonl`（2500 条抽样，格式与 TCB 完全兼容：
  `<user>…<sep><assistant>…<sep>`，assistant 不带 <eos>，由 encode_row 补）。

挑选策略：
  · 只要**闲聊/自我认知/日常/常识**类，不要长资料问答、不要数学、不要故事写作
    —— 我们只想保住「能正常说话」的能力，不需要保住「能写长文」。
  · 按文件加权：闲聊类权重高，常识类中等，其他低。

用法：
    python tools/build_replay.py                       # 默认 1500 条
    python tools/build_replay.py --target 2000 --out corpus/seed/R_replay.jsonl
"""
import argparse
import glob
import io
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAMPLES = os.path.join(ROOT, "MiniYuanYuan", "corpus", "samples")

# 文件名关键词 -> 权重（0 = 不要）
# 目标：保住「日常说话」的能力，不追求保住长文写作/数学/资料检索。
PICK = [
    ("日常寒暄与闲聊", 3.0),
    ("日常对话与情绪", 3.0),
    ("自我介绍", 2.0),
    ("自我认知与边界", 2.0),
    ("常识性一问一答", 1.5),
    ("常识问答", 1.5),
    ("生活常识与概念", 1.5),
    ("基础世界与动作", 1.0),
    ("形容与颜色性状", 0.8),
    ("社会人文与角色", 0.8),
    ("人物", 0.5),
]


def pick_weight(name):
    for key, w in PICK:
        if key in name:
            return w
    return 0.0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "corpus", "seed", "R_replay.jsonl"))
    ap.add_argument("--target", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--min-len", type=int, default=6, help="assistant 正文最少字数")
    ap.add_argument("--max-len", type=int, default=60, help="assistant 正文最多字数")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    pool = []  # (weight, row)
    skipped = {}
    for path in sorted(glob.glob(os.path.join(SAMPLES, "*.jsonl"))):
        name = os.path.basename(path)
        w = pick_weight(name)
        if w <= 0:
            skipped[name] = "不选"
            continue
        n_ok = 0
        for line in io.open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            turns = o.get("turns") or []
            if len(turns) < 2:
                continue
            # 只保留 user->assistant 严格交替、且以 assistant 结尾的完整样本
            ok = True
            for i, t in enumerate(turns):
                want = "user" if i % 2 == 0 else "assistant"
                if t.get("role") != want:
                    ok = False
                    break
                txt = t.get("text") or ""
                if not txt.strip():
                    ok = False
                    break
                # 回放集里不能混进任何 TCB 标记，否则会教模型输出指令
                if "<" in txt or ">" in txt:
                    ok = False
                    break
            if not ok or turns[-1].get("role") != "assistant":
                continue
            # 长度过滤：太短学不到句子结构，太长浪费上下文预算
            alen = len(turns[-1]["text"])
            if alen < args.min_len or alen > args.max_len:
                continue
            pool.append((w, o))
            n_ok += 1
        skipped[name] = "取 %d 条" % n_ok

    if not pool:
        raise SystemExit("回放池为空，检查 --min-len/--max-len")

    # 按权重放大后随机取 target 条（有放回采样，允许重复但去重后尽量不重）
    expanded = []
    for w, o in pool:
        expanded.extend([o] * max(1, int(round(w))))
    rng.shuffle(expanded)

    seen = set()
    picked = []
    for o in expanded:
        key = json.dumps(o, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        picked.append(o)
        if len(picked) >= args.target:
            break
    # 不够就继续从 pool 里补（允许重复样本，但换个 id）
    i = 0
    while len(picked) < args.target and pool:
        picked.append(pool[i % len(pool)][1])
        i += 1

    rng.shuffle(picked)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for i, o in enumerate(picked):
            row = {
                "id": "SEED-RPLY-%06d" % (i + 1),
                "turns": [{"role": t["role"], "text": t["text"]} for t in o["turns"]],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 统计
    alens = sorted(len(p["turns"][-1]["text"]) for p in picked)
    ulens = sorted(len(p["turns"][0]["text"]) for p in picked)
    nturns = sorted(len(p["turns"]) for p in picked)
    n = len(picked)
    print("回放集：%d 条 -> %s" % (n, args.out))
    print("  来源池 %d 条（去重后取样）" % len(pool))
    print("  assistant 正文长度：min %d ｜ p50 %d ｜ p90 %d ｜ max %d"
          % (alens[0], alens[n // 2], alens[int(n * 0.9)], alens[-1]))
    print("  user 长度：min %d ｜ p50 %d ｜ max %d" % (ulens[0], ulens[n // 2], ulens[-1]))
    print("  轮数分布：min %d ｜ p50 %d ｜ max %d" % (nturns[0], nturns[n // 2], nturns[-1]))
    short = sum(1 for x in alens if x <= 9)
    print("  正文 <=9 字占比：%.1f%%（越低越好，回放的作用是拉长分布）" % (100.0 * short / n))
    print()
    print("各文件取样情况：")
    for k in sorted(skipped):
        print("  %-45s %s" % (k, skipped[k]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
