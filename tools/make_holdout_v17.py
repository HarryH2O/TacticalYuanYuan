# -*- coding: utf-8 -*-
"""make_holdout_v17.py —— 生成一份**与全部语料零重叠**的留出集。

为什么需要它：
  `eval/holdout_v3_clean.jsonl` 的 77 条原句**全部**出现在
  `corpus/merged/tactical_v16_train.jsonl` 里（77/77 = 100%），
  在这上面测出的 75/77 = 97.4% 是「回归测试」成绩，不是泛化成绩。
  本脚本按 24 意图 × 槽位封闭表手写新说法，逐条与语料比对，
  凡是被语料覆盖的候选一律丢弃并报出来，最终产出一份零重叠留出集。

做法：
  1. 候选句写在 CANDIDATES 里（意图 + 期望槽位 + 若干说法）；
  2. 读 `corpus/**/*.jsonl` 收集全部 user 文本当 banned；
  3. 每个候选若命中 banned 就丢弃（同一意图下按顺序取第一个没命中的）；
  4. 输出 `eval/holdout_v17.jsonl`，并打印每个意图拿到几条。

用法：
    python tools/make_holdout_v17.py
    python tools/make_holdout_v17.py --dry-run    # 只报冲突，不写文件
"""
import argparse
import collections
import glob
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "eval", "holdout_v17.jsonl")

# (意图, 期望槽位, [候选说法...]) —— 按顺序取第一个不与语料撞车的
CANDIDATES = [
    # ---- 移动类 ----
    ("MOVE_TO", ["地点高台"], ["爬上去占了那个高台", "上到高台上面去"]),
    ("MOVE_TO", ["地点桥"], ["过桥到对岸", "走桥过去"]),
    ("MOVE_TO", ["地点路口"], ["到路口那头待着", "往路口方向走"]),
    ("MOVE_TO", ["地点房顶"], ["爬到房顶上去", "上屋顶看看"]),
    ("MOVE_TO", ["地点楼梯"], ["守着楼梯别下来", "去楼梯那儿卡住"]),
    ("MOVE_TO", ["地点拐角"], ["拐角那儿蹲着", "去拐角后面"]),
    ("MOVE_TO", ["地点开阔地"], ["别在开阔地站着，找地方躲", "穿过开阔地"]),
    ("FOLLOW", [], ["一步不离跟着我", "我走哪你跟哪"]),
    ("FOLLOW", [], ["别掉队，跟紧点"]),
    ("HOLD", [], ["就在这儿别乱跑", "守住这个位置别动"]),
    ("HOLD", ["地点门口"], ["就在门口等着，别乱走"]),
    ("REGROUP", [], ["都往我这儿靠", "散开的都回来"]),
    ("REGROUP", ["地点广场"], ["广场集合一下"]),
    ("RETREAT", [], ["打不过，往后撤", "退回来，别硬顶"]),
    ("RETREAT", ["方位后"], ["往后拉开距离"]),
    ("PUSH", [], ["往前顶，别怂", "压上去打"]),
    ("PUSH", ["方位东"], ["往东边推过去"]),
    ("FLANK", [], ["从侧面绕一圈", "别正面冲，绕过去"]),
    ("FLANK", ["方位西"], ["从西边摸过去"]),
    ("SCOUT", ["地点通道"], ["通道那头探一下"]),
    ("SCOUT", [], ["先去前面看看有没有人"]),
    # ---- 战斗类 ----
    ("COVER_ME", ["目标我"], ["帮我看着点，我换弹", "我冲的时候给我掩护"]),
    ("SUPPRESS", [], ["别让他们抬头", "给我压住那个窗口"]),
    ("SUPPRESS", ["方位北"], ["北边火力压住", "朝北打压制"]),
    ("CEASE_FIRE", [], ["别打了，停", "收枪，别开火"]),
    ("RELOAD", [], ["弹匣空了，换一个", "先换弹再打"]),
    ("SWITCH_WEAPON", ["武器狙"], ["换狙", "拿狙出来", "把大狙掏出来"]),
    ("SWITCH_WEAPON", ["武器冲锋"], ["近战换冲锋枪", "贴脸了换冲锋"]),
    ("THROW_SMOKE", [], ["扔个烟遮一下", "起烟"]),
    ("THROW_SMOKE", ["方位前"], ["前面扔烟"]),
    ("THROW_FLASH", [], ["闪光扔进去", "先闪一下再进"]),
    ("THROW_FRAG", [], ["往里面丢雷", "炸一下那个角落"]),
    ("THROW_FRAG", ["方位左"], ["左边来颗雷"]),
    ("RESCUE", ["目标队友"], ["队友倒了，去拉", "把倒的队友救起来"]),
    # ---- 报告类 ----
    ("REPORT_ENEMY", [], ["前面有人", "看见敌人了"]),
    ("REPORT_ENEMY", ["方位东北"], ["东北方向有动静"]),
    ("REPORT_STATUS", [], ["你还剩多少血", "弹药还够吗"]),
    ("REPORT_STATUS", [], ["报一下你的情况"]),
    ("REQUEST_SUPPORT", [], ["我这边顶不住了，来人", "需要支援"]),
    ("REQUEST_SUPPORT", ["地点补给点"], ["补给点那边来人"]),
    ("ACK", [], ["明白", "知道了", "收到，这就去"]),
    ("REFUSE", [], ["这个做不了", "去不了"]),
    ("CLARIFY", ["地点"], ["哪个高台", "你说的哪儿"]),
    ("CLARIFY", ["方位"], ["往哪边", "哪边啊"]),
    ("CLARIFY", ["目标"], ["打谁", "掩护哪个"]),
    ("CLARIFY", ["指令"], ["你说啥", "再说一遍"]),
    # ---- 闲聊 ----
    ("CHAT", [], ["你今天状态怎么样", "紧张吗"]),
    ("CHAT", [], ["这局打得不错啊", "辛苦了"]),
]


def load_banned():
    banned = set()
    for p in glob.glob(os.path.join(ROOT, "corpus", "**", "*.jsonl"), recursive=True):
        for ln in io.open(p, encoding="utf-8"):
            ln = ln.strip()
            if not ln:
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            for t in (o.get("turns") or []):
                if t.get("role") == "user":
                    banned.add(t["text"].strip())
    return banned


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    banned = load_banned()
    print("语料 user 文本 %d 条" % len(banned))

    rows, dropped = [], []
    for intent, slots, cands in CANDIDATES:
        pick = None
        for c in cands:
            if c in banned:
                dropped.append((intent, c))
                continue
            pick = c
            break
        if pick is None:
            print("  !! %-16s 全部候选都被语料覆盖，需补新说法" % intent)
            continue
        rows.append({"id": "H17-%03d" % (len(rows) + 1), "prompt": pick,
                     "expect_intent": intent, "expect_slots": slots})

    cnt = collections.Counter(r["expect_intent"] for r in rows)
    print("\n候选被语料覆盖丢弃 %d 条：" % len(dropped))
    for it, c in dropped:
        print("  %-16s %s" % (it, c))
    print("\n留出集 %d 条，覆盖 %d 个意图" % (len(rows), len(cnt)))
    print("  " + "  ".join("%s=%d" % (k, v) for k, v in sorted(cnt.items())))

    if args.dry_run:
        print("\n--dry-run，未写文件")
        return
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\n已写 %s" % args.out)


if __name__ == "__main__":
    main()
