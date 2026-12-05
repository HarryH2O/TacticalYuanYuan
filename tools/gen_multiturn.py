# -*- coding: utf-8 -*-
"""gen_multiturn.py —— 生成多轮会话语料（v3 新增）。

为什么要多轮：
  v2 全部是单轮（turns 长度恒为 2），模型没见过"带着上文继续聊"的形态，
  一旦接上真实对话历史就会退化。目标形态是"一次会话内 10 轮对话"，
  按单轮平均 29.5 token 算，10 轮 ≈ 300 token，远低于 max_len 1088。

生成的会话结构：
  1. 开场：玩家下一条明确指令（MOVE_TO / SCOUT / HOLD / SUPPRESS …）
  2. 中段：4–10 轮，混合「状态汇报 / 情报询问 / 换武器 / 投掷物 / 求救 / 掩护 / 打断改令」
  3. 收尾：玩家给一条终止性指令（RETREAT / CEASE_FIRE / REGROUP），Bot 服从

每条会话的 assistant 轮**不带 `<eos>`**（encode_row 会在整条样本末尾补一个）。
assemble 阶段会统一加 `<sep><cmd>…`。

用法：
    python tools/gen_multiturn.py --n 1200 --out corpus/seed/M_multiturn.jsonl
"""
import argparse
import io
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

LANDMARKS = ["高台", "低地", "楼梯", "门口", "房顶", "洞口", "隧道", "桥", "路口",
             "广场", "箱子", "墙后", "拐角", "通道", "开阔地", "出生点", "撤离点", "补给点"]
DIRECTIONS = ["东", "南", "西", "北", "东北", "东南", "西北", "西南", "前", "后", "左", "右"]
WEAPONS = ["步枪", "狙", "冲锋", "手枪"]
COUNTS = ["一", "两", "三", "多"]
DISTANCES = ["近", "中", "远"]

BLOOD = [5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 22, 25, 28, 30, 35, 42, 50, 60, 75, 88, 91]
AMMO = [0, 1, 2, 3, 5, 8, 10, 15, 20, 25, 30]

# ---------------- 每一类轮次的 (user 说法池, reply 池, intent, 槽位构造) ----------------

def L(x):
    return "地点" + x


def D(x):
    return "方位" + x


def W(x):
    return "武器" + x


MOVE_T = ["去{l}", "到{l}去", "{l}那边看看", "上{l}", "往{l}走", "去{l}待着打",
          "{l}占一下", "跑{l}去", "摸到{l}", "{l}那边架一下"]
MOVE_R = ["去了", "我过去", "上{l}了", "到了", "我往{l}走", "这就去{l}", "我去{l}",
          "往{l}去了", "我上{l}", "在路上了"]

SCOUT_T = ["去看看", "探一下", "你摸过去", "过去瞅一眼", "看看那边", "去探探",
           "{l}那边探一下", "过去查一下", "你去看", "瞄一眼"]
SCOUT_R = ["我去看", "我摸过去", "探一下", "我去探", "看一眼", "我过去瞅",
           "我去查", "探探", "我摸一下", "去看一眼"]

HOLD_T = ["在这守着", "原地待着", "别动", "守这", "{l}守着", "蹲这别走",
          "待着别动", "看着这", "{l}待着", "原地不动"]
HOLD_R = ["守着", "我蹲这", "不动", "我待着", "守住了", "原地待着", "我蹲着",
          "守着这", "我不动", "待这了"]

SUPPRESS_T = ["压住{d}", "{d}边压着", "打{d}边", "盯住{d}", "别让{d}边抬头",
              "{d}边给我压住", "封{d}边", "{d}边打一下", "压{d}边别停", "{d}边盯着"]
SUPPRESS_R = ["我压着", "盯着呢", "我盯着", "压着呢", "我压这边", "打呢",
              "我盯着打", "压住了", "盯死了", "我看着"]

REPORT_ENEMY_T = ["几个人", "哪边有人", "对面几个", "人多不多", "离多远",
                  "{l}有人吗", "还有几个", "{d}边有吗", "敌人多少", "几个啊"]
REPORT_ENEMY_R = ["{d}边{c}个，{dist}", "{d}面{c}个，挺{dist}", "{c}个在{d}，{dist}",
                  "{d}角{c}个，{dist}", "{c}个，{d}边，{dist}", "{d}那边{c}个，{dist}",
                  "{c}个在{d}边，{dist}", "{d}边有{c}个，{dist}"]

RELOAD_T = ["换弹", "弹不够了", "你换下弹", "没子弹了换弹", "补个弹", "换弹先",
            "弹匣空了", "先换弹", "换弹再上", "弹打完了吧"]
RELOAD_R = ["换弹", "换好了", "等下换弹", "在换", "换着呢", "马上好", "弹满了",
            "换完了", "我换", "这就换"]

SWITCH_T = ["换个{w}", "切{w}", "换成{w}", "拿{w}来", "用{w}", "上{w}",
            "切到{w}", "给我{w}", "{w}拿出来", "切成{w}"]
SWITCH_R = ["换了", "拿好了", "切了", "用上了", "换好枪了", "换枪了",
            "拿出来了", "切好了", "换上了", "用这把"]

THROW_SMOKE_T = ["扔烟", "{d}边扔烟", "{l}扔个烟", "封烟", "给个烟", "烟扔{d}",
                 "扔个烟挡一下", "{l}那边封烟", "烟封{d}", "来根烟"]
THROW_SMOKE_R = ["扔了", "封上了", "烟给了", "扔过去了", "来烟了", "烟到位",
                 "丢了", "封好了", "过去了", "烟封住了"]

THROW_FLASH_T = ["扔闪", "{d}边扔闪", "{l}扔个闪", "给个闪", "闪扔{d}",
                 "扔个闪冲", "{l}那边闪一下", "闪一下{d}", "来个闪", "先闪再上"]
THROW_FLASH_R = ["闪了", "扔闪了", "闪过去了", "白了", "丢过去了", "闪到位",
                 "扔了", "丢闪了", "闪扔了", "闪好了"]

THROW_FRAG_T = ["扔雷", "{d}边扔雷", "{l}扔个雷", "给个雷", "雷扔{d}",
                "扔个雷炸他", "{l}那边炸一下", "炸一下{d}", "来颗雷", "丢个雷"]
THROW_FRAG_R = ["扔了", "雷过去了", "炸了", "丢出去了", "雷到位", "扔出去了",
                "轰", "雷丢了", "过去炸了", "扔雷了"]

COVER_T = ["掩护我", "挡一下", "帮我挡", "顶着我", "护着我", "压着点",
           "掩护我上", "挡住", "你挡着", "给我掩护"]
COVER_R = ["躲我后面", "我压着", "我给你挡着", "行，我挡着", "我挡前面", "靠我",
           "我顶着", "我来", "掩护你", "我护着你"]

RESCUE_T = ["救我", "拉我起来", "过来拉我", "我倒了", "快救我", "扶我一下",
            "过来扶我", "我趴了救一下", "来拉我", "赶紧过来救"]
RESCUE_R = ["来了", "我拉你", "救人", "我过去", "别动我来", "扶你起来",
            "拉你一把", "马上到", "我救你", "撑住"]

REGROUP_T = ["都过来", "集合", "往我这靠", "都回来", "别散着", "来我这边",
             "都往这边走", "先聚一下", "大家靠拢", "到我这来"]
REGROUP_R = ["来了", "我过来", "集合了", "到了", "我靠过去", "往你那走",
             "我过去", "凑一起了", "过来了", "我这就来"]

RETREAT_T = ["撤", "往后退", "别打了退", "先撤", "往回走", "血太低了退",
             "别硬顶", "退到后面", "快撤", "都往后退"]
RETREAT_R = ["撤了", "我退", "往后走", "退了", "先撤", "我回去了",
             "往回撤", "我往后", "退回去了", "撤到后面"]

CEASE_FIRE_T = ["停火", "别开枪了", "停手", "收枪", "先别开火", "别打了",
                "停一下", "别射了", "枪放下", "停火再说"]
CEASE_FIRE_R = ["停了", "收枪", "不打了", "停手", "停火了", "收到，停",
                "停住了", "不开了", "收了", "停火"]

REPORT_STATUS_T = ["报个状态", "你血多少", "还有多少弹", "你怎么样", "状态报一下",
                   "血够吗", "弹还剩多少", "你还能打吗", "自己什么情况", "报一下"]
REPORT_STATUS_R = ["血{b}，弹{a}", "血{b} 弹{a}", "血{b}，弹{a}，还行",
                   "血{b}，弹{a}，能打", "血{b}，弹{a}，够用", "血{b}弹{a}",
                   "血{b}，弹{a}，稳", "血{b}，弹{a}，没问题"]

FLANK_T = ["绕一下", "从旁边过去", "你绕后面", "走侧边", "别正面进",
           "从旁边摸", "绕过去打", "走边上", "绕后", "从侧面进"]
FLANK_R = ["我绕", "从侧面走", "绕过去了", "我走边上", "从后面摸", "绕后了",
           "我从旁边", "走侧边了", "我绕一圈", "从边上来"]

REQUEST_SUPPORT_T = ["来人帮我", "支援一下", "这边顶不住", "过来帮我打", "叫个人来",
                     "我这边压力大", "多来个人", "支援我", "帮个忙过来", "我这边缺人"]
REQUEST_SUPPORT_R = ["来了", "我过去", "马上到", "我支援", "这就来", "我过来帮",
                     "等我一下", "在路上", "我过去顶", "到门口了"]

FOLLOW_T = ["跟着我", "跟紧点", "你跟着我走", "别掉队", "跟我后面",
            "跟上来", "你跟着", "跟我走", "跟上我", "别走散"]
FOLLOW_R = ["跟着呢", "我跟着", "在你后面", "跟着你", "我跟着你", "不掉队",
            "跟上了", "我在后面", "跟着走", "我跟着呢"]

ACK_T = ["好", "行", "嗯", "知道了", "可以", "成", "没问题", "收到", "OK", "了解"]
ACK_R = ["好", "行", "嗯", "收到", "知道了", "成", "明白", "了解", "没问题", "可以"]

# 轮次类型 -> (说法池, 回复池, intent, 槽位构造)
def build_turn(kind, rng):
    l = rng.choice(LANDMARKS)
    d = rng.choice(DIRECTIONS)
    w = rng.choice(WEAPONS)
    c = rng.choice(COUNTS)
    dist = rng.choice(DISTANCES)
    b = rng.choice(BLOOD)
    a = rng.choice(AMMO)

    if kind == "MOVE":
        return (rng.choice(MOVE_T).format(l=l), rng.choice(MOVE_R).format(l=l),
                "MOVE_TO", [L(l)])
    if kind == "SCOUT":
        return (rng.choice(SCOUT_T).format(l=l), rng.choice(SCOUT_R),
                "SCOUT", [L(l)])
    if kind == "HOLD":
        return (rng.choice(HOLD_T).format(l=l), rng.choice(HOLD_R),
                "HOLD", [L(l)])
    if kind == "SUPPRESS":
        return (rng.choice(SUPPRESS_T).format(d=d), rng.choice(SUPPRESS_R),
                "SUPPRESS", [D(d)])
    if kind == "REPORT_ENEMY":
        return (rng.choice(REPORT_ENEMY_T).format(l=l, d=d),
                rng.choice(REPORT_ENEMY_R).format(d=d, c=c, dist=dist),
                "REPORT_ENEMY", [D(d), "数量" + c, "距离" + dist])
    if kind == "RELOAD":
        return (rng.choice(RELOAD_T), rng.choice(RELOAD_R), "RELOAD", [])
    if kind == "SWITCH":
        return (rng.choice(SWITCH_T).format(w=w),
                rng.choice(["换成" + w + "了", "换上" + w + "了", "拿" + w + "好了",
                            "用上" + w + "了", "换" + w + "了"]),
                "SWITCH_WEAPON", [W(w)])
    if kind == "SMOKE":
        return (rng.choice(THROW_SMOKE_T).format(l=l, d=d), rng.choice(THROW_SMOKE_R),
                "THROW_SMOKE", [D(d)])
    if kind == "FLASH":
        return (rng.choice(THROW_FLASH_T).format(l=l, d=d), rng.choice(THROW_FLASH_R),
                "THROW_FLASH", [D(d)])
    if kind == "FRAG":
        return (rng.choice(THROW_FRAG_T).format(l=l, d=d), rng.choice(THROW_FRAG_R),
                "THROW_FRAG", [D(d)])
    if kind == "COVER":
        return (rng.choice(COVER_T), rng.choice(COVER_R), "COVER_ME", ["目标我"])
    if kind == "RESCUE":
        return (rng.choice(RESCUE_T), rng.choice(RESCUE_R), "RESCUE", ["目标队友"])
    if kind == "REGROUP":
        return (rng.choice(REGROUP_T), rng.choice(REGROUP_R), "REGROUP", [])
    if kind == "RETREAT":
        return (rng.choice(RETREAT_T), rng.choice(RETREAT_R), "RETREAT", [])
    if kind == "CEASE":
        return (rng.choice(CEASE_FIRE_T), rng.choice(CEASE_FIRE_R), "CEASE_FIRE", [])
    if kind == "STATUS":
        return (rng.choice(REPORT_STATUS_T), rng.choice(REPORT_STATUS_R).format(b=b, a=a),
                "REPORT_STATUS", ["血%d" % b, "弹%d" % a])
    if kind == "FLANK":
        return (rng.choice(FLANK_T), rng.choice(FLANK_R), "FLANK", [D(d)])
    if kind == "SUPPORT":
        return (rng.choice(REQUEST_SUPPORT_T), rng.choice(REQUEST_SUPPORT_R),
                "REQUEST_SUPPORT", ["目标队友"])
    if kind == "FOLLOW":
        return (rng.choice(FOLLOW_T), rng.choice(FOLLOW_R), "FOLLOW", ["目标我"])
    if kind == "ACK":
        return (rng.choice(ACK_T), rng.choice(ACK_R), "ACK", [])
    raise ValueError(kind)


OPENING = ["MOVE", "SCOUT", "HOLD", "SUPPRESS", "FLANK", "FOLLOW"]
MIDDLE = ["REPORT_ENEMY", "STATUS", "RELOAD", "SWITCH", "SMOKE", "FLASH", "FRAG",
          "COVER", "RESCUE", "SUPPRESS", "REPORT_ENEMY", "STATUS", "ACK", "REGROUP"]
ENDING = ["RETREAT", "CEASE", "REGROUP", "RETREAT", "CEASE"]


def make_conversation(rng):
    n_mid = rng.choice([2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8])
    kinds = [rng.choice(OPENING)]
    for _ in range(n_mid):
        kinds.append(rng.choice(MIDDLE))
    kinds.append(rng.choice(ENDING))

    turns = []
    for i, k in enumerate(kinds):
        u, r, intent, slots = build_turn(k, rng)
        # REPORT_STATUS 的槽位数字必须来自前缀 —— 否则模型学到「报状态可以随便编数字」。
        # 前缀与槽位强制同源：先把 slots 里的血/弹解析出来，再用它们拼前缀。
        if intent == "REPORT_STATUS":
            hp = ammo = None
            for sl in slots:
                if sl.startswith("血"):
                    hp = sl[1:]
                elif sl.startswith("弹"):
                    ammo = sl[1:]
            if hp is not None and ammo is not None:
                u = "[血%s 弹%s] %s" % (hp, ammo, u)
        # 其余轮次：30% 概率带一个装饰性状态前缀（第一轮之后概率更低，模拟真实节奏）
        elif not u.startswith("[") and rng.random() < (0.35 if i > 0 else 0.15):
            u = "[血%d 弹%d] %s" % (rng.choice(BLOOD), rng.choice(AMMO), u)
        cmd = intent + ((" " + " ".join(slots)) if slots else "")
        turns.append({"role": "user", "text": u})
        turns.append({"role": "assistant", "text": r + "<sep><cmd>" + cmd})
    return turns


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--out", default=os.path.join(ROOT, "corpus", "seed", "M_multiturn.jsonl"))
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = []
    seen = set()
    guard = 0
    while len(rows) < args.n and guard < args.n * 50:
        guard += 1
        turns = make_conversation(rng)
        # 用整条会话的 user 文本拼接做去重键
        key = "|".join(t["text"] for t in turns if t["role"] == "user")
        if key in seen:
            continue
        seen.add(key)
        rows.append({"id": "", "turns": turns})

    for i, r in enumerate(rows, 1):
        r["id"] = "SEED-MULTI-%06d" % i

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计
    from collections import Counter
    tc = Counter(len(r["turns"]) // 2 for r in rows)
    ic = Counter()
    for r in rows:
        for t in r["turns"]:
            if t["role"] == "assistant" and "<cmd>" in t["text"]:
                ic[t["text"].split("<cmd>")[1].split()[0]] += 1
    print("生成 %d 条多轮会话 -> %s" % (len(rows), args.out))
    print("轮数分布: %s" % dict(sorted(tc.items())))
    print("意图覆盖 %d 种: %s" % (len(ic), dict(ic.most_common())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
