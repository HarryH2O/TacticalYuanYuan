# -*- coding: utf-8 -*-
"""gen_v3_teacher.py —— 把教师模型产出的口语说法收进 v3 语料。

教师只给「说法列表」（每行一句，无标注），本脚本负责：
  1. 按 `--intent` 指定的意图，给每句配上槽位（能提取就提取，提取不到给空）
  2. 配一条符合该意图的回复
  3. 输出 {user, reply, intent, slots} 到 corpus/raw/V3_<INTENT>_partNN.jsonl
  4. 交给 assemble_corpus.py 组装（复用其校验/去重）

用法：
    python tools/gen_v3_teacher.py --intent PUSH --src corpus/raw/teacher_push.txt
    python tools/gen_v3_teacher.py --intent SWITCH_WEAPON --src ... --slots-by-weapon
"""
import argparse
import io
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "corpus", "raw")

random.seed(20261129)

LANDMARKS = ["高台", "低地", "楼梯", "门口", "房顶", "洞口", "隧道", "桥", "路口",
             "广场", "箱子", "墙后", "拐角", "通道", "开阔地", "出生点", "撤离点", "补给点"]
DIRECTIONS = ["东", "南", "西", "北", "东北", "东南", "西北", "西南", "前", "后", "左", "右"]
WEAPONS = ["步枪", "狙", "冲锋", "手枪"]
COUNTS = ["一", "两", "三", "多"]
DISTANCES = ["近", "中", "远"]

BLOOD = [5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 22, 25, 28, 30, 35, 42, 50, 60, 75, 88, 91]
AMMO = [0, 1, 2, 3, 5, 8, 10, 15, 20, 25, 30]

# 每个意图的回复池（与 _gen_teacher_b.py 的 REPLIES 保持同一风格）
REPLIES = {
    "PUSH": ["上了", "跟着我", "冲了", "我先进", "压上去了", "走", "我打头", "一起上",
             "往前推了", "我跟上", "打进去了", "往前压", "我顶前面", "上了跟上", "推过去"],
    "REGROUP": ["来了", "我过来", "集合了", "到了", "我靠过去", "往你那走", "我过去",
                "凑一起了", "过来了", "我这就来", "聚上了", "我归队", "到了集合点", "往中间走"],
    "RETREAT": ["撤了", "我退", "往后走", "退了", "先撤", "我回去了", "往回撤",
                "我往后", "退回去了", "撤到后面", "我跑", "先撤了", "我往后退", "退一下"],
    "FLANK": ["我绕", "从侧面走", "绕过去了", "我走边上", "从后面摸", "绕后了",
              "我从旁边", "走侧边了", "我绕一圈", "从边上来", "绕过去打", "我摸过去"],
    "CEASE_FIRE": ["停了", "收枪", "不打了", "停手", "停火了", "收到，停", "停住了",
                   "不开了", "收了", "停火", "先停了", "停手了", "不打了行", "收枪不打了"],
    "SWITCH_WEAPON": ["换了", "拿好了", "切了", "用上了", "换好枪了", "换枪了", "拿出来了",
                      "切好了", "换上了", "用这把", "枪换好了", "换完事了", "拿好了走", "切过去了"],
    "REPORT_ENEMY": ["{d}边{c}个，{dist}", "{d}面{c}个，挺{dist}", "{c}个在{d}，{dist}",
                     "{d}角{c}个，{dist}", "{c}个，{d}边，{dist}", "{d}那边{c}个，{dist}",
                     "{c}个在{d}边，{dist}", "{d}边有{c}个，{dist}"],
    "HOLD": ["守着", "我蹲这", "不动", "我待着", "守住了", "原地待着", "我蹲着",
             "守着这", "我不动", "待这了", "我守着", "原地不动", "蹲这守着", "我看着这"],
    "SCOUT": ["我去看", "我摸过去", "探一下", "我去探", "看一眼", "我过去瞅",
              "我去查", "探探", "我摸一下", "去看一眼", "我探路", "过去看看"],
    "REPORT_STATUS": ["血{b}，弹{a}", "血{b} 弹{a}", "血{b}，弹{a}，还行",
                      "血{b}，弹{a}，能打", "血{b}，弹{a}，够用", "血{b}弹{a}",
                      "血{b}，弹{a}，稳", "血{b}，弹{a}，没问题"],
}

CLARIFY_REPLIES = {
    "地点": ["哪个点", "说个地点", "点在哪", "说下地点", "啥地方", "去哪", "具体点"],
    "方位": ["哪边", "说个方向", "哪个方向", "说下方位", "方向说下", "哪边扔", "哪边打"],
    "目标": ["救谁", "帮谁", "掩护谁", "哪个人", "救哪个", "帮哪个", "说下是哪个"],
    "指令": ["啥指令", "指令说下", "干啥说清楚", "说清楚", "没听清", "说准点", "啥意思"],
}


def find_landmark(t):
    for l in LANDMARKS:
        if l in t:
            return l
    return None


def find_weapon(t):
    # 长的先匹配，避免「手枪」被「枪」干扰
    for w in WEAPONS:
        if w in t:
            return w
    if "枪" in t:
        return "步枪"
    return None


def find_direction(t):
    for d in ["东北", "东南", "西北", "西南", "东", "南", "西", "北", "前", "后", "左", "右"]:
        if d in t:
            return d
    return None


def build_slots(intent, text, rng):
    """按意图抽槽位。能从句子里提取就用提取值，否则随机。"""
    if intent in ("PUSH", "REGROUP", "RETREAT", "CEASE_FIRE", "RELOAD"):
        return []
    if intent == "FLANK":
        # 有方位就用方位，有地标用地标，都没有就随机一个方位
        d = find_direction(text)
        if d:
            return ["方位" + d]
        l = find_landmark(text)
        if l:
            return ["地点" + l]
        return ["方位" + rng.choice(["东", "南", "西", "北", "左", "右", "后"])]
    if intent == "SWITCH_WEAPON":
        w = find_weapon(text)
        if w is None:
            w = rng.choice(WEAPONS)
        return ["武器" + w]
    if intent == "HOLD":
        l = find_landmark(text)
        return ["地点" + l] if l else []
    if intent == "SCOUT":
        l = find_landmark(text)
        return ["地点" + l] if l else []
    if intent == "REPORT_ENEMY":
        d = find_direction(text)
        if d is None:
            d = rng.choice(DIRECTIONS)
        c = rng.choice(COUNTS)
        dist = rng.choice(DISTANCES)
        return ["方位" + d, "数量" + c, "距离" + dist]
    if intent == "REPORT_STATUS":
        return ["血%d" % rng.choice(BLOOD), "弹%d" % rng.choice(AMMO)]
    return []


def build_reply(intent, slots, rng):
    if intent == "REPORT_ENEMY":
        d = next((s[2:] for s in slots if s.startswith("方位")), "东")
        c = next((s[2:] for s in slots if s.startswith("数量")), "一")
        dist = next((s[2:] for s in slots if s.startswith("距离")), "近")
        return rng.choice(REPLIES[intent]).format(d=d, c=c, dist=dist)
    if intent == "REPORT_STATUS":
        b = next((s[1:] for s in slots if s.startswith("血")), "50")
        a = next((s[1:] for s in slots if s.startswith("弹")), "15")
        return rng.choice(REPLIES[intent]).format(b=b, a=a)
    if intent == "SWITCH_WEAPON":
        w = next((s[2:] for s in slots if s.startswith("武器")), "步枪")
        return rng.choice(["换成" + w + "了", "换上" + w + "了", "拿" + w + "好了",
                           "用上" + w + "了", "换" + w + "了", "给你换" + w + "了"])
    return rng.choice(REPLIES[intent])


def read_lines(path):
    out = []
    with io.open(path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            s = re.sub(r"^\s*\d+[.、)]\s*", "", s)     # 去编号
            s = re.sub(r"^[-*•]\s*", "", s)             # 去项目符号
            s = s.strip().strip("「」\"'`")
            if not s or s.startswith("#") or s.startswith("【"):
                continue
            out.append(s)
    return out


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--intent", required=True)
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-prefix", action="store_true", help="不加 [血N 弹M] 前缀")
    args = ap.parse_args()

    rng = random.Random(hash(args.intent) & 0xFFFF)
    seen = set()
    rows = []
    for p in args.src:
        for u in read_lines(p):
            key = re.sub(r"[，。！？、,.!?~\s]", "", u)
            if len(key) < 2 or key in seen:
                continue
            seen.add(key)
            slots = build_slots(args.intent, u, rng)
            reply = build_reply(args.intent, slots, rng)
            if not args.no_prefix and not u.startswith("[") and rng.random() < 0.30:
                u = "[血%d 弹%d] %s" % (rng.choice(BLOOD), rng.choice(AMMO), u)
            rows.append({"user": u, "reply": reply, "intent": args.intent, "slots": slots})

    out = args.out or os.path.join(RAW, "V3_%s_part01.jsonl" % args.intent)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with io.open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("%s: %d 条 -> %s" % (args.intent, len(rows), os.path.basename(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
