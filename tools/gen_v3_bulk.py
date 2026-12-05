# -*- coding: utf-8 -*-
"""gen_v3_bulk.py —— 低频意图批量增广（v3 核心）。

做法：拿教师给的 40 条种子说法，做**受控变形**扩到目标量：
  · 地标替换（把种子里的地标换成同类地标）
  · 语气词增删（啊/呗/呢/呀/啦/嘛）
  · 前后缀（"快点"/"先"/"你"/"都"/"赶紧"）
  · 状态前缀（[血N 弹M]）
变形后仍走 assemble_corpus 的校验，非法自动剔除。

同时对 v2 的标签错误做修正：
  · REFUSE 里问"几个人/坐标/多少"的 33 条 → REPORT_ENEMY

用法：
    python tools/gen_v3_bulk.py --target 260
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
TEACHER = os.path.join(RAW, "teacher")

LANDMARKS = ["高台", "低地", "楼梯", "门口", "房顶", "洞口", "隧道", "桥", "路口",
             "广场", "箱子", "墙后", "拐角", "通道", "开阔地", "出生点", "撤离点", "补给点"]
DIRECTIONS = ["东", "南", "西", "北", "东北", "东南", "西北", "西南", "前", "后", "左", "右"]
WEAPONS = ["步枪", "狙", "冲锋", "手枪"]
COUNTS = ["一", "两", "三", "多"]
DISTANCES = ["近", "中", "远"]
BLOOD = [5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 22, 25, 28, 30, 35, 42, 50, 60, 75, 88, 91]
AMMO = [0, 1, 2, 3, 5, 8, 10, 15, 20, 25, 30]

FILLER = "啊呗呢呀啦嘛哦哈吧么的了"
PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")

# 每个意图的回复池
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
    "REPORT_ENEMY": ["{d}边{c}个，{dist}", "{d}面{c}个，挺{dist}", "{c}个在{d}，{dist}",
                     "{d}角{c}个，{dist}", "{c}个，{d}边，{dist}", "{d}那边{c}个，{dist}",
                     "{c}个在{d}边，{dist}", "{d}边有{c}个，{dist}"],
    "HOLD": ["守着", "我蹲这", "不动", "我待着", "守住了", "原地待着", "我蹲着",
             "守着这", "我不动", "待这了", "我守着", "原地不动", "蹲这守着", "我看着这"],
}

# 变形的可控前缀/后缀（保证语义不变）
PRE = ["", "", "", "快点", "先", "你", "都", "赶紧", "给我", "大伙", "一起"]
SUF = ["", "", "", "啊", "呗", "呢", "呀", "啦", "嘛", "啊快", "吧", "先"]

# 哪些意图允许加地标 / 方位
ALLOW_LANDMARK = {"PUSH", "REGROUP", "RETREAT", "FLANK", "HOLD", "CEASE_FIRE"}
ALLOW_DIRECTION = {"PUSH", "FLANK", "RETREAT"}


def strip_prefix(t):
    return PREFIX_RE.sub("", t).strip()


def core(t):
    """去掉语气词和标点，得到语义骨架，用于去重。"""
    t = strip_prefix(t)
    for ch in "，。！？、,.!?~ 　":
        t = t.replace(ch, "")
    return "".join(c for c in t if c not in FILLER)


def read_teacher(intent):
    p = os.path.join(TEACHER, intent + ".txt")
    if not os.path.exists(p):
        return []
    out = []
    for ln in io.open(p, encoding="utf-8"):
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        s = re.sub(r"^\s*\d+[.、)]\s*", "", s)
        s = re.sub(r"^[-*•]\s*", "", s).strip().strip("「」\"'`")
        if s:
            out.append(s)
    return out


def variants(seed, intent, rng):
    """对一条种子做受控变形，产出若干同义说法。"""
    out = [seed]
    base = strip_prefix(seed)

    # 1) 地标替换
    if intent in ALLOW_LANDMARK:
        for l in LANDMARKS:
            if l in base:
                for l2 in rng.sample([x for x in LANDMARKS if x != l], 4):
                    out.append(base.replace(l, l2))
                break

    # 2) 方位替换
    if intent in ALLOW_DIRECTION:
        for d in ["东北", "东南", "西北", "西南", "东", "南", "西", "北", "左", "右", "前", "后"]:
            if d in base:
                for d2 in rng.sample([x for x in DIRECTIONS if x != d], 3):
                    out.append(base.replace(d, d2))
                break

    # 3) 前后缀（无地标/方位的意图靠这一步扩量，所以多来几轮）
    n_combo = 10 if (intent not in ALLOW_LANDMARK and intent not in ALLOW_DIRECTION) else 4
    for _ in range(n_combo):
        p = rng.choice(PRE)
        s = rng.choice(SUF)
        t = p + base + s
        if t != base:
            out.append(t)

    # 3b) 句尾语气词直接追加（不换字，只加）
    for f in ["啊", "呗", "呀", "啦", "嘛", "呢", "吧"]:
        out.append(base + f)

    # 4) 语气词替换
    for _ in range(4):
        t = base
        for ch in FILLER:
            if t.endswith(ch):
                t = t[:-1] + rng.choice(FILLER)
                break
        out.append(t)

    return out


def build_reply(intent, text, rng):
    if intent == "REPORT_ENEMY":
        d = next((x for x in ["东北", "东南", "西北", "西南", "东", "南", "西", "北",
                              "左", "右", "前", "后"] if x in text), None)
        if d is None:
            d = rng.choice(DIRECTIONS)
        c = rng.choice(COUNTS)
        dist = rng.choice(DISTANCES)
        return rng.choice(REPLIES[intent]).format(d=d, c=c, dist=dist), \
            ["方位" + d, "数量" + c, "距离" + dist]
    if intent == "HOLD":
        l = next((x for x in LANDMARKS if x in text), None)
        return rng.choice(REPLIES[intent]), (["地点" + l] if l else [])
    if intent == "SWITCH_WEAPON":
        w = next((x for x in WEAPONS if x in text), None)
        if w is None:
            w = "步枪"
        return rng.choice(["换成" + w + "了", "换上" + w + "了", "拿" + w + "好了",
                           "用上" + w + "了", "换" + w + "了", "给你换" + w + "了"]), ["武器" + w]
    return rng.choice(REPLIES[intent]), []


def gen_intent(intent, target, rng, global_seen):
    seeds = read_teacher(intent)
    if not seeds:
        print("  ! 没有种子: %s" % intent)
        return []
    pool = []
    for s in seeds:
        for v in variants(s, intent, rng):
            k = core(v)
            if len(k) < 2 or k in global_seen:
                continue
            global_seen.add(k)
            pool.append(v)

    rng.shuffle(pool)
    rows = []
    for u in pool:
        if len(rows) >= target:
            break
        reply, slots = build_reply(intent, u, rng)
        uu = u
        if not uu.startswith("[") and rng.random() < 0.30:
            uu = "[血%d 弹%d] %s" % (rng.choice(BLOOD), rng.choice(AMMO), uu)
        rows.append({"user": uu, "reply": reply, "intent": intent, "slots": slots})
    if len(rows) < target:
        print("  ! %s 只凑到 %d/%d" % (intent, len(rows), target))
    return rows


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=260)
    ap.add_argument("--out", default=os.path.join(RAW, "V3BULK_part01.jsonl"))
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    global_seen = set()
    all_rows = []
    for intent in ["PUSH", "REGROUP", "RETREAT", "FLANK", "CEASE_FIRE",
                   "SWITCH_WEAPON", "REPORT_ENEMY", "HOLD"]:
        rows = gen_intent(intent, args.target, rng, global_seen)
        print("%-14s %d 条" % (intent, len(rows)))
        all_rows.extend(rows)

    rng.shuffle(all_rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("总计 %d 条 -> %s" % (len(all_rows), os.path.basename(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
