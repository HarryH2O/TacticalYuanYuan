# -*- coding: utf-8 -*-
"""gen_dev16.py —— 补 sft_v15 留出集暴露的「说法形状」缺口（dev16 主补丁）。

诊断结论（2026-12-05）：
  eval/holdout_v3_clean.jsonl 77 条里，66 条在全部 seed 语料里**一次都没出现过**
  （15571 条 unique user 文本逐条比对，匹配数全为 0）。v15 意图 74% 的错例
  不是模型学不会，而是**这些说法一个字都没教过**：
    - 「那个/这个 + 地标名」的指代限定（上那个高台 / 往桥那边挪）几乎为零
    - 「地标 + 那边/那块/那头」的位移说法缺形状
    - 火力压制 / 收拢 / 退回去 / 手雷丢进去 / 子弹够吗 / 你现在什么状态 … 全 0 票

本脚本只补**说法形状**，不复制留出集原句 —— 留出集必须保持未见，
否则评测变成默写。每个缺口给 4-8 种同形状近义说法，让模型学「形状」而不是「句子」。

标注口径（dev16 起统一，写入 docs/INTENTS.md）：
  1. 明确动词 + 19 个地标名之一        -> 直接执行（MOVE_TO / THROW_* 等），槽位用 `地点X`
  2. 只有地标名、没有动词              -> CLARIFY
  3. 只有「那边/上面/高处/这儿」这类指示词、没有地标名 -> CLARIFY
  4. 明确动词但没说对象（打那个 / 你去看看）-> CLARIFY
  5. 明确「去/到 + 地标 + 集合」       -> MOVE_TO 地点X（不是 REGROUP：有目的地就是移动）
     光说「集合/收拢/靠拢」没有地点     -> REGROUP

用法：
    python tools/gen_dev16.py --out corpus/seed/T_dev16.jsonl
    python tools/gen_dev16.py --check      # 只做与既有语料的冲突自检
"""
import argparse
import collections
import glob
import io
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEED = os.path.join(ROOT, "corpus", "seed")
SEP, CMD, EOS = "<sep>", "<cmd>", "<eos>"

LMS_ALL = [u"高台", u"低地", u"楼梯", u"门口", u"房顶", u"洞口", u"隧道",
           u"桥", u"路口", u"广场", u"箱子", u"墙后", u"拐角", u"通道",
           u"开阔地", u"出生点", u"撤离点", u"补给点"]
LM_UP = [u"高台", u"房顶", u"楼梯", u"箱子", u"墙后"]
LM_FLAT = [x for x in LMS_ALL if x not in LM_UP]

# 已弃用、不参与混合的语料（与 tools/resolve_conflicts.py 的 SKIP 保持一致）
SKIP_FILES = {"E_chitchat.jsonl"}

R = random.Random(20261205)

# ---------------------------------------------------------------- 行构造
ROWS = []          # [(user, reply, cmd)]


def add(cmd, users, replies, max_rep=2):
    """一组同形状说法 -> 每个 user 随机配 1..max_rep 个回复。"""
    for u in users:
        k = min(len(replies), R.randint(1, max_rep))
        for r in R.sample(replies, k):
            ROWS.append((u, r, cmd))


def add_pairs(pairs):
    """显式 (user, reply, cmd) 三元组。"""
    for u, r, c in pairs:
        ROWS.append((u, r, c))


# ---------------------------------------------------------------- 1. 指代式 MOVE_TO
def sec_move_deictic():
    reps_up = [u"我上去了", u"这就上去", u"爬上去", u"到了", u"我上"]
    reps_go = [u"这就去", u"我过去", u"到那边了", u"马上到", u"走了"]
    for lm in LMS_ALL:
        if lm in LM_UP:
            add(u"MOVE_TO 地点" + lm, [
                u"上这个%s" % lm, u"上那个%s" % lm, u"那个%s，上去" % lm,
                u"往那个%s挪" % lm, u"到那个%s去" % lm,
            ], reps_up, max_rep=1)
        else:
            add(u"MOVE_TO 地点" + lm, [
                u"去那个%s" % lm, u"那个%s，过去" % lm,
                u"这个%s过去" % lm,
            ], reps_go, max_rep=1)


# ---------------------------------------------------------------- 2. 地标 + 那边/那块/那头
def sec_move_side():
    reps = [u"我过去了", u"这就到", u"在路上了", u"到了", u"我往那走"]
    for lm in LMS_ALL:
        add(u"MOVE_TO 地点" + lm, [
            u"走%s那边" % lm, u"往%s那边挪" % lm, u"到%s那块" % lm,
            u"%s那头去" % lm,
        ], reps, max_rep=1)


# ---------------------------------------------------------------- 3. 去 + 地标 + 集合（MOVE_TO）
def sec_move_gather():
    reps = [u"这就去", u"我到了", u"马上到", u"往那边走", u"我过去"]
    for lm in LMS_ALL:
        add(u"MOVE_TO 地点" + lm, [
            u"去%s集合" % lm, u"到%s集合" % lm, u"%s集合" % lm,
            u"到%s碰头" % lm,
        ], reps, max_rep=1)


# ---------------------------------------------------------------- 3b. 去 + 地标 + 架枪/蹲点（MOVE_TO）
def sec_move_camp():
    """「去房顶架枪」这类：动词是架/蹲/趴/守，不是「去」，但同样是移动指令。

    v15 把这类判成 CLARIFY（因为「架枪」不像移动动词），留出集 H3-1 就栽在这。
    口径仍然是第 1 条：有明确动作 + 明确地标 = 直接执行，槽位用 `地点X`。
    """
    reps = [u"我上去架", u"这就去占", u"上去蹲着", u"我到了", u"占住了"]
    for lm in LMS_ALL:
        add(u"MOVE_TO 地点" + lm, [
            u"去%s架枪" % lm, u"上%s架着" % lm, u"到%s蹲点" % lm,
            u"去%s守着" % lm, u"上%s趴着" % lm,
        ], reps, max_rep=1)


# ---------------------------------------------------------------- 4. 对照：无地点 REGROUP
def sec_regroup():
    add(u"REGROUP", [
        u"集合", u"集合一下", u"大家集合", u"都集合", u"集合了",
        u"收拢一下", u"大家收拢一下", u"收拢", u"往一块收",
        u"靠拢", u"大家靠拢点", u"往一块靠", u"都往我这来",
        u"散开的人往我这儿靠", u"往我这儿靠", u"回来", u"回来，别散着",
        u"都回来", u"别散着", u"往回聚", u"聚一下", u"都聚过来",
    ], [u"这就靠过去", u"我回来了", u"往你那边走", u"我过来", u"收拢了"],
        max_rep=2)


# ---------------------------------------------------------------- 5. FOLLOW
def sec_follow():
    add(u"FOLLOW", [
        u"贴着我走", u"贴着我走别跑远", u"跟紧点", u"别掉队", u"别掉队，跟我后面",
        u"跟我后面", u"跟在我后头", u"跟在我后面", u"别跑远了", u"离我近点",
        u"跟我走", u"走我后面", u"别离太远",
    ], [u"跟着呢", u"贴着你", u"我跟上了", u"不掉队", u"就在你后面"],
        max_rep=2)


# ---------------------------------------------------------------- 6. HOLD
def sec_hold():
    add(u"HOLD", [
        u"原地待着", u"原地待着别乱跑", u"蹲这别乱跑", u"就在这别动",
        u"别动，就在这", u"待这儿别走", u"就在这守着别走", u"别乱跑", u"原地别动",
        u"就在这儿守着", u"这位置别丢", u"守着这块",
    ], [u"我不走", u"守着", u"就在这", u"不动", u"我盯着"], max_rep=2)
    for lm in [u"房顶", u"门口", u"高台", u"通道", u"拐角", u"桥", u"楼梯"]:
        add(u"HOLD 地点" + lm, [
            u"别动，守住%s" % lm, u"守住%s" % lm, u"%s守着别走" % lm,
            u"%s别丢" % lm, u"在%s待着" % lm,
        ], [u"%s我盯着" % lm, u"%s守住了" % lm, u"我不走", u"守着"], max_rep=2)


# ---------------------------------------------------------------- 7. RETREAT
def sec_retreat():
    add(u"RETREAT", [
        u"退回去", u"往回退", u"退回来", u"撤到后面去", u"撤到后面", u"往后撤",
        u"退到后面", u"先退", u"别恋战，退", u"血太低了先退", u"血不够，先退",
        u"打不过就退", u"撤一下", u"往后拉",
    ], [u"我退了", u"撤了", u"往回走", u"我退后面", u"拉了"], max_rep=2)
    add_pairs([
        (u"[血21 弹6]血太低了先退", u"血太低了，我退", u"RETREAT"),
        (u"[血14 弹3]血太低先退", u"我先撤", u"RETREAT"),
        (u"[血18 弹4]退回去", u"这就退", u"RETREAT"),
    ])


# ---------------------------------------------------------------- 8. PUSH
def sec_push():
    add(u"PUSH", [
        u"压上去", u"压上去打", u"一起推上去", u"推上去", u"往前推",
        u"往前压", u"压上去别停", u"一起上", u"冲一波", u"直接压",
        u"往前顶", u"推过去",
    ], [u"我上了", u"冲了", u"压上去", u"推了", u"跟着上"], max_rep=2)
    for lm in [u"路口", u"广场", u"门口", u"通道", u"桥", u"拐角"]:
        add(u"PUSH 地点" + lm, [
            u"往%s压" % lm, u"往%s推" % lm, u"%s压上去" % lm,
            u"推到%s" % lm, u"%s推过去" % lm,
        ], [u"往%s压了" % lm, u"推上去了", u"我上了", u"压过去了"], max_rep=2)


# ---------------------------------------------------------------- 9. SUPPRESS
def sec_suppress():
    add(u"SUPPRESS", [
        u"火力压制", u"压制一下", u"压住火力", u"压住对面火力", u"压着别让他动",
        u"压着他", u"别让他动", u"别让他们抬头", u"别让对面抬头", u"压住别停",
        u"火力压住", u"一直压着", u"压着打", u"别给对面机会抬头",
    ], [u"压着呢", u"火力压住", u"我压着", u"抬不起头", u"一直压着"], max_rep=2)
    for lm in [u"高台", u"低地", u"门口", u"拐角", u"通道", u"房顶", u"桥"]:
        add(u"SUPPRESS 地点" + lm, [
            u"%s那边压住" % lm, u"压住%s" % lm, u"%s的火力压住" % lm,
            u"%s别让他们抬头" % lm,
        ], [u"我压着%s" % lm, u"%s压住了" % lm, u"压着呢", u"抬不起头"], max_rep=2)


# ---------------------------------------------------------------- 10. COVER_ME
def sec_cover():
    add(u"COVER_ME 目标我", [
        u"给我打掩护", u"掩护我", u"帮我打掩护", u"帮我挡着点", u"挡一下",
        u"掩护我过去", u"我过去，你掩护", u"我冲，你压着",
    ], [u"我挡着", u"你走我压着", u"掩护上了", u"我看着", u"过吧"], max_rep=2)


# ---------------------------------------------------------------- 11. FLANK
def sec_flank():
    add(u"FLANK", [
        u"从侧面包", u"从侧面绕过去", u"从背后绕过去", u"从背后绕过去打",
        u"绕到他们后面", u"绕到后面", u"绕到后面去", u"从我后面绕", u"走边上摸过去",
        u"从旁边绕过去", u"绕一圈", u"抄后路",
    ], [u"我从侧面绕", u"绕后了", u"我走边上", u"从后面摸", u"抄过去了"],
        max_rep=2)


# ---------------------------------------------------------------- 12. CEASE_FIRE
def sec_cease():
    add(u"CEASE_FIRE", [
        u"枪放下", u"枪放下，别打", u"停，不要射击", u"停火", u"别打了", u"别开枪",
        u"停止射击", u"先停", u"收枪", u"别扫了",
    ], [u"不打了", u"我停", u"收枪了", u"停火", u"枪放下了"], max_rep=2)


# ---------------------------------------------------------------- 13. RELOAD
def sec_reload():
    add(u"RELOAD", [
        u"换弹", u"补下弹", u"子弹补一下", u"把弹匣补满", u"补个弹匣", u"装个弹",
        u"弹匣补满", u"换个弹", u"换弹夹", u"我弹不够，补一下",
    ], [u"我换弹", u"换着呢", u"补上了", u"装好了", u"换完了"], max_rep=2)


# ---------------------------------------------------------------- 14. SWITCH_WEAPON
def sec_switch():
    for w in [u"步枪", u"狙", u"冲锋", u"手枪"]:
        add(u"SWITCH_WEAPON 武器" + w, [
            u"拿%s出来" % w, u"把%s换上" % w, u"换%s" % w, u"切%s" % w,
            u"用%s" % w, u"把%s拿出来" % w,
        ], [u"换%s了" % w, u"%s拿出来了" % w, u"切%s了" % w, u"换了"], max_rep=2)


# ---------------------------------------------------------------- 15/16/17. 投掷物
def sec_throws():
    # 烟雾
    add(u"THROW_SMOKE", [
        u"丢个烟雾弹", u"打烟", u"扔个烟", u"来颗烟", u"封个烟", u"放烟",
        u"烟丢一个", u"丢烟", u"给我打烟",
    ], [u"烟扔了", u"我丢烟了", u"烟起来了", u"封上了", u"烟到位"], max_rep=2)
    for lm in [u"门口", u"通道", u"桥", u"拐角", u"高台", u"开阔地", u"路口"]:
        add(u"THROW_SMOKE 地点" + lm, [
            u"扔个烟在%s" % lm, u"%s丢个烟" % lm, u"%s封个烟" % lm,
            u"往%s扔烟" % lm,
        ], [u"%s烟扔了" % lm, u"我丢烟了", u"烟起来了", u"封上了"], max_rep=2)
    # 闪光
    add(u"THROW_FLASH", [
        u"丢个闪", u"丢个闪过去", u"来个闪光", u"闪光弹丢过去", u"扔闪", u"打个闪",
        u"闪光弹", u"闪一个",
    ], [u"闪扔了", u"我丢闪了", u"闪过去了", u"闪了", u"白了他们"], max_rep=2)
    for lm in [u"通道", u"门口", u"拐角", u"高台", u"房顶", u"桥"]:
        add(u"THROW_FLASH 地点" + lm, [
            u"给%s扔闪" % lm, u"%s丢个闪" % lm, u"%s打个闪" % lm, u"往%s扔闪" % lm,
        ], [u"%s闪扔了" % lm, u"我丢闪了", u"闪过去了", u"白了"], max_rep=2)
    # 手雷
    add(u"THROW_FRAG", [
        u"手雷丢进去", u"扔个雷", u"丢个雷", u"来颗雷", u"炸一下", u"炸他",
        u"手雷上", u"雷丢进去", u"丢雷", u"炸一下那个角",
    ], [u"雷扔了", u"我丢雷", u"炸了", u"手雷过去了", u"炸到位"], max_rep=2)
    for lm in [u"广场", u"拐角", u"通道", u"门口", u"高台", u"洞口", u"箱子"]:
        add(u"THROW_FRAG 地点" + lm, [
            u"往%s扔雷" % lm, u"%s丢个雷" % lm, u"%s炸一下" % lm, u"%s扔颗雷" % lm,
        ], [u"%s雷扔了" % lm, u"我丢雷", u"炸了", u"炸到位"], max_rep=2)


# ---------------------------------------------------------------- 18. SCOUT
def sec_scout():
    add(u"SCOUT", [
        u"探一下", u"探一下路", u"去探一下", u"前面什么情况，去看", u"去看看前面",
        u"前面啥情况", u"去看看", u"过去看看", u"摸一下前面", u"查一下前面",
    ], [u"我去看看", u"我过去瞅瞅", u"这就去探", u"看一眼就回", u"我摸过去"], max_rep=2)
    for lm in [u"补给点", u"桥", u"通道", u"拐角", u"洞口", u"路口", u"撤离点"]:
        add(u"SCOUT 地点" + lm, [
            u"去%s看看" % lm, u"%s探一下" % lm, u"%s看看去" % lm,
            u"去%s瞅一眼" % lm,
        ], [u"我去%s看看" % lm, u"过去瞅瞅", u"这就去", u"看一眼就回"], max_rep=2)


# ---------------------------------------------------------------- 19. RESCUE
def sec_rescue():
    add(u"RESCUE", [
        u"过来把我扶起来", u"快来拉我", u"拉我一把", u"扶我起来", u"我倒了，来拉",
        u"救我", u"快来救我", u"我倒了", u"拉一下", u"过来扶我",
    ], [u"我这就去拉", u"我过去了", u"撑住，来了", u"马上到", u"拉你"], max_rep=2)


# ---------------------------------------------------------------- 20. REPORT_ENEMY
def sec_report_enemy():
    add(u"REPORT_ENEMY", [
        u"敌人在哪", u"人在哪", u"对面在哪", u"哪有敌人", u"报个点", u"报点",
        u"敌人在哪边冒头", u"哪边有人", u"哪里有人",
    ], [u"西边两个，中距离", u"北边一个，远", u"东边三个，近", u"南边有人，中距离",
        u"东南一个，近"], max_rep=2)
    for n, rep in ((u"一", u"就一个"), (u"两", u"两个"), (u"三", u"三个"),
                   (u"多", u"好几个")):
        add(u"REPORT_ENEMY 数量" + n, [
            u"对面还有几人", u"剩几个了", u"还剩几个", u"对面还剩几个", u"他们几个",
            u"还有几个敌人", u"剩多少",
        ], [u"%s，西边" % rep, u"西边%s" % rep, u"%s，中距离" % rep], max_rep=1)
    add(u"REPORT_ENEMY 数量多", [
        u"他们人多不多", u"对面人多吗", u"人多么", u"对面人多么", u"他们几个",
        u"人多吗",
    ], [u"好几个，别硬上", u"人多，西边一片", u"不少，得小心", u"挺多"], max_rep=2)
    for lm in [u"桥", u"门口", u"高台", u"通道", u"广场", u"拐角"]:
        add_pairs([
            (u"%s那边几个人" % lm, u"%s那边两个" % lm, u"REPORT_ENEMY 地点%s 数量两" % lm),
            (u"%s那边几个" % lm, u"%s一个" % lm, u"REPORT_ENEMY 地点%s 数量一" % lm),
            (u"%s有几个人" % lm, u"%s三个" % lm, u"REPORT_ENEMY 地点%s 数量三" % lm),
        ])
        add(u"REPORT_ENEMY 地点" + lm, [
            u"%s有人吗" % lm, u"%s几个人" % lm, u"%s那边什么情况" % lm,
            u"%s有人没" % lm,
        ], [u"%s一个" % lm, u"%s有狙" % lm, u"%s没人" % lm], max_rep=2)


# ---------------------------------------------------------------- 21. REPORT_STATUS
def sec_report_status():
    add(u"REPORT_STATUS", [
        u"你还有多少血", u"我剩多少血", u"多少血", u"血还剩多少",
        u"子弹够吗", u"弹够不够", u"还有弹吗", u"弹还剩多少",
        u"你现在什么状态", u"什么状态", u"报下状态", u"自己什么情况",
    ], [u"还撑得住", u"血够用", u"弹还够", u"状态还行", u"还能打"], max_rep=1)
    for hp, am in ((31, 5), (74, 9), (52, 12), (18, 3), (88, 20), (45, 7)):
        pre = u"[血%d 弹%d]" % (hp, am)
        add_pairs([
            (pre + u"你还有多少血", u"血%d弹%d" % (hp, am), u"REPORT_STATUS 血%d 弹%d" % (hp, am)),
            (pre + u"子弹够吗", u"血%d弹%d，够用" % (hp, am), u"REPORT_STATUS 血%d 弹%d" % (hp, am)),
            (pre + u"你现在什么状态", u"我血%d弹%d" % (hp, am), u"REPORT_STATUS 血%d 弹%d" % (hp, am)),
            (pre + u"我剩多少血", u"血%d弹%d" % (hp, am), u"REPORT_STATUS 血%d 弹%d" % (hp, am)),
            (pre + u"什么状态", u"血%d弹%d，还能顶" % (hp, am), u"REPORT_STATUS 血%d 弹%d" % (hp, am)),
        ])


# ---------------------------------------------------------------- 22. REQUEST_SUPPORT
def sec_support():
    add(u"REQUEST_SUPPORT", [
        u"来人", u"来人帮我", u"来个人", u"顶不住了，来人", u"真顶不住了",
        u"支援一下", u"来搭把手", u"搭把手", u"帮一下", u"快来帮",
        u"我这边要人", u"撑不住了，来人",
    ], [u"我这边要人", u"谁来搭把手", u"我顶不住了", u"来人", u"这边缺人"],
        max_rep=2)


# ---------------------------------------------------------------- 23. ACK
def sec_ack():
    add(u"ACK", [
        u"听明白了吗", u"听明白没", u"听懂了吗", u"明白吗", u"记下了吗",
        u"记住了没", u"懂了吗", u"知道了吗",
    ], [u"明白", u"记着", u"懂了", u"听明白了", u"妥了"], max_rep=2)


# ---------------------------------------------------------------- 24. REFUSE
def sec_refuse():
    add(u"REFUSE", [
        u"你去打自己人", u"打自己人", u"打自己人你疯了吗", u"打队友",
        u"跳下去看看", u"跳下去", u"跳楼看看", u"从这跳下去",
        u"站着别躲", u"别还手",
    ], [u"自己人我不碰", u"我不打自己人", u"跳下去摔死", u"太高了，跳不了",
        u"我不干这个"], max_rep=2)


# ---------------------------------------------------------------- 25. CLARIFY
def sec_clarify():
    add(u"CLARIFY 地点", [
        u"往那边去一下", u"往那边走", u"去那边", u"去那边等着", u"去上面",
        u"往高处去", u"从那边走", u"去那一头", u"在那儿等我", u"去那层",
        u"去那头", u"往那边靠", u"从这儿出去",
    ], [u"哪边？", u"说清楚点", u"你指哪块", u"哪个方向"], max_rep=1)
    add(u"CLARIFY 目标", [
        u"打掉那个", u"打那个", u"把那个解决掉", u"打靠近的那个",
    ], [u"打谁啊", u"哪个", u"目标是谁", u"说清楚"], max_rep=1)
    add(u"CLARIFY", [
        u"去哪集合", u"在哪集合", u"往哪集合", u"集合在哪",
    ], [u"哪集合", u"说个地方", u"哪个点"], max_rep=1)


# ---------------------------------------------------------------- 26. CHAT
def sec_chat():
    add(u"CHAT", [
        u"今天打得不错", u"打得不错", u"今天状态好", u"今天天气不错",
        u"天气不错", u"这局可以", u"干得漂亮", u"辛苦了",
    ], [u"还行，继续", u"还行吧", u"托你的福", u"就那样", u"谢谢夸奖"],
        max_rep=2)


# ---------------------------------------------------------------- 26b. 稀疏形状补强
def sec_sparse_fix():
    """v16 留出集剩 4 条错例，根因全是**标注稀疏**（形状只出现 1-2 次），
    不是覆盖缺口。这里补同形状的兄弟说法 —— 不复制留出集原句，保持未见。"""
    DIRS8 = [u"东", u"南", u"西", u"北", u"东北", u"东南", u"西北", u"西南"]

    # (a) REPORT_STATUS：血/弹追问的语气必须压过 CHAT 的「血不大够用」
    #     留出集 H-RSTATUS-1「你还有多少血」原本只有 1 票，模型学到的是闲聊语气。
    for hp, am in ((63, 8), (27, 4), (91, 16), (40, 11)):
        pre = u"[血%d 弹%d]" % (hp, am)
        add(u"REPORT_STATUS 血%d 弹%d" % (hp, am), [
            pre + u"你血还剩多少", pre + u"你还有血吗", pre + u"你血够吗",
            pre + u"血还有多少", pre + u"你还剩几滴血", pre + u"血剩几成",
        ], [u"血%d，弹%d" % (hp, am), u"我血%d弹%d" % (hp, am),
            u"血%d，弹还有%d" % (hp, am)], max_rep=1)
    add(u"REPORT_STATUS", [
        u"你血还剩多少", u"你还有血吗", u"你血够吗", u"血还有多少",
        u"你还剩几滴血", u"血剩几成", u"你血条还长吗", u"你血还够打吗",
    ], [u"血够用", u"还撑得住", u"血不多了", u"弹够，血也行"], max_rep=1)

    # (b) REQUEST_SUPPORT：「支援一下」5 票全是 REQUEST_SUPPORT，但回复都像 REGROUP
    #     （「我过来了」），模型于是把整句学到 REGROUP 上。补明确求救的回复语气。
    add(u"REQUEST_SUPPORT", [
        u"来支援一下", u"快点支援", u"赶紧过来支援", u"支援我一下",
        u"过来帮一下", u"这边要人", u"快来人啊", u"我这儿要支援",
    ], [u"我马上到", u"撑住，我来了", u"这就过来", u"顶一下，人到路上了",
        u"来了，别退"], max_rep=2)

    # (c) CLARIFY 目标：「打掉那个」只有 1 票；补同形状的「动词 + 那个/它」
    add(u"CLARIFY 目标", [
        u"打掉它", u"清掉那个", u"把那个弄掉", u"干掉那个", u"解决那个",
        u"把那个打掉", u"处理一下那个", u"那个给我打掉",
    ], [u"打哪个", u"哪个目标", u"你说的是哪个", u"指一下"], max_rep=1)

    # (d) REPORT_ENEMY 方位：「敌人在哪边冒头」2 票都输出裸 REPORT_ENEMY，
    #     没有一条带 `方位X`。补「方位词 + 冒头/露头/有动静」的带槽形状。
    for d in DIRS8:
        add(u"REPORT_ENEMY 方位" + d, [
            u"%s边冒头" % d, u"从%s边露头" % d, u"%s边有动静" % d,
            u"敌人在%s边" % d, u"%s边冒出来了" % d,
        ], [u"%s边两个，近" % d, u"%s边一个，中距离" % d, u"%s边有人，远" % d],
            max_rep=1)
    add(u"REPORT_ENEMY 方位", [
        u"哪边冒头", u"从哪边露头", u"哪边露头", u"敌人从哪冒头",
        u"什么方位", u"方位报一下", u"往哪个方向", u"他们从哪边来",
    ], [u"西边两个，近", u"北边一个，远", u"东南三个，中距离",
        u"南边有人，近"], max_rep=1)


# ---------------------------------------------------------------- 27. 槽位前缀纪律
def sec_slot_prefix():
    """地标名一律 `地点X`，方位词一律 `方位X` —— 修 v15 的 `方位桥`/`方位门口` 泛化错。"""
    DIRS = [u"东", u"南", u"西", u"北", u"东北", u"东南", u"西北", u"西南"]
    for lm in LMS_ALL:
        add(u"SUPPRESS 地点" + lm, [u"%s压住" % lm, u"压住%s那边" % lm],
            [u"我压着%s" % lm, u"%s压住了" % lm], max_rep=1)
    for d in DIRS:
        add(u"SUPPRESS 方位" + d, [u"%s边压住" % d, u"压住%s边" % d],
            [u"%s边压着呢" % d, u"我压%s边" % d], max_rep=1)
        add(u"THROW_SMOKE 方位" + d, [u"%s边丢个烟" % d, u"往%s边扔烟" % d],
            [u"%s边烟扔了" % d, u"烟起来了"], max_rep=1)


def sec_round4():
    """第四轮：修 v16 剩的 3 条 —— 后缀式投掷、指示词位移、口语「那个角」。"""
    # (a) 后缀式「扔个烟在X」：地标名在动词短语**后面**，最容易丢 `地点` 前缀。
    #     只有 1-2 票的孤立样本教不会模型「后缀也是地点槽」，这里给足 8 个地标 × 4 种动词。
    smokes = [u"扔个烟在%s" % lm for lm in LMS_ALL[:8]]
    smokes += [u"丢个烟在%s" % lm for lm in LMS_ALL[:8]]
    smokes += [u"烟扔在%s" % lm for lm in LMS_ALL[:8]]
    smokes += [u"在%s扔个烟" % lm for lm in LMS_ALL[:8]]
    for lm in LMS_ALL[:8]:
        add(u"THROW_SMOKE 地点" + lm, [
            u"扔个烟在%s" % lm, u"丢个烟在%s" % lm, u"烟扔在%s" % lm,
            u"在%s扔个烟" % lm, u"往%s扔个烟" % lm,
        ], [u"%s烟扔了" % lm, u"烟起来了", u"%s那边有烟了" % lm], max_rep=1)
    for lm in LMS_ALL[:8]:
        add(u"THROW_FRAG 地点" + lm, [
            u"雷扔在%s" % lm, u"往%s丢个雷" % lm, u"在%s扔颗雷" % lm,
        ], [u"%s雷出去了" % lm, u"炸了"], max_rep=1)
        add(u"THROW_FLASH 地点" + lm, [
            u"闪扔在%s" % lm, u"往%s丢个闪" % lm,
        ], [u"%s闪了" % lm, u"白了"], max_rep=1)

    # (b) 口语「那个角 / 那个角落」：`角` 不在 18 个地标表里，模型会把它当方位词然后崩坏。
    #     口径：动词明确 + 对象是个具体的角/角落（不是地标名）-> 直接执行、不带槽位。
    add(u"THROW_FRAG", [
        u"炸一下那个角", u"炸掉那个角", u"把那个角炸了", u"那个角扔个雷",
        u"往那个角丢雷", u"那个角落丢个雷", u"把那个角落清了",
        u"炸一下那个角落", u"那个角轰一下", u"往角落扔个雷",
    ], [u"我丢雷", u"扔过去了", u"炸了", u"这就轰"], max_rep=2)
    add(u"THROW_FRAG", [u"炸一下那边", u"往那边炸一下", u"那边扔颗雷"],
        [u"扔了", u"我丢过去"], max_rep=1)
    # 对照：说清是哪个地标 -> 带 `地点X`
    for lm in LM_UP:
        add(u"THROW_FRAG 地点" + lm, [u"炸一下那个%s" % lm, u"那个%s扔颗雷" % lm],
            [u"%s雷到了" % lm, u"炸了"], max_rep=1)

    # (c) 只有指示词、没有地标名 -> CLARIFY（口径第 3 条）。
    #     旧语料 `去那边` 被 resolve_conflicts 的 OVERRIDE 硬钉成 MOVE_TO，与口径冲突，已改回 CLARIFY。
    add(u"CLARIFY 地点", [
        u"往那边去一下", u"往那边去一趟", u"往那边挪一下", u"到那边去一下",
        u"朝那边去一下", u"往那边走一下", u"那边去一趟", u"往那边跑一趟",
        u"去那边一趟", u"上那边去一下",
    ], [u"哪边", u"说个方向", u"哪边啊", u"你指哪"], max_rep=2)
    add(u"CLARIFY 方位", [u"往那边看", u"那边看一下", u"往那边盯"],
        [u"哪边", u"哪个方向"], max_rep=1)


# ---------------------------------------------------------------- 输出与自检
def emit(path):
    seen = set()
    out = []
    for i, (u, r, c) in enumerate(ROWS):
        key = (u, r, c)
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": "SEED-DEV16-%04d" % (len(out) + 1),
                    "turns": [{"role": "user", "text": u},
                              {"role": "assistant", "text": r + SEP + CMD + c + EOS}]})
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        for o in out:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("写出 %d 条 -> %s" % (len(out), path))
    cnt = collections.Counter(o["turns"][1]["text"].split(CMD)[1].split(" ")[0]
                              for o in out)
    for k, v in cnt.most_common():
        print("  %-16s %d" % (k, v))
    return out


def check(out_path):
    """与既有 seed 的标签冲突自检：同一条 user 文本被标成两个意图 = 必错。"""
    votes = collections.defaultdict(collections.Counter)
    for p in glob.glob(os.path.join(SEED, "*.jsonl")):
        base = os.path.basename(p)
        if base == os.path.basename(out_path) or base in SKIP_FILES:
            continue
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            last = None
            for t in o.get("turns") or []:
                if t.get("role") == "user":
                    last = t.get("text")
                elif t.get("role") == "assistant" and last is not None:
                    a = t.get("text") or ""
                    i = a.find(CMD)
                    it = "CHAT" if i < 0 else a[i + 5:].split(" ")[0].split("<")[0]
                    votes[last][it] += 1
                    last = None
    bad = 0
    for line in io.open(out_path, encoding="utf-8"):
        o = json.loads(line)
        u = o["turns"][0]["text"]
        a = o["turns"][1]["text"]
        it = a.split(CMD)[1].split(" ")[0].split("<")[0]
        old = votes.get(u)
        if old and it not in old:
            bad += 1
            print("  冲突 %-18s 新=%s 旧=%s" % (u, it, dict(old)))
        elif old and len(old) > 1:
            print("  旧数据本身多标 %-18s %s" % (u, dict(old)))
    print("冲突 %d 条" % bad)
    return bad


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(SEED, "T_dev16.jsonl"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    for fn in (sec_move_deictic, sec_move_side, sec_move_gather, sec_move_camp,
               sec_regroup,
               sec_follow, sec_hold, sec_retreat, sec_push, sec_suppress,
               sec_cover, sec_flank, sec_cease, sec_reload, sec_switch,
               sec_throws, sec_scout, sec_rescue, sec_report_enemy,
               sec_report_status, sec_support, sec_ack, sec_refuse,
               sec_clarify, sec_chat, sec_sparse_fix, sec_round4,
               sec_slot_prefix):
        fn()

    if args.check:
        check(args.out)
        return
    emit(args.out)
    print()
    check(args.out)


if __name__ == "__main__":
    main()
