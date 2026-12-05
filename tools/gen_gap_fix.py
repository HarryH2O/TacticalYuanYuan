# -*- coding: utf-8 -*-
"""gen_gap_fix.py —— 补齐 sft_v6 实测暴露的 4 类意图缺口。

sft_v6 实测 26/31 = 83.9%，失败项全部是「说法覆盖不足」而非模型能力问题：

  1. 报点 / 报个点        -> 被判 CLARIFY / REGROUP（v4 里只有 1 条样本）
  2. 没子弹了 / 打光了     -> 被判 CHAT（RELOAD 只有「换弹」这类正式说法）
  3. 救我 / 拉我一把       -> 被判 REFUSE（RESCUE 缺祈使短句形态）
  4. 回来 / 集合          -> REGROUP/RETREAT 边界模糊（这个保留，语义本来就重叠）

本脚本只生成 1/2/3 三类，每类给足说法变体。

用法：
    python tools/gen_gap_fix.py --out corpus/seed/T_gapfix.jsonl
"""
import argparse
import io
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SEP, CMD, EOS = "<sep>", "<cmd>", "<eos>"

DIRS = [u"东", u"南", u"西", u"北", u"东北", u"东南", u"西北", u"西南",
        u"前", u"后", u"左", u"右"]
COUNTS = [u"一", u"两", u"三", u"多"]
DISTS = [u"近", u"中", u"远"]

# ---- 1. 报点：请求报点（祈使/口语）----------------------------------------
REPORT_USERS = [
    u"报点", u"报个点", u"报下点", u"报一下点", u"报个位置", u"报下位置",
    u"报一下位置", u"报方位", u"报个方位", u"报一下方位", u"说个位置",
    u"说个方位", u"说下位置", u"给个方位", u"给个位置", u"说一下方位",
    u"说一下位置", u"指个方向", u"说个方向", u"给个方向", u"报个坐标",
    u"报一下坐标", u"坐标", u"报情况", u"报一下情况", u"说一下情况",
    u"汇报", u"汇报一下", u"汇报位置", u"汇报方位", u"赶紧报点",
    u"快报点", u"快点报", u"报啊", u"你倒是报啊", u"说话啊报点",
    u"人在哪报一下", u"报个敌人的位置", u"敌人位置报一下",
]
REPORT_REPLY = [
    u"{dir}边{cnt}个，{dist}",
    u"{dir}边有{cnt}个，{dist}",
    u"{cnt}个在{dir}边，{dist}",
    u"{dir}，{cnt}个，{dist}",
    u"{cnt}个，{dir}边，{dist}",
]

# ---- 2. 没子弹：换弹需求（口语化）------------------------------------------
RELOAD_USERS = [
    u"没子弹了", u"子弹没了", u"子弹打光了", u"弹打光了", u"打空了",
    u"我打空了", u"弹匣空了", u"没弹了", u"我子弹不够", u"子弹不够了",
    u"要换弹", u"我得换弹", u"换弹", u"换弹夹", u"换个弹匣", u"装弹",
    u"我装个弹", u"补子弹", u"我得补弹", u"弹药没了", u"没弹药了",
    u"我这边没弹了", u"打光了我", u"我子弹见底了", u"弹快没了",
    u"子弹快用完了", u"我要没子弹了", u"没子弹了怎么办",
]
RELOAD_REPLY = [
    u"我换弹，你掩护", u"换弹中，帮我看着", u"我补弹，你顶一下",
    u"弹空了，我装一下", u"我换弹夹，等我两秒", u"换弹，你先顶着",
    u"我装弹，别让人过来", u"补弹中，你看着点", u"我换弹，马上好",
    u"弹打光了，我装一下",
]

# ---- 3. 求救：祈使短句（RESCUE）-------------------------------------------
RESCUE_USERS = [
    u"救我", u"拉我", u"拉我一把", u"拉我一下", u"快来救我", u"快来拉我",
    u"我倒了", u"我倒下了", u"我倒地上了", u"我躺了", u"我不行了",
    u"我要死了", u"我快没了", u"救命", u"救命啊", u"帮帮我", u"帮我一把",
    u"我被打倒了", u"来拉一下", u"过来拉我", u"过来救我", u"快点来救我",
    u"我被击倒了", u"我倒这了", u"我倒这儿了", u"扶我一把", u"扶一下",
    u"别丢下我", u"拉起来", u"把我拉起来",
]
RESCUE_REPLY = [
    u"来了，撑住", u"我这就过去", u"别动，我过来拉你", u"撑一下，我到了",
    u"我过来了，等我", u"马上到，你别动", u"我这就来，挺住",
    u"来了，你别松手", u"我到了，拉你起来", u"撑住，我马上到",
    u"来了来了，别急", u"我过去，你等着",
]


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "corpus", "seed", "T_gapfix.jsonl"))
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    records = []  # (user, reply, cmd)

    # 1) 报点：每个说法配 2 条不同方位组合
    combos = [(d, c, ds) for d in DIRS for c in COUNTS for ds in DISTS]
    rng.shuffle(combos)
    ci = 0
    for u in REPORT_USERS:
        for _ in range(2):
            d, c, ds = combos[ci % len(combos)]
            ci += 1
            tmpl = REPORT_REPLY[rng.randrange(len(REPORT_REPLY))]
            r = tmpl.format(dir=d, cnt=c, dist=ds)
            records.append((u, r, u"REPORT_ENEMY 方位%s 数量%s 距离%s" % (d, c, ds)))

    # 2) 换弹：每个说法 1 条
    for u in RELOAD_USERS:
        r = RELOAD_REPLY[rng.randrange(len(RELOAD_REPLY))]
        records.append((u, r, u"RELOAD"))

    # 3) 求救：每个说法 1 条
    for u in RESCUE_USERS:
        r = RESCUE_REPLY[rng.randrange(len(RESCUE_REPLY))]
        records.append((u, r, u"RESCUE 目标队友"))

    rng.shuffle(records)

    # 自检
    errs = []
    for i, (u, r, cmd) in enumerate(records, 1):
        if not (2 <= len(u) <= 30):
            errs.append(u"#%d user 长度 %d: %s" % (i, len(u), u))
        if not (1 <= len(r) <= 30):
            errs.append(u"#%d 回复长度 %d: %s" % (i, len(r), r))
        for s in (u, r):
            if any(ch in s for ch in u"<>|\n"):
                errs.append(u"#%d 含非法字符: %s" % (i, s))
    if errs:
        for e in errs[:10]:
            print(u"FAIL " + e)
        raise RuntimeError(u"自检失败 %d 处" % len(errs))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for i, (u, r, cmd) in enumerate(records, 1):
            row = {
                "id": "SEED-GAP-%06d" % i,
                "turns": [
                    {"role": "user", "text": u},
                    {"role": "assistant",
                     "text": u"%s%s%s%s%s" % (r, SEP, CMD, cmd, EOS)},
                ],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(u"写出 %s 共 %d 条" % (args.out, len(records)))
    print(u"  报点 %d ｜ 换弹 %d ｜ 求救 %d"
          % (len(REPORT_USERS) * 2, len(RELOAD_USERS), len(RESCUE_USERS)))
    print(u"样例：")
    for u, r, cmd in records[:8]:
        print(u"  %-14s -> %-18s [%s]" % (u, r, cmd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
