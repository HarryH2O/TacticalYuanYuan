# -*- coding: utf-8 -*-
"""gen_enemy_loc.py —— 补齐「敌人/人在哪」这类**通用方位询问**的语料。

为什么需要单独补：
  v3/v4 的 REPORT_ENEMY 样本几乎全是「高台有人吗」「低地有几个」这种**带地标**的问法
  （352 种说法里只有 1 条含「在哪」）。模型因此没见过「敌人在哪」这个形态，
  实测把它错判成 REQUEST_SUPPORT。这是覆盖率缺口，不是模型能力问题。

  本脚本专门生成：
    user   = 通用方位询问（不带地标，或带方位限定）
    assistant = 方位 + 数量 + 距离的报点，<cmd>REPORT_ENEMY

用法：
    python tools/gen_enemy_loc.py --out corpus/seed/S_enemyloc.jsonl --target 420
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

SEP, CMD, EOS = "<sep>", "<cmd>", "<eos>"

DIRS = [u"东", u"南", u"西", u"北", u"东北", u"东南", u"西北", u"西南",
        u"前", u"后", u"左", u"右"]
COUNTS = [u"一", u"两", u"三", u"多"]
DISTS = [u"近", u"中", u"远"]

# 通用询问（不带地标）—— 这是之前完全缺失的形态
GENERIC_USERS = [
    u"敌人在哪", u"敌人在哪呢", u"敌人在哪里", u"敌人呢", u"人呢",
    u"人在哪", u"人在哪呢", u"哪有敌人", u"哪里有敌人", u"哪有啊",
    u"敌人在什么位置", u"敌人什么位置", u"敌人在哪个方向", u"敌人哪个方向",
    u"人在哪个方向", u"对面在哪", u"对面人呢", u"对面在什么位置",
    u"他们人在哪", u"他们人在哪呢", u"他们在哪", u"他们什么位置",
    u"敌人现在在哪", u"敌人都在哪", u"人都去哪了", u"人跑哪去了",
    u"看到人没有", u"看到敌人没", u"看见人了吗", u"看见敌人了吗",
    u"有人吗", u"有敌人吗", u"周围有人吗", u"周围安全吗",
    u"附近有人没", u"附近有敌人没", u"这附近有人吗", u"边上有人吗",
    u"报个点", u"报点", u"报下位置", u"报个方位", u"说个方向",
    u"敌人往哪走了", u"他们往哪边去了", u"人往哪边跑了",
    u"还有敌人吗", u"还剩敌人吗", u"敌人还剩几个", u"对面还剩几个",
    u"几个敌人", u"多少人", u"对面几个人", u"来了几个",
    u"敌人在哪边", u"人在哪边", u"哪边有人", u"哪边有敌人",
    u"哪个方向有人", u"哪个方向有敌人", u"哪个方向",
    u"敌人离多远", u"人离多远", u"多远", u"敌人近不近",
]

# 带方位限定的询问
DIR_USERS = [
    u"{dir}边有人吗", u"{dir}边有敌人吗", u"{dir}面有人吗", u"{dir}面有敌人没",
    u"{dir}边什么情况", u"{dir}边咋样", u"{dir}边有动静吗", u"{dir}边安全吗",
    u"{dir}边几个", u"{dir}边有多少人",
]

# 回复模板：(方位, 数量, 距离) 的三种口语顺序
REPLY_TMPL = [
    u"{dir}边{cnt}个，{dist}",
    u"{dir}边有{cnt}个，{dist}",
    u"{cnt}个在{dir}边，{dist}",
    u"{dir}，{cnt}个，{dist}",
    u"{cnt}个，{dir}边，{dist}",
    u"{dir}边{cnt}个，距离{dist}",
    u"{dir}那边{cnt}个，{dist}",
    u"{cnt}个，在{dir}边，{dist}",
]


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "corpus", "seed", "S_enemyloc.jsonl"))
    ap.add_argument("--target", type=int, default=420)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)

    users = list(GENERIC_USERS)
    for t in DIR_USERS:
        for d in DIRS:
            users.append(t.replace(u"{dir}", d))
    users = list(dict.fromkeys(users))
    print(u"通用方位询问说法：%d 条" % len(users))

    # 每种 (方位,数量,距离) 组合
    combos = [(d, c, ds) for d in DIRS for c in COUNTS for ds in DISTS]
    rng.shuffle(combos)

    records = []
    ci = 0
    # 带方位限定的询问：回复必须用**同一个方位**，否则语义错位
    dir_users = []
    for t in DIR_USERS:
        for d in DIRS:
            dir_users.append((t.replace(u"{dir}", d), d))
    rng.shuffle(dir_users)
    for u, d in dir_users:
        if len(records) >= args.target:
            break
        c = COUNTS[rng.randrange(len(COUNTS))]
        ds = DISTS[rng.randrange(len(DISTS))]
        tmpl = REPLY_TMPL[rng.randrange(len(REPLY_TMPL))]
        reply = tmpl.format(dir=d, cnt=c, dist=ds)
        if 1 <= len(reply) <= 30:
            records.append((u, reply, d, c, ds))

    # 通用询问（不带地标）：自由组合方位
    gen_users = list(GENERIC_USERS)
    rng.shuffle(gen_users)
    for u in gen_users:
        if len(records) >= args.target:
            break
        d, c, ds = combos[ci % len(combos)]
        ci += 1
        tmpl = REPLY_TMPL[rng.randrange(len(REPLY_TMPL))]
        reply = tmpl.format(dir=d, cnt=c, dist=ds)
        if 1 <= len(reply) <= 30:
            records.append((u, reply, d, c, ds))

    rng.shuffle(records)

    errs = []
    for i, (u, r, d, c, ds) in enumerate(records, 1):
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
        for i, (u, r, d, c, ds) in enumerate(records, 1):
            row = {
                "id": "SEED-ELOC-%06d" % i,
                "turns": [
                    {"role": "user", "text": u},
                    {"role": "assistant",
                     "text": u"%s%s%sREPORT_ENEMY 方位%s 数量%s 距离%s%s"
                             % (r, SEP, CMD, d, c, ds, EOS)},
                ],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(u"写出 %s 共 %d 条" % (args.out, len(records)))
    print(u"样例：")
    for u, r, d, c, ds in records[:8]:
        print(u"  %-16s -> %s" % (u, r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
