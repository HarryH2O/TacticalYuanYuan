# -*- coding: utf-8 -*-
"""gen_chitchat2.py —— 用「配对源」生成闲聊语料（修正语义错位问题）。

与旧版 gen_chitchat.py 的区别（旧版已废弃，保留作参考）：
  旧版从 USERS_* 池抽一句 user、再从 CORES_* 池**独立**抽一句回复，
  两者毫无关联，于是出现「手枪好用还是冲锋好用」→「我话少，但你说的我都听着」
  这种语义错位的样本。用这种语料训练只会教模型胡答。

  本版从 `chitchat_pairs.PAIRS` 取显式的 (user, core) 配对，
  core 只跟这条 user 走，语义保证闭环；再用前导语/收尾语把长度凑到 10–30 字。

用法：
    python tools/gen_chitchat2.py --target 4000
    python tools/gen_chitchat2.py --out corpus/seed/E_chitchat.jsonl --seed 20261129
"""
import argparse
import io
import itertools
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from chitchat_pairs import PAIRS  # noqa: E402

SEP, CMD, EOS = "<sep>", "<cmd>", "<eos>"
ID_RE = re.compile(r"^[A-Z]+-[A-Z]+-\d{6}$")

# 与 check_seed.py 一致的归一化，用于近似重复判定
FILLER = u"啊呗呢呀啦嘛哦哈吧么的了"
PUNCT = u"，。！？、,.!?~ 　"

PROFANITY = [u"他妈", u"妈的", u"傻逼", u"煞笔", u"草泥", u"尼玛", u"滚蛋", u"废物",
             u"垃圾", u"去死", u"脑残", u"狗日", u"操你", u"你妈", u"TMD", u"nmsl"]
MILITARY = [u"火力压制", u"压制火力", u"侧翼包抄", u"战术迂回", u"阵地", u"交叉火力",
            u"掩护射击", u"战术协同", u"纵深", u"突击队", u"班组", u"作战", u"军事",
            u"战术动作", u"火力覆盖", u"弹幕", u"掩杀"]
OUT_OF_WORLD = [u"现实", u"真实世界", u"人工智能", u"模型", u"程序", u"公司", u"上班",
                u"手机", u"电脑", u"服务器"]

LANDMARKS = [u"高台", u"低地", u"楼梯", u"门口", u"房顶", u"洞口", u"隧道", u"桥",
             u"路口", u"广场", u"箱子", u"墙后", u"拐角", u"通道", u"开阔地",
             u"出生点", u"撤离点", u"补给点"]
DIRS = [u"东", u"南", u"西", u"北", u"东北", u"东南", u"西北", u"西南",
        u"前", u"后", u"左", u"右"]
WEAPONS = [u"步枪", u"狙", u"冲锋", u"手枪"]
WEAPON_PAIRS = [(a, b) for a in WEAPONS for b in WEAPONS if a != b]

# 前导语 / 收尾语：语义中立，可搭配任意 core
LEADS = [u"", u"", u"", u"说真的", u"我跟你讲", u"其实", u"话说", u"讲道理",
         u"反正", u"诶", u"那个", u"嗯", u"行啊", u"成", u"好嘞"]
TAILS = [u"", u"", u"", u"你放心", u"别急", u"你说呢", u"是吧", u"对吧",
         u"交给我", u"你看着办", u"慢慢来", u"不着急"]


def norm(text):
    for ch in PUNCT:
        text = text.replace(ch, "")
    return u"".join(c for c in text if c not in FILLER)


def banned_hits(text):
    hits = []
    for w in PROFANITY:
        if w in text:
            hits.append(u"脏话:" + w)
    for w in MILITARY:
        if w in text:
            hits.append(u"军事术语:" + w)
    for w in OUT_OF_WORLD:
        if w in text:
            hits.append(u"现实词:" + w)
    return hits


def expand_slots_pair(user_tpl, core_tpl):
    """把 user/core 里的占位符**联动**展开。

    关键：user 说「我往{dir}走」，core 也必须用**同一个** {dir}，
    否则会出现 user 说「往西北走」、回复说「你往右走」的错位。
    """
    if u"{" not in user_tpl and u"{" not in core_tpl:
        return [(user_tpl, core_tpl)]

    # {a}/{b} 成对出现：按武器对展开，保证 a != b
    if u"{a}" in user_tpl or u"{b}" in user_tpl:
        out = []
        for a, b in WEAPON_PAIRS:
            u = user_tpl.replace(u"{a}", a).replace(u"{b}", b)
            c = core_tpl.replace(u"{a}", a).replace(u"{b}", b)
            out.append((u, c))
        return out

    # 单槽位：找出两边用到的槽位名，用同一组值联动
    slot_vals = {
        u"weapon": WEAPONS,
        u"landmark": LANDMARKS,
        u"dir": DIRS,
    }
    used = [k for k in slot_vals if (u"{" + k + u"}") in user_tpl or (u"{" + k + u"}") in core_tpl]
    if not used:
        return [(user_tpl, core_tpl)]
    # 只处理单槽位（多槽位组合会让语料爆炸且没必要）
    key = used[0]
    out = []
    for v in slot_vals[key]:
        u = user_tpl.replace(u"{" + key + u"}", v)
        c = core_tpl.replace(u"{" + key + u"}", v)
        out.append((u, c))
    return out


def variants_for(core):
    """给 core 加前导/收尾，产出 10–30 字的候选。

    注意：如果 core 本身已经以某个前导语开头（比如 core="行，你往东走"），
    再拼一个 "行啊" 就会变成 "行啊，行，你往东走" 这种口吃。
    所以拼之前先检查 core 的前两字是否与前导语重复。
    """
    out = []
    for lead, tail in itertools.product(LEADS, TAILS):
        # 避免 "行啊，行，…" 这类重复
        if lead and core[:2] == lead[:2]:
            continue
        if lead and lead in core[:4]:
            continue
        parts = [p for p in (lead, core, tail) if p]
        s = u"，".join(parts)
        if 10 <= len(s) <= 30:
            out.append(s)
    # 去重但保序
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=u"生成 AI 队友闲聊语料（配对版）")
    ap.add_argument("--out", default=os.path.join(ROOT, "corpus", "seed", "E_chitchat.jsonl"))
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--max-per-pair", type=int, default=18,
                    help="每对 (user,core) 最多派生多少条，防止少量配对刷爆语料")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)

    # 1) 展开所有配对 -> (user, core_variant)，槽位联动
    items = []  # (topic, user, reply)
    for topic, pairs in PAIRS.items():
        for user_tpl, core_tpl in pairs:
            for user, core in expand_slots_pair(user_tpl, core_tpl):
                items.append((topic, user, core))
    print(u"配对展开：%d 条基础对" % len(items))

    # 2) 给每个 core 生成回复变体，按 user 分组后打散抽取
    by_user = {}
    for topic, user, core in items:
        by_user.setdefault((topic, user), []).append(core)

    records = []
    used_user = set()
    used_norm = set()

    keys = list(by_user)
    rng.shuffle(keys)
    for key in keys:
        topic, user = key
        # user 去重（精确 + 归一化近似）
        if user in used_user:
            continue
        nu = norm(user)
        if len(nu) >= 2 and nu in used_norm:
            continue

        cores = list(dict.fromkeys(by_user[key]))
        rng.shuffle(cores)
        cands = []
        for c in cores:
            cands.extend(variants_for(c))
        cands = list(dict.fromkeys(cands))
        if not cands:
            continue
        rng.shuffle(cands)
        take = cands[:args.max_per_pair]
        # 每对至少给 1 条，取到的变体均匀分布到不同 core 上更自然，这里直接随机
        for reply in take:
            records.append({"user": user, "head": reply, "topic": topic})
        used_user.add(user)
        if len(nu) >= 2:
            used_norm.add(nu)

    print(u"去重后可用 user：%d 条，派生 %d 条样本" % (len(used_user), len(records)))

    # 3) 截断或补齐到 target
    rng.shuffle(records)
    if len(records) > args.target:
        records = records[:args.target]
    elif len(records) < args.target:
        print(u"警告：候选只有 %d 条，少于目标 %d" % (len(records), args.target))

    # 4) 自检
    errs = []
    for i, rec in enumerate(records, 1):
        u, h = rec["user"], rec["head"]
        if not (2 <= len(u) <= 30):
            errs.append(u"#%d user 长度 %d: %s" % (i, len(u), u))
        if any(c in u for c in u"<>|\n"):
            errs.append(u"#%d user 含非法字符: %s" % (i, u))
        for x in banned_hits(u):
            errs.append(u"#%d user 含%s: %s" % (i, x, u))
        if not (10 <= len(h) <= 30):
            errs.append(u"#%d 正文长度 %d: %s" % (i, len(h), h))
        if any(c in h for c in u"<>|\n"):
            errs.append(u"#%d 正文含非法字符: %s" % (i, h))
        for x in banned_hits(h):
            errs.append(u"#%d 正文含%s: %s" % (i, x, h))
        if not any(u"\u4e00" <= c <= u"\u9fff" for c in h):
            errs.append(u"#%d 正文无汉字: %s" % (i, h))
    if errs:
        for e in errs[:20]:
            print(u"FAIL " + e)
        raise RuntimeError(u"自检失败 %d 处" % len(errs))

    # 5) 写出
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for i, rec in enumerate(records, 1):
            row = {
                "id": "SEED-CHAT-%06d" % i,
                "turns": [
                    {"role": "user", "text": rec["user"]},
                    {"role": "assistant",
                     "text": rec["head"] + SEP + CMD + u"CHAT" + EOS},
                ],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 6) 统计
    lens = sorted(len(r["head"]) for r in records)
    n = len(lens)
    b13 = sum(1 for x in lens if x <= 3)
    b49 = sum(1 for x in lens if 4 <= x <= 9)
    b10 = sum(1 for x in lens if 10 <= x <= 19)
    b20 = sum(1 for x in lens if 20 <= x <= 29)
    b40 = sum(1 for x in lens if x >= 30)
    print()
    print(u"写出 %s  共 %d 条" % (args.out, n))
    print(u"  正文长度 min %d ｜ p50 %d ｜ p90 %d ｜ max %d"
          % (lens[0], lens[n // 2], lens[int(n * 0.9)], lens[-1]))
    print(u"  1-3      %5d  %5.1f%%" % (b13, 100.0 * b13 / n))
    print(u"  4-9      %5d  %5.1f%%" % (b49, 100.0 * b49 / n))
    print(u"  10-19    %5d  %5.1f%%" % (b10, 100.0 * b10 / n))
    print(u"  20-29    %5d  %5.1f%%" % (b20, 100.0 * b20 / n))
    print(u"  >=30     %5d  %5.1f%%" % (b40, 100.0 * b40 / n))

    from collections import Counter
    tc = Counter(r["topic"] for r in records)
    print(u"  话题分布：" + u" ｜ ".join(u"%s %d" % (k, v) for k, v in tc.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
