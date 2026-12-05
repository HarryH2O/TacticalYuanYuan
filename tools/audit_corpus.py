# -*- coding: utf-8 -*-
"""audit_corpus.py —— 语料多样性 / 覆盖率审计。

不判对错（那是 check_seed.py 的活），只回答三个问题：
  1. 是不是在注水？—— 去掉状态前缀与语气词后，有多少条其实是同一句话。
  2. 口语够不够活？—— 字符 2-gram / 3-gram 的重复率，模板化的语料会非常高。
  3. 意图与槽位覆盖全不全？—— 24 意图 × 18 地点 × 12 方位 … 哪些组合一条都没有。

用法：
    python tools/audit_corpus.py corpus/seed/*.jsonl
    python tools/audit_corpus.py --verbose corpus/seed/A_mobility.jsonl
"""
import argparse
import io
import json
import os
import re
import sys
from collections import Counter

INTENTS = ["MOVE_TO", "FOLLOW", "HOLD", "REGROUP", "RETREAT", "PUSH", "COVER_ME",
           "SUPPRESS", "FLANK", "CEASE_FIRE", "RELOAD", "SWITCH_WEAPON",
           "THROW_SMOKE", "THROW_FLASH", "THROW_FRAG", "SCOUT", "RESCUE",
           "REPORT_ENEMY", "REPORT_STATUS", "REQUEST_SUPPORT", "ACK", "REFUSE",
           "CLARIFY", "CHAT"]
LANDMARKS = ["高台", "低地", "楼梯", "门口", "房顶", "洞口", "隧道", "桥", "路口",
             "广场", "箱子", "墙后", "拐角", "通道", "开阔地", "出生点", "撤离点", "补给点"]
DIRECTIONS = ["东", "南", "西", "北", "东北", "东南", "西北", "西南", "前", "后", "左", "右"]
COUNTS = ["一", "两", "三", "多"]
DISTANCES = ["近", "中", "远"]
TARGETS = ["我", "队友", "全体"]
WEAPONS = ["步枪", "狙", "冲锋", "手枪"]
CLARIFY_OBJECTS = ["地点", "目标", "方位", "指令"]

FILLER = "啊呗呢呀啦嘛哦哈吧么的了"
PUNCT = "，。！？、,.!?~ 　"
PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")


def base_text(text):
    """剥掉状态前缀、标点、语气词 —— 用于识别注水。"""
    t = PREFIX_RE.sub("", text)
    for ch in PUNCT:
        t = t.replace(ch, "")
    return "".join(ch for ch in t if ch not in FILLER)


def ngrams(text, n):
    t = base_text(text)
    if len(t) < n:
        return []
    return [t[i:i + n] for i in range(len(t) - n + 1)]


def audit(path, verbose=False):
    if not os.path.isfile(path):
        print("文件不存在: %s" % path)
        return None

    rows = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    if not rows:
        print("%s 无有效样本" % os.path.basename(path))
        return None

    bases = Counter()
    intents = Counter()
    slots_by_cat = {c: Counter() for c in ("地点", "方位", "数量", "距离", "目标", "武器")}
    clarify = Counter()
    bigram = Counter()
    trigram = Counter()
    replies = Counter()

    for r in rows:
        turns = r.get("turns") or []
        if len(turns) != 2:
            continue
        u = turns[0].get("text", "")
        a = turns[1].get("text", "")
        bases[base_text(u)] += 1
        for g in ngrams(u, 2):
            bigram[g] += 1
        for g in ngrams(u, 3):
            trigram[g] += 1

        if "<sep>" not in a:
            continue
        head, tail = a.split("<sep>", 1)
        replies[head] += 1
        body = tail[len("<cmd>"):-len("<eos>")] if tail.startswith("<cmd>") else ""
        parts = body.split()
        if not parts:
            continue
        intent = parts[0]
        intents[intent] += 1
        for s in parts[1:]:
            for cat in slots_by_cat:
                if s.startswith(cat) and len(s) > len(cat):
                    slots_by_cat[cat][s[len(cat):]] += 1
                    break
            else:
                if s in CLARIFY_OBJECTS:
                    clarify[s] += 1

    total = len(rows)
    uniq_base = len(bases)
    dup_bases = sum(v - 1 for v in bases.values() if v > 1)
    bi_uniq = len(bigram)
    tri_uniq = len(trigram)
    bi_total = sum(bigram.values()) or 1
    tri_total = sum(trigram.values()) or 1
    reply_uniq = len(replies)

    print("=" * 66)
    print("%s  %d 条" % (os.path.basename(path), total))
    print("  去重后独立句式      %d  (%.1f%%)  注水 %d 条"
          % (uniq_base, 100.0 * uniq_base / total, dup_bases))
    print("  2-gram 独立/总数    %d/%d  (%.1f%%)" % (bi_uniq, bi_total, 100.0 * bi_uniq / bi_total))
    print("  3-gram 独立/总数    %d/%d  (%.1f%%)" % (tri_uniq, tri_total, 100.0 * tri_uniq / tri_total))
    print("  assistant 回复种类  %d" % reply_uniq)

    missing_i = [i for i in INTENTS if i not in intents]
    print("  意图覆盖            %d/24%s"
          % (24 - len(missing_i), ("  缺: " + " ".join(missing_i)) if missing_i else ""))

    for cat, table in (("地点", LANDMARKS), ("方位", DIRECTIONS), ("数量", COUNTS),
                       ("距离", DISTANCES), ("目标", TARGETS), ("武器", WEAPONS)):
        seen = slots_by_cat[cat]
        missing = [v for v in table if v not in seen]
        print("  %s覆盖            %d/%d%s"
              % (cat, len(table) - len(missing), len(table),
                 ("  缺: " + " ".join(missing)) if missing else ""))

    if verbose:
        print("  --- 最高频句式（去前缀/语气词后）")
        for t, c in bases.most_common(12):
            if c > 1:
                print("      %2d× %s" % (c, t))
        print("  --- 最高频回复")
        for t, c in replies.most_common(10):
            print("      %2d× %s" % (c, t))
        print("  --- 意图分布")
        for i, c in intents.most_common():
            print("      %-16s %d" % (i, c))

    return {"total": total, "uniq_base": uniq_base, "dup": dup_bases,
            "bi_ratio": bi_uniq / bi_total, "tri_ratio": tri_uniq / tri_total,
            "missing_intents": missing_i}


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv[1:])

    worst = []
    for p in args.files:
        st = audit(p, args.verbose)
        if st:
            worst.append((p, st))

    if len(worst) > 1:
        print("=" * 66)
        print("汇总")
        tot = sum(s["total"] for _, s in worst)
        ub = sum(s["uniq_base"] for _, s in worst)
        print("  总条数 %d | 去重后 %d (%.1f%%)" % (tot, ub, 100.0 * ub / tot))
        bad = [os.path.basename(p) for p, s in worst
               if s["uniq_base"] / s["total"] < 0.80 or s["tri_ratio"] < 0.55]
        if bad:
            print("  ⚠ 疑似模板化/注水: %s" % " ".join(bad))
        else:
            print("  ✓ 多样性达标")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
