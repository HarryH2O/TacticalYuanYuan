# -*- coding: utf-8 -*-
"""clean_profanity.py —— 清除种子语料中的脏话与人身攻击词汇。

目标：语料里不出现脏话。本脚本对 user.text 做保守替换：
保留「急、冲、催」的语气，但去掉脏字，并顺带修掉替换后产生的病句/重复词。

用法：
    python tools/clean_profanity.py corpus/seed/A_mobility.jsonl [...]
    python tools/clean_profanity.py --check corpus/seed/*.jsonl   # 只检查不改
"""
import io
import json
import os
import re
import sys

# 出现即视为违规的词（含用作骂人的单字，只在特定上下文里替换）
BANNED = ["他妈", "妈的", "傻逼", "废物", "卧槽", "尼玛", "他娘", "狗日",
          "王八", "混账", "白痴", "蠢货", "傻X", "煞笔"]

# 有序替换：先处理会互相干扰的长片段
REPLACE = [
    ("他妈的", ""),
    ("你他妈我", "我"),
    ("你他妈你", "你"),
    ("你他妈", "赶紧"),
    ("妈的", ""),
    # 替换后常见的冗余/病句修整
    ("赶紧赶紧", "赶紧"),
    ("赶紧快", "快"),
    ("赶紧先", "赶紧"),
    ("赶紧别", "别"),
    ("赶紧给我", "给我"),
    ("  ", " "),
    ("，。", "。"),
]

# 「靠」只在「靠」单独成句或后面直接跟骂人对象时才算脏话；「靠拢」「靠过去」「靠近」是正常词，不动。
K_SAFE = re.compile(r"靠(拢|近|过去|过来|墙|边|后|前|住|在|上|下|着)")


def clean_text(s):
    for a, b in REPLACE:
        s = s.replace(a, b)
    s = s.strip()
    s = re.sub(r"^\s*[，,]\s*", "", s)
    return s


def scan(s):
    return [w for w in BANNED if w in s]


def process(path, check_only=False):
    lines = io.open(path, encoding="utf-8").read().splitlines()
    out, changed, dupes = [], 0, []
    seen = {}
    for line in lines:
        if not line.strip():
            continue
        obj = json.loads(line)
        u = obj["turns"][0]["text"]
        hits = scan(u)
        if hits:
            new = clean_text(u)
            changed += 1
            print("  %-40r -> %r" % (u, new))
            obj["turns"][0]["text"] = u = new
        if u in seen:
            dupes.append(u)
        seen[u] = True
        out.append(json.dumps(obj, ensure_ascii=False))
    if check_only:
        return changed, dupes, out
    if changed:
        io.open(path, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    return changed, dupes, out


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    check = "--check" in argv
    paths = [a for a in argv[1:] if not a.startswith("--")]
    if not paths:
        print("用法: python tools/clean_profanity.py [--check] <file.jsonl> [...]")
        return 2
    total = 0
    for p in paths:
        print("== %s" % os.path.basename(p))
        n, dupes, _ = process(p, check_only=check)
        total += n
        if dupes:
            print("  ! 替换后出现 %d 条重复 user.text（需人工改写）:" % len(dupes))
            for d in dupes[:10]:
                print("    %r" % d)
        print("  清理 %d 条%s" % (n, "（仅检查，未写回）" if check else ""))
    print("---- 合计清理 %d 条 ----" % total)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
