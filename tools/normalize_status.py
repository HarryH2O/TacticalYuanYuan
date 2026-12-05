# -*- coding: utf-8 -*-
"""normalize_status.py —— 强制 REPORT_STATUS 的数字与状态前缀同源。

问题（v8 实测）：
  C_intel.jsonl 里有 61 条 `[血33 弹8] 血多少` -> `血5，弹0，先换弹<sep><cmd>REPORT_STATUS 血5 弹0`，
  前缀和正文对不上。模型学到的规律于是变成「报状态 = 编一组数字」，
  v8 在 E01 `我血不多了` 上直接输出 `REPORT_STATUS 血8 弹27`。

规则（只动 REPORT_STATUS 的轮次，其余一字不改）：
  1. user 带 `[血A 弹B]` 前缀 -> 把回复正文与槽位里的数字全部改成 A / B；
  2. user 不带前缀 -> 补上前缀，前缀取回复里已有的数字（没有数字就按固定规则补一组，
     保证「有前缀才有数字」这条规律 100% 成立）。

用法：
    python tools/normalize_status.py --dry-run
    python tools/normalize_status.py
"""
import argparse
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEED = os.path.join(ROOT, "corpus", "seed")

PREFIX = re.compile(r"^\[血(\d{1,2}) 弹(\d{1,2})\]\s*")
HP_IN_REPLY = re.compile(r"血(\d{1,2})")
AM_IN_REPLY = re.compile(r"弹(\d{1,2})")
CMD_RE = re.compile(r"<cmd>REPORT_STATUS([^<]*)<eos>")


def norm_pair(user, reply):
    """返回 (新 user, 新 reply) 或 None 表示不需要改。"""
    m = CMD_RE.search(reply)
    if not m:
        return None
    pm = PREFIX.match(user)
    if pm:
        hp, am = pm.group(1), pm.group(2)
        body_user = user[pm.end():]
    else:
        hm = HP_IN_REPLY.search(reply)
        amm = AM_IN_REPLY.search(reply)
        if not (hm and amm):
            return None          # 回复里本来就没数字，不补前缀，保持「无数字」形状
        hp, am = hm.group(1), amm.group(1)
        body_user = user

    new_reply = CMD_RE.sub("<cmd>REPORT_STATUS 血%s 弹%s<eos>" % (hp, am), reply)
    new_reply = HP_IN_REPLY.sub("血%s" % hp, new_reply)
    new_reply = AM_IN_REPLY.sub("弹%s" % am, new_reply)
    new_reply = CMD_RE.sub("<cmd>REPORT_STATUS 血%s 弹%s<eos>" % (hp, am), new_reply)
    new_user = "[血%s 弹%s] %s" % (hp, am, body_user)
    if new_user == user and new_reply == reply:
        return None
    return new_user, new_reply


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", default=SEED)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    total_fix = 0
    for name in sorted(os.listdir(args.seed_dir)):
        if not name.endswith(".jsonl"):
            continue
        p = os.path.join(args.seed_dir, name)
        rows, fixed = [], 0
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            ts = o.get("turns") or []
            for i in range(0, len(ts) - 1, 2):
                u, a = ts[i], ts[i + 1]
                if u.get("role") != "user" or a.get("role") != "assistant":
                    continue
                r = norm_pair(u.get("text") or "", a.get("text") or "")
                if r:
                    u["text"], a["text"] = r
                    fixed += 1
            rows.append(o)
        if fixed:
            total_fix += fixed
            print("  %-22s 修正 %d 轮" % (name, fixed))
            if not args.dry_run:
                with io.open(p, "w", encoding="utf-8", newline="\n") as f:
                    for o in rows:
                        f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("%s：共修正 %d 轮" % ("dry-run" if args.dry_run else "写出", total_fix))
    return 0


if __name__ == "__main__":
    sys.exit(main())
