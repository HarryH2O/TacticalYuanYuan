# -*- coding: utf-8 -*-
"""check_phrasebook_cov.py —— 统计短语表在训练语料上的覆盖率。

## 为什么单独有一个脚本

`bench/report.py` 的图 2 要画「短语表命中 / 走模型」的拆解，其中语料那根柱子
用的是**固定数字**（28231 轮里命中 10730 轮）。写死数字的好处是出图不依赖
语料文件、`--reuse` 也能重画；坏处是没人知道它怎么来的、改语料后会不会过期。

这个脚本就是那个数字的来源：它按 `BotPhrasebook` 的**真实查找逻辑**重算一遍，
输出结果可直接贴回 `bench/report.py:fig2_coverage()` 的两行常量。

## 必须和 Java 侧对齐的两件事

1. **状态前缀要剥掉**：`[血45 弹8]你弹药还有几匣` 查表时用的是 `你弹药还有几匣`
   （`BotPhrasebook.normalize()`）。
2. **句末语气词回落**：`撤了` / `撤吧` 会剥一层再查 `撤`
   （`BotPhrasebook.lookup()`，且剥完至少剩 2 字）。

少做任何一条都会低估覆盖率 —— 只做第 1 条会得到 38.0%（10723 轮），
两条都做才是 38.0%（10730 轮）；差异虽小，但口径必须与线上一致。

## 两个口径的区别

- **全部轮次**：语料里所有 user 轮，代表「长会话中途」的命中率。
- **首轮**：每个样本的第一句，代表「玩家刚开口」的命中率 —— 线上最常见的就是这一种，
  所以它比全部轮次高不少（48.5% vs 38.0%）。对外引用时要说清楚是哪个口径。

用法：
    python tools/check_phrasebook_cov.py
    python tools/check_phrasebook_cov.py --corpus corpus/merged/tactical_v16.jsonl
"""
import argparse
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_BOOK = os.path.join(
    ROOT, "java", "src", "main", "resources", "tcb_phrasebook.txt")
DEFAULT_CORPUS = os.path.join(ROOT, "corpus", "merged", "tactical_v16.jsonl")

# 与 BotPhrasebook.lookup() 的回落字符集保持一致
TAIL_PARTICLES = "了吧啊呀哦嘛"


def load_book(path):
    """读短语表，只取第一列（短语），与 BotPhrasebook 的 map key 一致。"""
    keys = set()
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            t1 = line.find("\t")
            if t1 <= 0:
                continue
            t2 = line.find("\t", t1 + 1)
            if t2 < 0:
                continue
            # 回复为空的行 Java 侧会丢弃（reps.isEmpty()），这里同样跳过
            if not line[t2 + 1:]:
                continue
            keys.add(line[:t1])
    return keys


def normalize(text):
    """剥掉 [血N 弹M] 前缀与首尾空白，同 BotPhrasebook.normalize()。"""
    if not text:
        return ""
    u = text.strip()
    if u.startswith("["):
        rb = u.find("]")
        if rb > 0:
            u = u[rb + 1:].strip()
    return u


def lookup(keys, text):
    """同 BotPhrasebook.lookup()：精确命中，或剥一层句末语气词后再命中。"""
    u = normalize(text)
    if not u:
        return False
    if u in keys:
        return True
    n = len(u)
    if n >= 3 and u[-1] in TAIL_PARTICLES and u[:n - 1] in keys:
        return True
    return False


def scan(keys, corpus):
    tot = hit = 0
    first_tot = first_hit = 0
    with io.open(corpus, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for i, turn in enumerate(obj.get("turns", [])):
                if turn.get("role") != "user":
                    continue
                ok = lookup(keys, turn.get("text", ""))
                tot += 1
                hit += ok
                if i == 0:
                    first_tot += 1
                    first_hit += ok
    return tot, hit, first_tot, first_hit


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default=DEFAULT_BOOK)
    ap.add_argument("--corpus", default=DEFAULT_CORPUS)
    args = ap.parse_args()

    for p in (args.book, args.corpus):
        if not os.path.isfile(p):
            print("找不到文件：%s" % p, file=sys.stderr)
            return 1

    keys = load_book(args.book)
    tot, hit, first_tot, first_hit = scan(keys, args.corpus)

    print("短语表      %d 条  %s" % (len(keys), os.path.basename(args.book)))
    print("语料        %s" % os.path.basename(args.corpus))
    print("全部轮次    %d 轮，命中 %d 轮 = %.1f%%" % (tot, hit, pct(hit, tot)))
    print("首轮        %d 条，命中 %d 条 = %.1f%%" % (first_tot, first_hit,
                                                 pct(first_hit, first_tot)))
    print()
    print("贴回 bench/report.py:fig2_coverage() 用「全部轮次」口径：")
    print("    corpus_total, corpus_hit = %d, %d" % (tot, hit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
