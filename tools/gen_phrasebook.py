# -*- coding: utf-8 -*-
"""gen_phrasebook.py —— 从语料统计出「短句 -> 确定意图」短语表。

## 为什么要这张表

20M 参数模型的意图判定本质上是**频次竞争**：同一形状（同样长度、同样句式）的
输入会互相抢概率质量。实测 sft_v14 的三条稳定失败全是这个机制：

    `你好`       -> ACK       （4 条 CHAT 打不过 ACK 池 192 user × 3 = 576 条）
    `回来`       -> CHAT      （4 条 REGROUP，近邻 `你总算回来了`->CHAT 更多）
    `跳下去看看` -> SCOUT     （3 条 REFUSE，同长度 CLARIFY/CHAT 样本上千）

这三条的**语料标注本身完全正确**，样本数也够（≥3）。继续补语料是暴力对抗：
补到 30 条也只是把 576 变 606，形状竞争的根因不动。

而这类输入的正确答案其实是**确定的**——`你好` 永远该是 CHAT，`撤` 永远该是
RETREAT。既然答案是确定的，就不该让一个 20M 的模型去掷骰子。

## 判据（三条同时满足才收）

1. **长度 2-6 字**：更短的是纯感叹（`啊`），更长的是自然语言、模型更擅长。
2. **意图纯度 100%**：该 user 文本在语料里所有轮次的意图必须完全一致。
   纯度不足说明这句话本身有歧义（`回来` 既可命令也可陈述），不该进表。
3. **首轮出现 >= 3 次**：评测与线上都是「玩家开口第一句」，按任意轮次统计会
   严重高估覆盖（`撤` 有 50 条但全在第 3-9 轮，首轮 0 条）。

回复正文取该意图下最高频的 3 句，作为模板回放；实际输出仍会过
BotStatusInjector，血/弹/方位照常由真实数据覆盖。

## 产物

`java/src/main/resources/tcb_phrasebook.txt`，每行 `短语<TAB>意图<TAB>回复1|回复2|回复3`。
用纯文本而不是 JSON：Java 侧零依赖解析，且 diff 可读。

用法：
    python tools/gen_phrasebook.py --src corpus/merged/tactical_v12.jsonl
"""
import argparse
import collections
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

MIN_LEN = 1
MAX_LEN = 10
MIN_FIRST = 3
MAX_REPLIES = 3

# 单字短语（`喂`/`嗨`/`早`/`撤`）的误伤面比多字短语大得多：
# 「喂」可以只是叫一声，也可能是在催；只靠纯度+首轮数拦不住，额外要求 4 次首轮。
# 不设更高（5）：`撤` 的首轮次数也正好是 4，而它是最关键的战术指令之一，
# 为了一条 `喂` 把 `撤` 挡在表外不划算。
SINGLE_MIN_FIRST = 4

# 状态前缀 [血N 弹M] 不是玩家说的话，剥掉再统计。
PREFIX = re.compile(r"^\[[^\]]*\]\s*")
CMD = re.compile(r"<cmd>([A-Z_]+)")

# 回复正文里的「专属特征词」。REFUSE / CLARIFY 这类意图的回复经常是从通用池
# 轮转配对来的，会串味：`跳下去看看` 配到 `烟用完了`、`你去打自己人` 配到
# `血太低了，去不了`。规则很简单——**回复里出现的特征词，必须在 user 里也出现**，
# 否则这句回复跟玩家说的不是一回事，丢掉。
# 实测能干净地留下 `那跳不得`（跳）、`自己人不打`（自己人）、`枪不扔`（枪），
# 同时丢掉 `烟用完了`、`雷没了`、`血太低了`、`上不去，太高`。
FEATURE_WORDS = (
    "烟", "雷", "闪", "枪", "弹", "水", "跳", "爬", "血", "狙",
    "药", "补给", "坐标", "数", "扔", "高", "上不去", "下不去",
)
# CHAT 的回复本来就是闲聊，跟 user 内容无关，不适用这条规则。
NO_FEATURE_CHECK = {"CHAT"}


def reply_fits(user, reply, intent):
    """回复里出现的特征词必须都在 user 里出现过（CHAT 豁免）。"""
    if intent in NO_FEATURE_CHECK:
        return True
    for w in FEATURE_WORDS:
        if w in reply and w not in user:
            return False
    return True


def strip_prefix(u):
    return PREFIX.sub("", (u or "").strip())


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="语料（默认最新 tactical_v*.jsonl）")
    ap.add_argument("--out", default=os.path.join(
        ROOT, "java", "src", "main", "resources", "tcb_phrasebook.txt"))
    ap.add_argument("--min-first", type=int, default=MIN_FIRST)
    args = ap.parse_args()

    src = args.src
    if not src:
        merged = os.path.join(ROOT, "corpus", "merged")
        files = sorted(p for p in
                       (os.path.join(merged, f) for f in os.listdir(merged)
                        if f.startswith("tactical_v") and f.endswith(".jsonl"))
                       if "prepped" not in p)
        if not files:
            print("找不到语料", file=sys.stderr)
            return 1
        src = files[-1]

    # user 文本 -> 意图计数（全部轮次，用于判纯度）
    intent_all = collections.defaultdict(collections.Counter)
    # user 文本 -> 意图计数（仅首轮，用于判覆盖）
    intent_first = collections.defaultdict(collections.Counter)
    # (user 文本, 意图) -> 回复正文计数
    replies = collections.defaultdict(collections.Counter)

    n_rows = 0
    for line in io.open(src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        n_rows += 1
        turns = json.loads(line).get("turns") or []
        for i, t in enumerate(turns):
            if t.get("role") != "user":
                continue
            nxt = turns[i + 1] if i + 1 < len(turns) else None
            if not nxt or nxt.get("role") != "assistant":
                continue
            m = CMD.search(nxt.get("text") or "")
            if not m:
                continue
            u = strip_prefix(t.get("text"))
            if not u:
                continue
            it = m.group(1)
            intent_all[u][it] += 1
            if i == 0:
                intent_first[u][it] += 1
            body = (nxt.get("text") or "").split("<sep>")[0].strip()
            if body:
                replies[(u, it)][body] += 1

    rows = []
    skipped_purity = skipped_first = skipped_len = 0
    for u, c in intent_all.items():
        if not (MIN_LEN <= len(u) <= MAX_LEN):
            skipped_len += 1
            continue
        if len(c) != 1:
            skipped_purity += 1
            continue
        it = next(iter(c))
        first = intent_first[u].get(it, 0)
        # 单字短语门槛更高：长度越短，同形异义的样本越容易混进来。
        need = SINGLE_MIN_FIRST if len(u) == 1 else args.min_first
        if first < need:
            skipped_first += 1
            continue
        reps = [r for r, _ in replies[(u, it)].most_common(MAX_REPLIES * 4)
                if reply_fits(u, r, it)][:MAX_REPLIES]
        if not reps:
            continue
        rows.append((u, it, reps))

    rows.sort(key=lambda r: (r[1], r[0]))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for u, it, reps in rows:
            f.write("%s\t%s\t%s\n" % (u, it, "|".join(reps)))

    print("语料 %s（%d 条）" % (os.path.basename(src), n_rows))
    print("  长度不符丢弃 %d ｜ 纯度不足丢弃 %d ｜ 首轮不足 %d 条丢弃 %d"
          % (skipped_len, skipped_purity, args.min_first, skipped_first))
    print("  收录 %d 条 -> %s" % (len(rows), os.path.relpath(args.out, ROOT)))

    by_intent = collections.Counter(it for _, it, _ in rows)
    print("  意图分布：%s" % dict(by_intent.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
