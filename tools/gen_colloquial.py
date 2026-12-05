# -*- coding: utf-8 -*-
"""gen_colloquial.py —— 补「玩家真的会说、但语料里一条都没有」的口语战术说法。

问题（ChatBenchmark 10 轮会话实测，sft_v14 + 短语表）：
    打他们   -> ACK         语料里 **0 条**
    谁还有烟 -> REPORT_ENEMY 语料里 **0 条**
    跟我上   -> ACK         语料里 **1 条**（不足 3 条，进不了短语表）

这三句都是最基础的口语战术指令，不是长尾。前面的语料工程一直在补「生僻说法」
（`压住西南`、`烟封东北`），反而漏掉了最高频的代词式/疑问式口语：
  * `打他们` / `揍他` —— 用代词指代上文敌人，模型没有「他们=敌人」这个先验
  * `谁还有烟` / `有烟吗` —— 疑问句形式要烟，语料里只有祈使句 `扔个烟`
  * `跟我上` / `跟上我` —— 第一人称祈使，语料里只有 `冲`/`往前压` 这类无人称

做法与 gen_short_tac.py 一致：**只补语料里不存在的说法**。
已存在的说法一律不动 —— 它们当前的标签是旧语料的多数票，改了就制造新冲突，
20M 模型只能学平均，必然更差。

用法：
    python tools/gen_colloquial.py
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
SEED = os.path.join(ROOT, "corpus", "seed")
MERGED = os.path.join(ROOT, "corpus", "merged")
SEP, CMD, EOS = "<sep>", "<cmd>", "<eos>"

PREFIX = re.compile(r"^\[[^\]]*\]\s*")
CMD_RE = re.compile(r"<cmd>([A-Z_]+)")

# 每个说法至少要有的样本数。短语表要求「首轮 >=3 次」，语料侧对齐这个门槛：
# 少于 3 条的说法在短语表里根本进不去，等于没补（`跟我上` 原先只有 1 条）。
MIN_SAMPLES = 3

# (user, reply, cmd)  —— reply 与既有语料同节奏：战术播报 2-6 字
# 每个说法给 3 条不同回复，避免短语表退化成单句复读。
PAIRS = [
    # ---------------- SUPPRESS 压制：代词式「打他们」 ----------------
    (u"打他们", u"压上了", u"SUPPRESS"),
    (u"打他们", u"打着呢", u"SUPPRESS"),
    (u"打他们", u"火力压住", u"SUPPRESS"),
    (u"打他", u"打了", u"SUPPRESS"),
    (u"打他", u"压着打", u"SUPPRESS"),
    (u"打他", u"锁住了", u"SUPPRESS"),
    (u"揍他们", u"揍上了", u"SUPPRESS"),
    (u"揍他们", u"压着揍", u"SUPPRESS"),
    (u"揍他们", u"打上了", u"SUPPRESS"),
    (u"打那帮人", u"压住了", u"SUPPRESS"),
    (u"打那帮人", u"火力盖住", u"SUPPRESS"),
    (u"打那帮人", u"打上了", u"SUPPRESS"),
    (u"开火打他们", u"开火了", u"SUPPRESS"),
    (u"开火打他们", u"压着开火", u"SUPPRESS"),
    (u"开火打他们", u"火力跟上", u"SUPPRESS"),
    (u"压制他们", u"压住了", u"SUPPRESS"),
    (u"压制他们", u"火力压上", u"SUPPRESS"),
    (u"压制他们", u"压着呢", u"SUPPRESS"),
    (u"别让他们露头", u"压住了", u"SUPPRESS"),
    (u"别让他们露头", u"不让他抬头", u"SUPPRESS"),
    (u"别让他们露头", u"封着呢", u"SUPPRESS"),

    # ---------------- THROW_SMOKE 烟雾：疑问式「谁还有烟」 ----------------
    (u"谁还有烟", u"我这有", u"THROW_SMOKE"),
    (u"谁还有烟", u"我还有一根", u"THROW_SMOKE"),
    (u"谁还有烟", u"我来扔", u"THROW_SMOKE"),
    (u"有烟吗", u"有，扔哪", u"THROW_SMOKE"),
    (u"有烟吗", u"还有，说地方", u"THROW_SMOKE"),
    (u"有烟吗", u"有，我封", u"THROW_SMOKE"),
    (u"还有烟吗", u"有", u"THROW_SMOKE"),
    (u"还有烟吗", u"还剩一根", u"THROW_SMOKE"),
    (u"还有烟吗", u"有，我扔", u"THROW_SMOKE"),
    (u"给我个烟", u"给你", u"THROW_SMOKE"),
    (u"给我个烟", u"扔你脚下", u"THROW_SMOKE"),
    (u"给我个烟", u"接着", u"THROW_SMOKE"),
    (u"来根烟", u"来了", u"THROW_SMOKE"),
    (u"来根烟", u"给你扔了", u"THROW_SMOKE"),
    (u"来根烟", u"脚下", u"THROW_SMOKE"),
    (u"烟呢", u"这就扔", u"THROW_SMOKE"),
    (u"烟呢", u"马上封", u"THROW_SMOKE"),
    (u"烟呢", u"扔了", u"THROW_SMOKE"),
    (u"没烟了", u"我扔", u"THROW_SMOKE"),
    (u"没烟了", u"我封一个", u"THROW_SMOKE"),
    (u"没烟了", u"我这有", u"THROW_SMOKE"),
    (u"烟没了", u"我补", u"THROW_SMOKE"),
    (u"烟没了", u"我来扔", u"THROW_SMOKE"),
    (u"烟没了", u"还有，我封", u"THROW_SMOKE"),

    # ---------------- PUSH 推进：第一人称祈使「跟我上」 ----------------
    (u"跟我上", u"跟上了", u"PUSH"),
    (u"跟我上", u"我跟你", u"PUSH"),
    (u"跟我上", u"上了", u"PUSH"),
    (u"跟我冲", u"冲了", u"PUSH"),
    (u"跟我冲", u"跟着你", u"PUSH"),
    (u"跟我冲", u"我上", u"PUSH"),
    (u"跟我来", u"来了", u"PUSH"),
    (u"跟我来", u"跟上", u"PUSH"),
    (u"跟我来", u"我跟着", u"PUSH"),
    (u"跟上我", u"跟上了", u"PUSH"),
    (u"跟上我", u"跟紧", u"PUSH"),
    (u"跟上我", u"来了", u"PUSH"),
    (u"跟紧我", u"跟紧了", u"PUSH"),
    (u"跟紧我", u"贴着你", u"PUSH"),
    (u"跟紧我", u"来了", u"PUSH"),
    (u"跟我走", u"走了", u"PUSH"),
    (u"跟我走", u"跟着", u"PUSH"),
    (u"跟我走", u"来了", u"PUSH"),
    (u"一起上", u"一起", u"PUSH"),
    (u"一起上", u"上了", u"PUSH"),
    (u"一起上", u"我配合你", u"PUSH"),
    (u"都跟我上", u"都上了", u"PUSH"),
    (u"都跟我上", u"全跟上", u"PUSH"),
    (u"都跟我上", u"走了", u"PUSH"),
    (u"你跟我上", u"我跟你", u"PUSH"),
    (u"你跟我上", u"上了", u"PUSH"),
    (u"你跟我上", u"跟上了", u"PUSH"),
]


def load_existing_users(src):
    """统计**最终语料**里每个 user 说法有多少次首轮出现（剥掉状态前缀）。

    只读最后一份 merged 语料，不读 seed、不读历史版本：
      * seed 与 merged 会重复计数（同一句话在 seed 里一次、merged 里又一次）；
      * `tactical_v*.jsonl` 全读会把 v1..v12 累加，`跟我上` 统计成 13 条，
        而 v12 里实际只有 1 条 —— 缺口被历史版本掩盖，补语料直接补空。

    只统计**首轮**（`i == 0`）：短语表也按首轮计数（第 3-9 轮的 `撤` 不算数），
    两边口径必须一致，否则生成器以为够了、短语表仍然进不去。
    """
    seen = collections.Counter()
    with io.open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            turns = d.get("turns", [])
            if not turns or turns[0].get("role") != "user":
                continue
            seen[PREFIX.sub("", turns[0].get("text") or "").strip()] += 1
    return seen


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(SEED, "T_colloquial.jsonl"))
    ap.add_argument("--src", default=os.path.join(MERGED, "tactical_v12.jsonl"),
                    help="基准语料；统计口径必须与短语表一致")
    args = ap.parse_args(argv)

    existing = load_existing_users(args.src)

    records = []
    dropped = collections.Counter()
    topped = collections.Counter()
    for u, r, it in PAIRS:
        have = existing.get(u, 0)
        if have >= MIN_SAMPLES:
            # 样本已经够：标签由旧语料多数票决定，这里再写一遍只会制造冲突。
            dropped[it] += 1
            continue
        if have:
            topped[it] += 1
        records.append((u, r, it))

    out = []
    for i, (u, r, it) in enumerate(records, 1):
        out.append({
            "id": "SEED-COLLOQ-%04d" % i,
            "turns": [
                {"role": "user", "text": u},
                {"role": "assistant", "text": "%s%s%s%s%s" % (r, SEP, CMD, it, EOS)},
            ],
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for d in out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    by_intent = collections.Counter(it for _, _, it in records)
    print("基准 %s" % os.path.basename(args.src))
    print("写入 %d 条 -> %s" % (len(out), os.path.relpath(args.out, ROOT)))
    print("  意图分布：%s" % dict(by_intent))
    if topped:
        print("  原有不足 %d 条、本次补齐：%s" % (MIN_SAMPLES, dict(topped)))
    if dropped:
        print("  已足量而跳过（按旧标签）：%s" % dict(dropped))


if __name__ == "__main__":
    main()
