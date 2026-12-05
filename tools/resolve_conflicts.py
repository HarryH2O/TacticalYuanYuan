# -*- coding: utf-8 -*-
"""resolve_conflicts.py —— 用「多数票」消解交叉标签冲突（v5 语料工程的核心守卫）。

问题（check_label_conflict.py 已量化）：
  53 个 user 文本在语料里被标注成 >=2 个互斥意图。例如
    「弹打光了」 -> RELOAD(2) / RETREAT(1)
    「拉我一把」 -> RESCUE(2) / REQUEST_SUPPORT(1)
    「你还能打吗」-> REPORT_STATUS(39) / CHAT(1)
  20M 参数的小模型无法从同一句话学到两个答案，只能学平均 -> 必然猜错。
  实测意图准确率 56.7%，探针里「撤」->MOVE_TO、「别乱跑」->FOLLOW 都是这个原因。

修法：
  1. 全量扫 seed（排除已弃用的 E_chitchat），统计每个 user 文本的意图票数；
  2. 票数最高者即「canonical intent」；平票时按 INTENT_PRIOR 裁决（更具体的动作优先）；
  3. 生成 corpus/merged/user_intent.json（canonical 表）与 conflict_report.txt；
  4. mix_corpus.py 在混合时按此表过滤：**任何一轮的 (user, intent) 与 canonical 不符，
     整条样本丢弃**（多轮样本只要有一轮冲突就整条丢，避免破坏会话结构）。

为什么是丢整条而不是改标签：
  改标签等于我在替模型编答案，会把「旧语料本来错的」洗成「我以为是这样的」；
  丢弃只损失覆盖率，不会注入错误监督。冲突 user 通常都有同义替代说法保留下来。

用法：
    python tools/resolve_conflicts.py            # 生成 canonical 表 + 报告
    python tools/resolve_conflicts.py --report   # 只打印报告，不落盘
"""
import argparse
import collections
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEED = os.path.join(ROOT, "corpus", "seed")
MERGED = os.path.join(ROOT, "corpus", "merged")

SKIP = {"E_chitchat.jsonl"}

# 平票时的优先级：越靠前越「具体、可执行」，越靠后越「兜底」。
# 依据：小模型学具体动作的收益远大于学兜底闲聊。
INTENT_PRIOR = [
    "RESCUE", "THROW_FRAG", "THROW_FLASH", "THROW_SMOKE", "RELOAD",
    "SWITCH_WEAPON", "CEASE_FIRE", "RETREAT", "REGROUP", "COVER_ME",
    "SUPPRESS", "FLANK", "SCOUT", "HOLD", "FOLLOW", "PUSH", "MOVE_TO",
    "REQUEST_SUPPORT", "REPORT_ENEMY", "REPORT_STATUS", "REFUSE",
    "CLARIFY", "ACK", "CHAT",
]
PRIOR_RANK = {n: i for i, n in enumerate(INTENT_PRIOR)}

# 多数票会判错的少数情况 —— 显式钉死。
# 「在吗」「人呢」在 R_replay 里被基座标成 CHAT（4 票），压过了 ACK（2 票），
# 但玩家喊「人呢」是要 Bot 应声，必须是 ACK（行为是「回应」而不是「聊天」）。
OVERRIDE = {
    "在吗": "ACK", "在吗在吗": "ACK", "在不在": "ACK", "人呢": "ACK",
    "有人吗": "ACK", "有人么": "ACK", "哈喽": "ACK", "哈喽哈喽": "ACK",
    "喂": "ACK", "喂喂": "ACK", "喂喂喂": "ACK", "哎": "ACK", "嘿": "ACK",
    "回我一句": "ACK", "回个话": "ACK", "吱个声": "ACK", "吱一声": "ACK",
    "说点啥": "ACK", "你还好吗": "ACK", "好了没": "ACK", "吭一声": "ACK",
    "出声": "ACK", "说话": "ACK", "说句话": "ACK", "应一声": "ACK",
    "听见没": "ACK", "听得到吗": "ACK", "能听见吗": "ACK", "在么": "ACK",
    # v6：sft_v8 探针暴露的「单票误标」。这些 user 在旧语料里只出现 1-2 次，
    # 多数票机制把它们钉成了错标签，而正确标签在语料里根本不存在：
    #   冲上去 -> CLARIFY(1)   去那边 -> CLARIFY(2)   去楼上 -> CLARIFY(1)
    # v17：`去那边` 原本硬钉 MOVE_TO，与口径第 3 条（只有指示词无地标 -> CLARIFY）冲突，改回 CLARIFY。
    #   压住   -> COVER_ME(1)  换把枪 -> REFUSE(1)     扔个雷 -> REFUSE(2)
    #   摸过去 -> FLANK(1)     你还有弹吗 -> CHAT(1)
    # 这些是「唯一票数即真相」的反例，必须显式改判，否则短祈使句永远学不会。
    "冲上去": "PUSH", "去那边": "CLARIFY", "去楼上": "MOVE_TO",
    "压住": "SUPPRESS", "换把枪": "SWITCH_WEAPON", "扔个雷": "THROW_FRAG",
    "摸过去": "SCOUT", "你还有弹吗": "REPORT_STATUS",
    # v6：问候/确认类被 ACK 抢走。ACK 在 Bot 侧是要驱动「点头收到」行为的，
    # 而 `在吗` `在不在` `你怎么不说话` 是纯粹的搭话开场，判成 ACK 等于
    # 玩家喊一声「在吗」Bot 回一个收到动作 —— 语义上没错，行为上很怪。
    # 这些词没有任何战术解读，标 CHAT 不会和短战术指令抢标签。
    "在吗": "CHAT", "在不在": "CHAT", "在么": "CHAT",
    "你怎么不说话": "CHAT", "喂": "CHAT", "哈喽": "CHAT",
}


def iter_turns(path):
    for ln in io.open(path, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        row = json.loads(ln)
        last_user = None
        pairs = []
        for t in row.get("turns") or []:
            role = t.get("role")
            if role == "user":
                last_user = t.get("text") or ""
            elif role == "assistant" and last_user is not None:
                a = t.get("text") or ""
                i = a.find("<cmd>")
                intent = "CHAT" if i < 0 else a[i + 5:].split(" ")[0].split("<")[0]
                pairs.append((last_user, intent))
        yield pairs


def collect():
    votes = collections.defaultdict(collections.Counter)
    files_of = collections.defaultdict(lambda: collections.defaultdict(set))
    for f in sorted(os.listdir(SEED)):
        if not f.endswith(".jsonl") or f in SKIP:
            continue
        for pairs in iter_turns(os.path.join(SEED, f)):
            for user, intent in pairs:
                votes[user][intent] += 1
                files_of[user][intent].add(f)
    return votes, files_of


def canonical(votes):
    """-> {user: (intent, is_conflict)}"""
    out = {}
    for user, c in votes.items():
        if user in OVERRIDE:
            out[user] = (OVERRIDE[user], len(c) > 1)
            continue
        if len(c) == 1:
            out[user] = (next(iter(c)), False)
            continue
        top = max(c.values())
        tied = [i for i, n in c.items() if n == top]
        if len(tied) == 1:
            win = tied[0]
        else:
            win = min(tied, key=lambda i: PRIOR_RANK.get(i, 99))
        out[user] = (win, True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="只打印，不落盘")
    ap.add_argument("--show", type=int, default=60)
    args = ap.parse_args(argv)

    votes, files_of = collect()
    canon = canonical(votes)

    conflicts = [(u, votes[u], canon[u][0]) for u in votes if canon[u][1]]
    conflicts.sort(key=lambda x: -sum(x[1].values()))

    print("语料里唯一 user 文本：%d" % len(votes))
    print("冲突（>=2 种意图）  ：%d（占 %.2f%%）"
          % (len(conflicts), 100.0 * len(conflicts) / max(1, len(votes))))
    print()
    for user, c, win in conflicts[:args.show]:
        detail = "  ".join(
            "%s=%d[%s]" % (i, n, ",".join(sorted(files_of[user][i])))
            for i, n in c.most_common())
        mark = "" if list(c)[0] == win else "  <-- 改判"
        print("  %-16s -> %-14s %s%s" % (user, win, detail, mark))

    if args.report:
        return 0

    os.makedirs(MERGED, exist_ok=True)
    tbl = {u: canon[u][0] for u in canon}
    p = os.path.join(MERGED, "user_intent.json")
    with io.open(p, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(tbl, fh, ensure_ascii=False, indent=0, sort_keys=True)
    print()
    print("写出 -> %s（%d 条 canonical）" % (p, len(tbl)))

    rp = os.path.join(MERGED, "conflict_report.txt")
    with io.open(rp, "w", encoding="utf-8", newline="\n") as fh:
        for user, c, win in conflicts:
            detail = "  ".join(
                "%s=%d[%s]" % (i, n, ",".join(sorted(files_of[user][i])))
                for i, n in c.most_common())
            fh.write("%s\t%s\t%s\n" % (user, win, detail))
    print("写出 -> %s（%d 条冲突）" % (rp, len(conflicts)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
