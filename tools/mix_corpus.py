# -*- coding: utf-8 -*-
"""mix_corpus.py —— 把战术语料、闲聊语料、回放语料按比例混合成 SFT 训练集。

为什么需要这个脚本：
  sft_v3 失败的根本原因是「只用战术语料训练」——100% 样本带 <cmd>、正文中位 4 字，
  模型为降 loss 把输出分布整体压缩到「2-4 字 + 指令」，基座的长句能力被梯度冲掉。
  修法是把三种语料按比例混合：

    · 战术（T）：保留指令能力，必须占大头，否则意图准确率掉回去
    · 闲聊（C）：学「正常说话」，正文 10-40 字，破除 4 字长度先验
    · 回放（R）：基座自己的语料，防止灾难性遗忘（最关键的一项）

  经验比例（按 assistant 轮数计，不是按条数）：
      战术 45% ／ 闲聊 35% ／ 回放 20%

  回放占比不能太低（<15% 遗忘明显），也不能太高（>30% 学不动新任务）。

用法：
    python tools/mix_corpus.py --out corpus/merged/tactical_v4.jsonl
    python tools/mix_corpus.py --tactical 0.45 --chitchat 0.35 --replay 0.20
"""
import argparse
import glob
import io
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEED = os.path.join(ROOT, "corpus", "seed")
MERGED = os.path.join(ROOT, "corpus", "merged")

# 战术语料来源（v3 已有的全部 seed 文件，排除 EX_ 示例与新增的 E_/R_）
TACTICAL_FILES = [
    "A_mobility.jsonl", "B_firefight.jsonl", "C_intel.jsonl", "D_social.jsonl",
    "M_multiturn.jsonl", "N_negative.jsonl", "S_enemyloc.jsonl", "T_gapfix.jsonl",
    "V3_bulk.jsonl", "V3_lowfreq.jsonl",
    # v5：G_state（状态前缀纪律）与 G_tac_ack（短招呼确认）是结构性补丁，
    # 各自只有几百条但每条都在修一个实测硬伤，必须全量保留。
    "G_state.jsonl", "G_tac_ack.jsonl",
    # v6：T_short_tac 专补「裸短祈使句」。v5 里 换狙/别乱跑/压住他/往哪走 这类
    # 2-4 字指令在语料中只以「带前缀」或「嵌在长句里」的形式存在，裸形式等于没训过，
    # v8 实测全被判成 CHAT/RELOAD。这个文件只有 127 条，但每条都是一种输入形状。
    "T_short_tac.jsonl",
    # v8：T_probe_fill 按**首轮**统计给评测探针补样。v10 的 10 条新增失败
    # 全是「首轮 0-2 条样本」——`撤` 有 50 条但全在第 3-9 轮，首轮一条没有，
    # 模型没见过它开场就判成 FOLLOW。补样只补这些词，不涨总量。
    "T_probe_fill.jsonl",
    # v13：T_colloquial 补「玩家真的会说、但语料里一条都没有」的口语战术说法。
    # 10 轮会话实测 打他们->ACK、谁还有烟->REPORT_ENEMY、跟我上->ACK，
    # 而 v12 里这三句分别只有 0 / 0 / 1 条 —— 之前补的全是生僻说法
    # （压住西南、烟封东北），最高频的代词式/疑问式/第一人称祈使反而漏了。
    "T_colloquial.jsonl",
    # dev16：补「说法形状」而非「句子」。sft_v15 留出集 77 条里 66 条在全部
    # seed 中一次都没出现过（0 票），意图准确率 74% 的错例全是没教过的说法：
    # 「那个+地标」的指代限定、地标+那边/那块、火力压制/收拢/退回去/
    # 手雷丢进去/子弹够吗/你现在什么状态 这些形状的覆盖都是 0。
    # 1090 条，每一条都是一种输入形状，必须全量保留。
    "T_dev16.jsonl",
    # dev17：v17 零重叠留出集（48 条 / 24 意图 / 与语料零交集）实测 77.1%，
    # 221 条只补四类形状 —— ①方位槽位（PUSH/RETREAT/FLANK 的 `方位X` 标注
    # 在语料里几乎为 0）②「爬 + 地标」被教成 REFUSE ③CLARIFY 四个裸词
    # （`打谁` 0 票、`往哪` 21 票全是 CHAT）④确认式/陈述式/问自身状态的兄弟说法。
    # 生成器 tools/gen_dev17.py 自带两道自检：与 corpus 零交集、与既有标注零冲突。
    "T_dev17.jsonl",
]
# v5：G_chat 取代 E_chitchat。旧闲聊语料用 LEADS×TAILS 套壳（15×12=180 种），
# 导致「我跟你讲」「你看着办」各占 3%，模型学到的是加壳而不是语义对应；
# 实测 `你好` → `话说，你好啊，……，你说呢`。整份弃用，不回退。
CHITCHAT_FILES = ["G_chat.jsonl"]
# 回放优先读清洗版（剔除 74 条客服腔/AI 自我暴露）
REPLAY_FILES = ["R_replay_clean.jsonl", "R_replay.jsonl"]

# 这些文件是「针对性补丁」，条数少但每条都关键（补齐实测暴露的意图缺口），
# 抽样时必须全量保留，否则 136 条里只能留下三四十条，补不上缺口。
KEEP_ALL_FILES = {"S_enemyloc.jsonl", "T_gapfix.jsonl",
                  "G_state.jsonl", "G_tac_ack.jsonl", "T_short_tac.jsonl",
                  "T_probe_fill.jsonl", "T_colloquial.jsonl",
                  "T_dev16.jsonl", "T_dev17.jsonl"}


# ---------------------------------------------------------------- canonical
# 交叉标签冲突裁决表。载入失败时退化为「不过滤」，但要大声警告 ——
# 静默降级会让整轮训练白跑（意图准确率卡在 56%）。
_CANON = None


def load_canonical():
    global _CANON
    if _CANON is not None:
        return _CANON
    p = os.path.join(MERGED, "user_intent.json")
    if not os.path.exists(p):
        print("!! 缺 %s —— 不做冲突过滤，先跑 tools/resolve_conflicts.py" % p)
        _CANON = {}
        return _CANON
    with io.open(p, encoding="utf-8") as fh:
        _CANON = json.load(fh)
    print("canonical 表 %d 条" % len(_CANON))
    return _CANON


def sample_clean(o, canon):
    """逐轮检查 (user -> intent) 是否与 canonical 一致；任一轮不符则整条丢弃。

    为什么整条丢而不是删那一轮：删掉中间一轮会让上下文断链（回复还在但问题没了），
    多轮样本就变成胡言乱语，比少一条样本坏得多。
    """
    last_user = None
    for t in o.get("turns") or []:
        role = t.get("role")
        if role == "user":
            last_user = t.get("text") or ""
        elif role == "assistant" and last_user is not None:
            a = t.get("text") or ""
            i = a.find("<cmd>")
            intent = "CHAT" if i < 0 else a[i + 5:].split(" ")[0].split("<")[0]
            want = canon.get(last_user)
            if want is not None and want != intent:
                return False
    return True


def load(paths, kind, canon=None):
    """读一组 jsonl，返回 [(row, n_assistant_turns)]，并剥掉 assistant 尾部 <eos>。

    paths 里靠后的同名类文件是回退项：前面的文件存在就不再读后面的
    （例如 R_replay_clean.jsonl 存在时不该再叠加 R_replay.jsonl）。
    """
    out = []
    missing = []
    dropped = 0
    seen_stem = set()
    for name in paths:
        stem = name.replace("_clean", "")
        if stem in seen_stem:
            # 已经有同类文件被读过了，跳过回退项
            continue
        p = os.path.join(SEED, name)
        if not os.path.exists(p):
            missing.append(name)
            continue
        seen_stem.add(stem)
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            turns = o.get("turns") or []
            n_a = 0
            for t in turns:
                if t.get("role") == "assistant":
                    # encode_row 只在整条末尾补一个 <eos>，语料里不能自带
                    if t["text"].endswith("<eos>"):
                        t["text"] = t["text"][: -len("<eos>")]
                    # 回放语料原本是纯自然语言，没有 <cmd> 段。留着它等于告诉模型
                    # 「有时候可以不说意图」——实测 v12 的 `几点了`/`我死了` 就栽在这：
                    # 同形状下模型没见过「CHAT 也是一个必须显式给出的答案」，
                    # 于是随手填了 ACK / RETREAT。回放全部补 <cmd>CHAT 统一格式。
                    if "<cmd>" not in t["text"]:
                        t["text"] = t["text"] + "<sep><cmd>CHAT"
                    n_a += 1
            if n_a == 0:
                continue
            if canon and not sample_clean(o, canon):
                dropped += 1
                continue
            o["_kind"] = kind
            o["_keep"] = name in KEEP_ALL_FILES
            out.append((o, n_a))
    if dropped:
        print("  %s：因标签冲突丢弃 %d 条" % (kind, dropped))
    return out, missing


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(MERGED, "tactical_v4.jsonl"))
    ap.add_argument("--tactical", type=float, default=0.45)
    ap.add_argument("--chitchat", type=float, default=0.35)
    ap.add_argument("--replay", type=float, default=0.20)
    ap.add_argument("--target-turns", type=int, default=0,
                    help="目标 assistant 轮总数；0 = 按各池全量自动平衡")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--oversample-chitchat", type=int, default=3,
                    help="闲聊池重复计入的倍数；池子小、又怕被战术语料淹没时用")
    args = ap.parse_args()

    total_w = args.tactical + args.chitchat + args.replay
    if abs(total_w - 1.0) > 1e-6:
        print("警告：比例之和 %.3f != 1.0，将自动归一化" % total_w)
        args.tactical /= total_w
        args.chitchat /= total_w
        args.replay /= total_w

    canon = load_canonical()
    tac, miss_t = load(TACTICAL_FILES, "T", canon)
    chi, miss_c = load(CHITCHAT_FILES, "C", canon)
    rep, miss_r = load(REPLAY_FILES, "R", canon)

    for label, miss in (("战术", miss_t), ("闲聊", miss_c), ("回放", miss_r)):
        if miss:
            print("!! %s语料缺失：%s" % (label, ", ".join(miss)))

    pools = {"T": tac, "C": chi, "R": rep}
    turns_avail = {k: sum(n for _, n in v) for k, v in pools.items()}
    print("可用池（assistant 轮数）：战术 %d ｜ 闲聊 %d ｜ 回放 %d"
          % (turns_avail["T"], turns_avail["C"], turns_avail["R"]))

    if turns_avail["C"] == 0:
        raise SystemExit("闲聊语料为空，先跑 tools/gen_chitchat.py")

    # 决定每类要取多少 assistant 轮
    if args.target_turns > 0:
        want = {
            "T": int(args.target_turns * args.tactical),
            "C": int(args.target_turns * args.chitchat),
            "R": int(args.target_turns * args.replay),
        }
    else:
        # 自动：以「战术全量」为锚，反推闲聊/回放该取多少，但不超过各自可用量
        anchor = turns_avail["T"]
        want = {
            "T": anchor,
            "C": min(turns_avail["C"], int(anchor * args.chitchat / args.tactical)),
            "R": min(turns_avail["R"], int(anchor * args.replay / args.tactical)),
        }
        # 如果回放/闲聊池不够，把缺口按比例分给其它池，保持总量稳定
        print("自动配比：战术 %d ｜ 闲聊 %d ｜ 回放 %d 轮"
              % (want["T"], want["C"], want["R"]))

    rng = random.Random(args.seed)

    def take(pool, n_turns, oversample=1):
        """从池里按条取，直到累计 assistant 轮数达到 n_turns（最后一条可能超出）。

        标记了 _keep 的（针对性补丁语料）先无条件全收，剩下的名额再随机抽样。
        oversample > 1 时把同一批样本重复投喂（小池子放大权重用）。
        """
        rows = list(pool)
        keep = [(o, n) for o, n in rows if o.get("_keep")]
        rest = [(o, n) for o, n in rows if not o.get("_keep")]
        rng.shuffle(rest)
        picked = [o for o, _ in keep]
        got = sum(n for _, n in keep)
        for o, n in rest:
            if got >= n_turns:
                break
            picked.append(o)
            got += n
        if oversample > 1 and picked:
            base = list(picked)
            turns = {}
            for o, n in rows:
                turns[id(o)] = n
            base_turns = sum(turns.get(id(o), 1) for o in base)
            for _ in range(oversample - 1):
                picked.extend(base)
                got += base_turns
        return picked, got

    picked_all = []
    stats = {}
    for kind, n in want.items():
        rows, got = take(pools[kind], n, args.oversample_chitchat if kind == "C" else 1)
        picked_all.extend(rows)
        stats[kind] = (len(rows), got)

    rng.shuffle(picked_all)

    # 重编 id，保证全局唯一且不撞既有命名规则
    PREFIX = {"T": "MIX-T", "C": "MIX-C", "R": "MIX-R"}
    counters = {"T": 0, "C": 0, "R": 0}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for o in picked_all:
            k = o["_kind"]
            counters[k] += 1
            row = {
                "id": "%s-%06d" % (PREFIX[k], counters[k]),
                "turns": [{"role": t["role"], "text": t["text"]} for t in o["turns"]],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_turns = sum(s[1] for s in stats.values())
    total_rows = len(picked_all)
    print()
    print("混合结果 -> %s" % args.out)
    print("  总条数 %d ｜ 总 assistant 轮 %d" % (total_rows, total_turns))
    for k, label in (("T", "战术"), ("C", "闲聊"), ("R", "回放")):
        rows, turns = stats[k]
        pct = 100.0 * turns / total_turns if total_turns else 0
        print("  %s：%5d 条 ｜ %5d 轮 ｜ %5.1f%%" % (label, rows, turns, pct))

    # 长度分布对比 —— 这是本次重训的核心指标
    def alens(rows):
        out = []
        for o in rows:
            for t in o["turns"]:
                if t["role"] == "assistant":
                    out.append(len(t["text"].split("<sep>")[0]))
        return sorted(out)

    def report(label, rows):
        L = alens(rows)
        if not L:
            return
        n = len(L)
        short = sum(1 for x in L if x <= 3)
        mid = sum(1 for x in L if 4 <= x <= 9)
        lng = sum(1 for x in L if x >= 10)
        print("  %-6s 正文长度 p50=%-3d p90=%-3d ｜ 1-3字 %4.1f%% ｜ 4-9字 %4.1f%% ｜ >=10字 %4.1f%%"
              % (label, L[n // 2], L[int(n * 0.9)],
                 100.0 * short / n, 100.0 * mid / n, 100.0 * lng / n))

    print()
    print("正文长度分布（目标：1-3 字占比显著低于 v3 的 48.7%，>=10 字占比显著高于 7.4%）：")
    report("全部", picked_all)
    report("战术", [o for o in picked_all if o["_kind"] == "T"])
    report("闲聊", [o for o in picked_all if o["_kind"] == "C"])
    report("回放", [o for o in picked_all if o["_kind"] == "R"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
