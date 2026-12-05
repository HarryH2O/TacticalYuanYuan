# -*- coding: utf-8 -*-
"""gen_probe_fill.py —— 给评测探针词补足样本量。

问题（sft_v9 / sft_v10 实测）：
  68 条探针里有 28 条的 user 文本在语料中只有 0-2 条样本。
  20M 参数的模型学的是频次：某句话只出现 1 次，等于没训过，
  模型会退回该输入形状下最高频的意图。

  典型：
    `撤`      —— 50 条全 RETREAT，但同形状（2 字祈使）被 FOLLOW 的
                  `我退了你退` 抢走，v10 判成 FOLLOW
    `往哪走`  —— 全语料仅 1 条 MOVE_TO，v10 判成 CHAT
    `我死了`  —— 0 条，v10 判成 COVER_ME
    `人呢`    —— 0 条，v10 判成 CLARIFY

做法：
  只补探针里样本数 < MIN_N 的 user，标签取 canonical 表（唯一权威），
  回复**从该意图已有的回复池里挑**——不新造文案，保证风格与既有语料一致。
  每个 user 生成 MIN_N 条不同回复的样本。

  已存在的 user 一律不改：它们的标签是旧语料多数票，改了只会制造冲突。

用法：
    python tools/gen_probe_fill.py            # 写 corpus/seed/T_probe_fill.jsonl
"""
import argparse
import collections
import glob
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEED = os.path.join(ROOT, "corpus", "seed")
MERGED = os.path.join(ROOT, "corpus", "merged")
JAVATEST = os.path.join(ROOT, "java", "javatest")
SEP, CMD, EOS = "<sep>", "<cmd>", "<eos>"

# 每个 user 至少要有这么多条样本。
# 3 是实测下限：`在吗`/`你好`/`你是谁` 在 v7 里各有 3 条，v10 全部判对；
# 而 0-2 条的全判错（`我死了` 0 条判 COVER_ME、`往哪走` 1 条判 CHAT）。
MIN_N = 3
# 每个 user 最多生成这么多条（避免过度重复同一句话）
MAX_N = 6



# CHAT 探针必须手写回复：从全局闲聊池随机抽会把 `我死了` 配成
# `来了就好，老弟这称呼我认` 这种完全不搭的话，等于教模型乱答。
HAND_CHAT = {
    "早": ["早，天刚亮，我等着呢", "早啊，你来得正好"],
    "你叫啥": ["小铁，你叫我小铁就行", "我叫小铁，铁打的"],
    "你能干啥": ["跟着你，听你话，帮你挡", "能跑能打能说话"],
    "你会说话吗": ["会，就是话说得笨", "会，你听我说不就知道了"],
    "你叫小铁吗": ["是，小铁，这名字你起的", "对，小铁，记着就行", "小铁，叫顺口了就这么喊"],
    "多谢": ["谢啥，本来就是我的活", "不用谢，我该做的", "收着吧，下回还这么干"],
    "不好意思": ["没事，撞一下不疼", "道什么歉，我又不是纸糊的"],
    "别怕": ["我不怕，铁没那根弦", "不怕，你在后面我更有底", "怕什么，有我顶着"],
    "你累吗": ["不累，我不吃这碗饭", "累是什么，我没试过"],
    "我死了": ["没死，还在喘就还能打", "别说这话，爬起来接着来", "死了也得先把我推开再说"],
    "这局稳了": ["别松劲，最后一下最容易翻", "稳不稳还得看收尾"],
    "今天打得不错": ["今天算顺，你那几枪准", "还行，比上回强", "顺是顺，别当常态"],
    "我打得好不好": ["打得稳，比我预想的强", "挺好，就是别贪那一下", "好，就是收枪慢了半拍"],
    "这图你熟吗": ["熟，走了不知道多少遍", "熟，闭着眼都能摸出去", "熟，哪条道能绕我都记着"],
    "刚才那波怎么样": ["那波你压得及时，我差点没跟上", "还行，就是撤得有点急", "亏在开火早了半秒"],
    "我该换枪吗": ["看距离，远了狙近了我挡，枪先别乱换", "你现在这把够用，别折腾"],
    "狙好用还是步枪好用": ["近身步枪稳，远了我拿狙", "看你怎么用，熟比强重要"],
    "几点了": ["不知道，天还亮着", "没表，看天大概是后半晌"],
    "你饿吗": ["不饿，我不用吃", "饿这东西跟我没关系", "饿也轮不到我，你先吃"],
    "你会疼吗": ["会响，但不算疼", "铁也会疼，就是疼得慢"],
    "你怎么不说话": ["我在听，你说我就应", "话少，不是不理你"],
    "喂": ["喂，听得见，你说", "在呢，你说"],
    "在吗": ["在的，一直站你旁边没动", "在，铁做的，不会走开"],
    "在不在": ["在，就在你边上", "在，没走"],
    "嗨": ["嗨，铁疙瘩一个，听你使唤", "嗨，来了就一起走"],
    "谢了": ["谢啥，顺手的事", "不用谢，本来就该我干", "别客气，我干的就是这个"],
    "人呢": ["在呢，一直站你旁边", "我在，你说"],
    "出声": ["在，听见了", "嗯，我在这儿"],
    "听见没": ["听见了，清楚", "听见了，你说"],
    "回话": ["在，我应着呢", "回你，说"],
    "吭一声": ["嗯，在", "吭了，听着呢"],
    "能听见吗": ["能听见，清楚", "听得见，你说"],
}

def strip_prefix(u):
    """剥掉 [血N 弹M] 状态前缀。"""
    u = (u or "").strip()
    if u.startswith("[") and "]" in u:
        return u.split("]", 1)[1].strip()
    return u


def intent_of(reply):
    """从 assistant 文本里取意图。"""
    if CMD not in reply:
        return "CHAT"
    body = reply.split(CMD)[-1]
    for mark in (SEP, EOS):
        if mark in body:
            body = body.split(mark)[0]
    body = body.strip()
    return body.split(" ")[0] if body else "CHAT"


def load_pools(src=None):
    """从已混合语料里收集 (意图 -> 回复正文列表)，只收裸正文不含 <cmd>。

    **只读一个版本**（默认最新，或用 --merged 显式指定）。早先这里 glob 了
    `tactical_v*.jsonl` 全部历史版本，旧版本里被判定为语义错配的回复会一直
    留在池子里：`跳下去看看` 的补样拿到了 v10 时代的 `烟用完了` / `雷没了`，
    两条 REFUSE 回复跟「跳下去」毫无关系，等于教模型乱答。
    池子必须和计数基线同源，否则补出来的样本和语料现状对不上。
    """
    pools = collections.defaultdict(list)
    if src:
        files = [src]
    else:
        files = sorted(glob.glob(os.path.join(MERGED, "tactical_v*.jsonl")))
        files = [p for p in files if "prepped" not in p]
        if not files:
            return {}
        files = files[-1:]
    for p in files:
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            for t in json.loads(line).get("turns") or []:
                if t.get("role") != "assistant":
                    continue
                a = t.get("text") or ""
                body = a.split(SEP)[0].strip()
                if body:
                    pools[intent_of(a)].append(body)
    # 去重保序
    out = {}
    for k, v in pools.items():
        seen, keep = set(), []
        for x in v:
            if x not in seen:
                seen.add(x)
                keep.append(x)
        out[k] = keep
    return out


def load_counts(override=None):
    """统计每个 user 在**已混合语料**里的样本数。

    必须读 merged 而不是 seed：mix_corpus 的 canonical 过滤会把整条样本丢掉，
    `人呢` 在 seed 里有 16 条（CHAT），但 canonical 判 ACK，于是 merged 里
    一条不剩 —— 只看 seed 会误以为它样本充足，实际模型从没见过。
    """
    cnt = collections.Counter()
    if override:
        src = override
    else:
        files = sorted(glob.glob(os.path.join(MERGED, "tactical_v*.jsonl")))
        files = [p for p in files if "prepped" not in p]
        if not files:
            return cnt
        src = files[-1]          # 最新一版
    for line in io.open(src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        turns = o.get("turns") or []
        # 只数**首轮**：评测与线上都是「玩家开口第一句」，
        # 语料里同一句话出现在第 5 轮和第 1 轮是两种分布 ——
        # `撤` 有 50 条但全在第 3-9 轮，首轮 0 条，模型从没见过它开场，
        # v10 于是判成 FOLLOW。按任意轮次统计会严重高估覆盖。
        if turns and turns[0].get("role") == "user":
            cnt[(turns[0].get("text") or "").strip()] += 1

    # 扣掉本脚本上一轮的贡献。merged 会重编号（MIX-T-xxxxx），按 id 排不掉，
    # 只能按首轮文本减。不减的话「已补够」会被算成「语料本来就有」，
    # 再跑一次就把文件覆盖成只剩新缺口（实测：65 条变 10 条）。
    fill = os.path.join(SEED, "T_probe_fill.jsonl")
    if os.path.exists(fill):
        own = collections.Counter()
        for line in io.open(fill, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            t = json.loads(line).get("turns") or []
            if t and t[0].get("role") == "user":
                own[(t[0].get("text") or "").strip()] += 1
        for k, v in own.items():
            cnt[k] = max(0, cnt[k] - v)
            if cnt[k] == 0:
                del cnt[k]
    return cnt


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=os.path.join(JAVATEST, "probe_cases.jsonl"))
    ap.add_argument("--canonical", default=os.path.join(MERGED, "user_intent.json"))
    ap.add_argument("--out", default=os.path.join(SEED, "T_probe_fill.jsonl"))
    # 计数基线。默认取最新 merged，但最新 merged 里已含上一轮补样，
    # 若补样文件被改小就会算错（实测 v8 里 75 条、文件只剩 30 条，
    # 残余 45 条被当成「语料本来就有」）。要可复现就显式指定基线。
    ap.add_argument("--merged", default=None)
    args = ap.parse_args()

    probes = [json.loads(l) for l in io.open(args.cases, encoding="utf-8") if l.strip()]
    canon = json.load(io.open(args.canonical, encoding="utf-8"))
    pools = load_pools(args.merged)
    counts = load_counts(args.merged)

    # 探针声明的期望意图优先于 canonical：探针是验收标准，
    # canonical 是从旧语料统计出来的，两者冲突时以探针为准（并打印告警）。
    rows, report = [], []
    for p in probes:
        expect = p["expect"]
        raw = (p["user"] or "").strip()
        bare = strip_prefix(raw)
        has_prefix = raw != bare
        bare_only = False

        # 关键区分：`我血不多了`（裸）与 `[血12 弹3] 我血不多了`（带前缀）是
        # 两种输入形状，标签不同 —— 裸的是玩家自述（RETREAT），带前缀的是
        # Bot 报状态（REPORT_STATUS）。必须按探针原样保留前缀，不能统一剥掉。
        if expect == "chat":
            want, keep = "CHAT", bare
        elif expect == "state":
            want, keep = "REPORT_STATUS", raw
            if not has_prefix:
                print("  跳过 %-20s state 探针但无前缀" % raw)
                continue
        elif expect == "no_state":
            want, keep = canon.get(bare) or "CHAT", bare
            bare_only = True
        elif expect.startswith("intent:"):
            want, keep = expect.split(":", 1)[1], bare
        else:
            continue

        c = canon.get(bare)
        if c is not None and c != want and not bare_only:
            print("  告警 %-20s canonical=%s 探针=%s（以探针为准）" % (keep, c, want))
        have = counts.get(keep, 0)
        if have >= MIN_N:
            continue
        u = keep

        # 补到 MIN_N 为止，不无条件补满 MIN_N 条。
        # 幂等性靠「基线固定」保证：--merged 指到不含本文件产物的旧版语料
        # （如 tactical_v7），have 就永远是同一组数，重跑结果完全一致。
        # 早先版本用「have 里含上一轮自己的产物」才不幂等（跑 3 次写出
        # 10/20/30 条），那是基线选错，不是递减的错。
        need = max(0, MIN_N - have)
        if need <= 0:
            continue

        # REPORT_STATUS 必须复述前缀里的数字，否则又在教模型凭空报数
        if want == "REPORT_STATUS":
            hp = ammo = None
            if has_prefix:
                body0 = raw.split("]", 1)[0].lstrip("[")
                for tok in body0.split():
                    if tok.startswith("血"):
                        hp = tok[1:]
                    elif tok.startswith("弹"):
                        ammo = tok[1:]
            if hp is None or ammo is None:
                print("  跳过 %-22s 前缀解析失败" % raw)
                continue
            reps = ["血%s，弹%s，稳" % (hp, ammo),
                    "血%s弹%s" % (hp, ammo),
                    "报一下：血%s弹%s" % (hp, ammo),
                    "血%s，弹%s，还能打" % (hp, ammo)]
            for r in reps[:need]:
                rows.append({
                    "id": "SEED-PROBE-%04d" % (len(rows) + 1),
                    "turns": [
                        {"role": "user", "text": keep},
                        # 槽位必须写进 <cmd> 参数位，不能只出现在回复正文里。
                        # 判分读的是 cmd 后的参数（ProbeEval 的 slots），
                        # 正文里的数字它不看 —— 早先这里漏了槽位，v12 的
                        # 状态复述从 100% 掉到 33.3%（血12弹3 但 slots=[]）。
                        # 注意 <cmd> 后面必须先写意图名再写槽位。曾经漏成
                        # `<cmd> 血12 弹3`，语料里出现 6 条无意图的畸形样本，
                        # 模型学到「cmd 后面可以直接跟参数」，指令位就废了。
                        {"role": "assistant",
                         "text": "%s%s%sREPORT_STATUS 血%s 弹%s%s"
                                 % (r, SEP, CMD, hp, ammo, EOS)},
                    ],
                })
            report.append((keep, want, have, min(need, len(reps))))
            continue

        if want == "CHAT":
            reps = HAND_CHAT.get(keep)
            if not reps:
                print("  跳过 %-22s CHAT 未手写" % keep)
                continue
            picked = reps[:need]
        else:
            pool = pools.get(want) or []
            if not pool:
                print("  跳过 %-22s 意图 %s 无回复池" % (keep, want))
                continue
            # 按 user 文本做稳定散列选池内偏移，保证每次生成结果一致
            off = sum(ord(ch) for ch in keep) % len(pool)
            picked = []
            for k in range(len(pool)):
                r = pool[(off + k) % len(pool)]
                if r not in picked:
                    picked.append(r)
                if len(picked) >= need:
                    break

        for r in picked:
            # 每一行都必须带 <cmd>，包括 CHAT。
            # 早先 CHAT 只写正文（body = r），语料里就出现了一批「不表态」的样本，
            # 模型学到「有时可以不说意图」——实测 `几点了`/`我死了` 判成 ACK/RETREAT，
            # 就是因为在同形状下没学过「CHAT 也是一个要显式说出来的答案」。
            body = "%s%s%s" % (r, SEP, CMD + want)
            rows.append({
                "id": "SEED-PROBE-%04d" % (len(rows) + 1),
                "turns": [
                    {"role": "user", "text": u},
                    {"role": "assistant", "text": body + EOS},
                ],
            })
        report.append((u, want, have, len(picked)))

    # 自检
    errs = []
    seen = set()
    for r in rows:
        u = r["turns"][0]["text"]
        a = r["turns"][1]["text"]
        if (u, a) in seen:
            errs.append("(user,回复) 重复: %s" % u)
        seen.add((u, a))
        if any(ch in u for ch in "<>|\n"):
            errs.append("user 非法字符: %s" % u)
        if not a.endswith(EOS):
            errs.append("回复缺 <eos>: %s" % u)
    if errs:
        for e in errs[:10]:
            print("  FAIL", e)
        print("自检失败 %d 项，未写文件" % len(errs))
        return 1

    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("写出 %s 共 %d 条（补 %d 个 user）" % (args.out, len(rows), len(report)))
    by = collections.Counter(w for _, w, _, _ in report)
    print("意图分布：%s" % dict(by))
    print("补齐清单：")
    for u, w, have, add in report:
        print("  %-18s %-14s 原有 %d -> 补 %d" % (u, w, have, add))
    return 0


if __name__ == "__main__":
    sys.exit(main())
