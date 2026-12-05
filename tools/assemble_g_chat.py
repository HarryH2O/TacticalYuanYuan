# -*- coding: utf-8 -*-
"""assemble_g_chat.py —— 把 G_chat_core / G_chat_paraphrase 组装成训练用 seed。

与 assemble_corpus.py 的分工：
  assemble_corpus.py 吃「教师给的 {user, reply, intent, slots}」，负责意图/槽位校验。
  本脚本吃「{user, core}」这种纯闲聊配对，**不经意图系统**，直接固定成
  `<reply><sep><cmd>CHAT`，只做闲聊侧的质量校验。

为什么要单独一个脚本（而不是复用 gen_chitchat2.py）：
  旧流程给每个 core 套 LEADS × TAILS 的壳（15×12=180 种组合），
  于是语料里「我跟你讲」「你看着办」各占 3%，模型学到的是"随便加一个壳"，
  而不是"这条 user 对应这条 core"。实测输出 `你好` → `话说，你好啊，……，你说呢`
  （26 字 2 个填充词）。本脚本的核心职责就是**拒绝任何带壳的 core**。

用法：
    python tools/assemble_g_chat.py
    python tools/assemble_g_chat.py --core corpus/raw/G_chat_core.jsonl \\
        --para corpus/raw/G_chat_paraphrase.jsonl --out corpus/seed/G_chat.jsonl
"""
import argparse
import collections
import io
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "corpus", "raw")
SEED = os.path.join(ROOT, "corpus", "seed")

SEP, CMD, EOS = "<sep>", "<cmd>", "<eos>"

# 壳词：出现在 core 首尾即判废。这份表就是 P1/P2 的病根。
FILLER = ["我跟你讲", "你看着办", "你说呢", "不着急", "你放心", "别急",
          "其实", "反正", "说真的", "话说", "讲道理", "那个", "诶"]

PROFANITY = ["他妈", "妈的", "傻逼", "煞笔", "草泥", "尼玛", "滚蛋", "废物",
             "垃圾", "去死", "脑残", "狗日", "操你", "你妈", "TMD", "nmsl"]
MILITARY = ["火力压制", "压制火力", "侧翼包抄", "战术迂回", "阵地", "交叉火力",
            "掩护射击", "战术协同", "纵深", "突击队", "班组", "作战", "军事",
            "战术动作", "火力覆盖", "弹幕", "掩杀"]
OUT_OF_WORLD = ["现实", "真实世界", "人工智能", "模型", "程序", "公司", "上班",
                "手机", "电脑", "服务器"]

# 客服腔：R_replay 里混进来的 58 条，会让模型偶尔蹦出「请问有什么可以帮您」
SERVICE = ["有什么可以帮", "为您服务", "请问需要", "很高兴为您"]

HAS_CJK = re.compile(r"[\u4e00-\u9fff]")
FILLER_CHARS = "啊呗呢呀啦嘛哦哈吧么的了"
PUNCT = "，。！？、,.!?~ 　"

CORE_MIN, CORE_MAX = 8, 28
USER_MIN, USER_MAX = 1, 20


def norm(text):
    """近似重复判定：去标点、去语气助词。"""
    t = text
    for ch in PUNCT:
        t = t.replace(ch, "")
    return "".join(c for c in t if c not in FILLER_CHARS)


def banned(text):
    hits = []
    for w in PROFANITY:
        if w in text:
            hits.append("脏话:" + w)
    for w in MILITARY:
        if w in text:
            hits.append("军事术语:" + w)
    for w in OUT_OF_WORLD:
        if w in text:
            hits.append("现实词:" + w)
    for w in SERVICE:
        if w in text:
            hits.append("客服腔:" + w)
    return hits


def shelled(text):
    """core 是否被套了壳（首或尾是填充词）。"""
    for w in FILLER:
        if text.startswith(w) or text.endswith(w):
            return w
    return None


def check_pair(user, core, where):
    """返回 (ok, reason)。"""
    if not isinstance(user, str) or not isinstance(core, str):
        return False, "非字符串"
    user, core = user.strip(), core.strip()
    if not user or not core:
        return False, "空字段"
    if any(c in user for c in "<>|\n") or any(c in core for c in "<>|\n"):
        return False, "含非法字符"
    if not HAS_CJK.search(core):
        return False, "core 无中文"
    if not HAS_CJK.search(user):
        return False, "user 无中文"
    if not (CORE_MIN <= len(core) <= CORE_MAX):
        return False, "core 长度 %d 不在 %d-%d" % (len(core), CORE_MIN, CORE_MAX)
    if not (USER_MIN <= len(user) <= USER_MAX):
        return False, "user 长度 %d 不在 %d-%d" % (len(user), USER_MIN, USER_MAX)
    w = shelled(core)
    if w:
        return False, "core 带壳: %s" % w
    w = shelled(user)
    if w:
        return False, "user 带壳: %s" % w
    for h in banned(user) + banned(core):
        return False, h
    return True, ""


# ---------------------------------------------------------------- canonical
# 交叉标签冲突裁决表（tools/resolve_conflicts.py 生成）。
# 闲聊语料最容易踩这个坑：`别动`/`往前走`/`我快死了` 在战术语料里是 HOLD/PUSH/
# REQUEST_SUPPORT，如果闲聊侧把它们标成 CHAT，模型会学到「同一句话两种反应」，
# 直接冲掉战术能力。这类 user 一律不进闲聊语料。
_CANON = None


def load_canonical():
    global _CANON
    if _CANON is not None:
        return _CANON
    p = os.path.join(ROOT, "corpus", "merged", "user_intent.json")
    if not os.path.exists(p):
        print("  ! 缺 %s，跳过冲突过滤（先跑 tools/resolve_conflicts.py）" % p)
        _CANON = {}
        return _CANON
    with io.open(p, encoding="utf-8") as fh:
        _CANON = json.load(fh)
    return _CANON


# 2-3 字的输入在语料里是「战术指令」的高发形状（撤 / 换狙 / 别乱跑 / 冲不冲）。
# 闲聊语料若也大量出现同样短的句子，模型会学到「短 = 聊天」，把战术短指令吃掉。
# 这不是某条样本标错了，而是形状分布被闲聊侧稀释 —— 只能从长度上划界：
# 闲聊 user 至少 4 字，2-3 字的短句一律留给战术语料。
#
# 例外：问候/自我身份类。`你好` `在吗` `早` 这种词不存在任何战术解读，
# 不会和 `撤` `换狙` 抢标签，却恰恰是玩家第一句最常说的话 ——
# 一刀切砍掉后 v8 里 `A04 在吗`/`A05 在不在` 会退回 ACK（当成「收到」）。
# 所以按话题放行，长度限制对 greeting / selfintro 不生效。
CHAT_USER_MIN = 4
SHORT_OK_TOPICS = {"greeting", "selfintro"}


def taken_by_tactical(user):
    """该 user 在战术语料里有非 CHAT 的既定意图 -> 闲聊侧不许碰。"""
    want = load_canonical().get(user)
    return want is not None and want != "CHAT"


def load_jsonl(path):
    if not os.path.exists(path):
        raise SystemExit("找不到 %s" % path)
    rows = []
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception as exc:
            print("  ! %s 有一行 JSON 失败: %s" % (os.path.basename(path), exc))
    return rows


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="组装 G_chat 闲聊语料")
    ap.add_argument("--core", default=os.path.join(RAW, "G_chat_core.jsonl"))
    ap.add_argument("--para", default=os.path.join(RAW, "G_chat_paraphrase.jsonl"))
    ap.add_argument("--out", default=os.path.join(SEED, "G_chat.jsonl"))
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args(argv)

    cores = load_jsonl(args.core)
    paras = load_jsonl(args.para)
    print("读入：core %d 条 ｜ paraphrase %d 条" % (len(cores), len(paras)))

    # ---- 1. core 文件：user -> core 的一一配对 ----
    pairs = []            # [(user, core, topic)]
    reject = collections.Counter()
    core_seen = set()     # 一个 core 只许出现一次
    norm_seen = set()
    for r in cores:
        u, c = r.get("user"), r.get("core")
        topic = r.get("topic") or "misc"
        ok, why = check_pair(u, c, "core")
        if not ok:
            reject[why.split(" ")[0] if why else "未知"] += 1
            continue
        if taken_by_tactical(u.strip()):
            reject["被战术语料占用"] += 1
            continue
        if len(u.strip()) < CHAT_USER_MIN and topic not in SHORT_OK_TOPICS:
            reject["短句留给战术"] += 1
            continue
        u, c = u.strip(), c.strip()
        if c in core_seen:
            reject["core 重复"] += 1
            continue
        nu = norm(u)
        if len(nu) >= 2 and nu in norm_seen:
            reject["user 近似重复"] += 1
            continue
        core_seen.add(c)
        if len(nu) >= 2:
            norm_seen.add(nu)
        pairs.append((u, c, topic))

    print("core 文件通过 %d 条" % len(pairs))
    for k, v in reject.most_common():
        print("   拒 %-14s %d" % (k, v))

    # ---- 2. paraphrase：core_ref 必须逐字命中已有 core ----
    by_core = {}
    for u, c, topic in pairs:
        by_core.setdefault(c, []).append(u)

    added = 0
    reject2 = collections.Counter()
    for r in paras:
        u, ref = r.get("user"), r.get("core_ref")
        if not isinstance(ref, str) or ref.strip() not in by_core:
            reject2["core_ref 未命中"] += 1
            continue
        ref = ref.strip()
        ok, why = check_pair(u, ref, "para")
        if not ok:
            # paraphrase 的 core 已由 core 文件校验过，这里只查 user 侧
            if u and isinstance(u, str) and not (USER_MIN <= len(u.strip()) <= USER_MAX):
                reject2["user 长度"] += 1
                continue
            reject2["user 侧: " + (why or "未知")] += 1
            continue
        if taken_by_tactical(u.strip()):
            reject2["被战术语料占用"] += 1
            continue
        if len(u.strip()) < CHAT_USER_MIN:
            reject2["短句留给战术"] += 1
            continue
        u = u.strip()
        nu = norm(u)
        if len(nu) >= 2 and nu in norm_seen:
            reject2["user 近似重复"] += 1
            continue
        if u in by_core[ref]:
            reject2["user 重复"] += 1
            continue
        if len(by_core[ref]) >= 6:
            reject2["单 core 超过 6 种说法"] += 1
            continue
        by_core[ref].append(u)
        if len(nu) >= 2:
            norm_seen.add(nu)
        added += 1

    print("paraphrase 新增 %d 条" % added)
    for k, v in reject2.most_common():
        print("   拒 %-20s %d" % (k, v))

    # ---- 3. 展开成 (user, core) 并打散 ----
    rows = []
    topic_of = {}
    for u, c, topic in pairs:
        topic_of[c] = topic
    for c, users in by_core.items():
        for u in users:
            rows.append((u, c, topic_of.get(c, "misc")))

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    # ---- 4. 写出 ----
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for i, (u, c, topic) in enumerate(rows, 1):
            row = {
                "id": "SEED-GCHAT-%06d" % i,
                "turns": [
                    {"role": "user", "text": u},
                    {"role": "assistant", "text": c + SEP + CMD + "CHAT" + EOS},
                ],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- 5. 统计 ----
    topics = collections.Counter(t for _, _, t in rows)
    lens = sorted(len(c) for _, c, _ in rows)
    n = len(rows)
    print()
    print("写出 -> %s" % args.out)
    print("  条数 %d ｜ 唯一 core %d ｜ 唯一 user %d"
          % (n, len(set(c for _, c, _ in rows)), len(set(u for u, _, _ in rows))))
    if lens:
        print("  core 长度 p10/p50/p90 = %d/%d/%d"
              % (lens[n // 10], lens[n // 2], lens[9 * n // 10]))
    print("  话题分布：")
    for t, k in topics.most_common():
        print("    %-12s %4d" % (t, k))

    # ---- 6. 终检：填充词 / 客服腔必须为 0 ----
    bad = 0
    for u, c, _ in rows:
        if shelled(c) or shelled(u) or banned(c) or banned(u):
            bad += 1
    print("  终检违例 %d（应为 0）" % bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
