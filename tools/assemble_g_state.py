# -*- coding: utf-8 -*-
"""assemble_g_state.py —— 组装 G_state / G_tac_ack 两组语料。

职责（这是 P4「编造状态」的唯一防线）：
  1. 有 `[血N 弹M]` 前缀的样本：slots 必须**逐字复述**前缀里的数字，错一个就丢。
  2. 无前缀的样本：intent 不许是 REPORT_STATUS，slots 里不许出现血/弹。
  3. ACK 样本：slots 必须为空，intent 必须是 ACK。

为什么这条规则要写死在组装阶段而不是靠训练自己学：
  sft_v7 探针里 `我血不多了` → `REPORT_STATUS 血2 弹2` —— 数字是凭空编的。
  根因是语料里只有部分样本带状态前缀，模型没有学到「没有数据就不许报」这条硬约束。
  组装阶段把它变成结构性约束，训练数据里就再也不会出现反例。

用法：
    python tools/assemble_g_state.py
    python tools/assemble_g_state.py --out corpus/seed/G_state.jsonl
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
RAW = os.path.join(ROOT, "corpus", "raw")
SEED = os.path.join(ROOT, "corpus", "seed")

SEP, CMD, EOS = "<sep>", "<cmd>", "<eos>"

INTENTS = {
    "MOVE_TO", "FOLLOW", "HOLD", "REGROUP", "RETREAT", "PUSH", "COVER_ME",
    "SUPPRESS", "FLANK", "CEASE_FIRE", "RELOAD", "SWITCH_WEAPON",
    "THROW_SMOKE", "THROW_FLASH", "THROW_FRAG", "SCOUT", "RESCUE",
    "REPORT_ENEMY", "REPORT_STATUS", "REQUEST_SUPPORT", "ACK", "REFUSE",
    "CLARIFY", "CHAT",
}
LANDMARKS = {"高台", "低地", "楼梯", "门口", "房顶", "洞口", "隧道", "桥", "路口",
             "广场", "箱子", "墙后", "拐角", "通道", "开阔地", "出生点", "撤离点", "补给点"}
DIRECTIONS = {"东", "南", "西", "北", "东北", "东南", "西北", "西南", "前", "后", "左", "右"}
COUNTS = {"一", "两", "三", "多"}
DISTANCES = {"近", "中", "远"}
TARGETS = {"我", "队友", "全体"}
WEAPONS = {"步枪", "狙", "冲锋", "手枪"}
CLARIFY_OBJECTS = {"地点", "目标", "方位", "指令"}
SLOT_CATS = (("地点", LANDMARKS), ("方位", DIRECTIONS), ("数量", COUNTS),
             ("距离", DISTANCES), ("目标", TARGETS), ("武器", WEAPONS))

VALUE_RE = re.compile(r"^(血|弹)(\d{1,3})$")
PREFIX_RE = re.compile(r"^\[血(\d{1,2})\s+弹(\d{1,2})\]\s*")
ANY_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")
HAS_CJK = re.compile(r"[\u4e00-\u9fff]")

FILLER = ["我跟你讲", "你看着办", "你说呢", "不着急", "你放心", "别急",
          "其实", "反正", "说真的", "话说", "讲道理", "那个", "诶"]
PROFANITY = ["他妈", "妈的", "傻逼", "煞笔", "草泥", "尼玛", "滚蛋", "废物",
             "垃圾", "去死", "脑残", "狗日", "操你", "你妈", "TMD", "nmsl"]
MILITARY = ["火力压制", "压制火力", "侧翼包抄", "战术迂回", "阵地", "交叉火力",
            "掩护射击", "战术协同", "纵深", "突击队", "班组", "作战", "军事",
            "战术动作", "火力覆盖", "弹幕", "掩杀"]
OUT_OF_WORLD = ["现实", "真实世界", "人工智能", "模型", "程序", "公司", "上班",
                "手机", "电脑", "服务器"]


def slot_ok(tok):
    for prefix, table in SLOT_CATS:
        if tok.startswith(prefix) and len(tok) > len(prefix):
            return tok[len(prefix):] in table
    if tok in CLARIFY_OBJECTS:
        return True
    m = VALUE_RE.match(tok)
    if m:
        v = int(m.group(2))
        return 0 <= v <= 99 if m.group(1) == "血" else 0 <= v <= 30
    return False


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
    return hits


def shelled(text):
    for w in FILLER:
        if text.startswith(w) or text.endswith(w):
            return w
    return None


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


def common_checks(u, r, i, s):
    """所有样本共用的校验，返回 (ok, reason)。"""
    if not isinstance(u, str) or not isinstance(r, str):
        return False, "非字符串"
    u, r = u.strip(), r.strip()
    if not u or not r:
        return False, "空字段"
    if any(c in u for c in "<>|\n") or any(c in r for c in "<>|\n"):
        return False, "含非法字符"
    if not HAS_CJK.search(r):
        return False, "reply 无中文"
    if i not in INTENTS:
        return False, "意图非法: %r" % (i,)
    if not isinstance(s, list):
        return False, "slots 不是数组"
    s = [str(x).strip() for x in s if str(x).strip()]
    if len(s) > 3:
        return False, "槽位超过 3 个"
    if len(set(s)) != len(s):
        return False, "槽位重复"
    for t in s:
        if not slot_ok(t):
            return False, "槽位非法: %s" % t
    if len(r) > 30:
        return False, "reply 超过 30 字"
    w = shelled(r)
    if w:
        return False, "reply 带壳: %s" % w
    for h in banned(u) + banned(r):
        return False, h
    return True, ""


# ---------------------------------------------------------------- canonical
# 交叉标签冲突的裁决表（tools/resolve_conflicts.py 生成）。
# 同一句 user 在旧语料里可能被标成别的意图，新语料若与之冲突会教坏模型 ——
# 这里直接按表过滤：**不一致就丢**，绝不改标签（改标签等于我替模型编答案）。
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


def conflicts_with_canonical(user, intent):
    """True 表示该 user 的既定标签与 intent 不符，应丢弃。"""
    tbl = load_canonical()
    want = tbl.get(user)
    return want is not None and want != intent


def build_state(rows):
    """G_state：有前缀 / 无前缀两类，各自强约束。"""
    out = []
    reject = collections.Counter()
    stat = {"prefix": 0, "plain": 0}

    for r in rows:
        u, rep = r.get("user"), r.get("reply")
        intent, slots = r.get("intent"), r.get("slots", [])
        ok, why = common_checks(u, rep, intent, slots)
        if not ok:
            reject[why.split(":")[0].split(" ")[0]] += 1
            continue
        u, rep = u.strip(), rep.strip()
        slots = [str(x).strip() for x in slots if str(x).strip()]
        if not HAS_CJK.search(u):
            reject["user 无中文"] += 1
            continue
        if conflicts_with_canonical(u, intent):
            reject["与既有标签冲突"] += 1
            continue

        m = PREFIX_RE.match(u)
        if m:
            # (a) 有前缀：slots 必须逐字复述
            hp, am = int(m.group(1)), int(m.group(2))
            if intent != "REPORT_STATUS":
                reject["有前缀但意图不是 REPORT_STATUS"] += 1
                continue
            want = {"血%d" % hp, "弹%d" % am}
            got = set(slots)
            if got != want:
                reject["槽位未逐字复述"] += 1
                continue
            stat["prefix"] += 1
        else:
            # (b) 无前缀：不许报状态、不许有血/弹槽位
            if ANY_PREFIX_RE.match(u):
                reject["前缀格式不对"] += 1
                continue
            if intent == "REPORT_STATUS":
                reject["无前缀却报状态"] += 1
                continue
            if any(t.startswith("血") or t.startswith("弹") for t in slots):
                reject["无前缀却带血/弹槽位"] += 1
                continue
            if intent not in ("RETREAT", "CLARIFY", "COVER_ME", "REQUEST_SUPPORT", "CHAT"):
                reject["无前缀意图越界: " + intent] += 1
                continue
            stat["plain"] += 1
        out.append({"user": u, "reply": rep, "intent": intent, "slots": slots})

    print("G_state 通过 %d 条（有前缀 %d ｜ 无前缀 %d）"
          % (len(out), stat["prefix"], stat["plain"]))
    for k, v in reject.most_common(12):
        print("   拒 %-28s %d" % (k, v))
    return out, stat


def build_ack(rows):
    """G_tac_ack：招呼/催促 -> ACK，slots 必须空。"""
    out = []
    reject = collections.Counter()
    seen = set()
    for r in rows:
        u, rep = r.get("user"), r.get("reply")
        intent, slots = r.get("intent"), r.get("slots", [])
        ok, why = common_checks(u, rep, intent, slots)
        if not ok:
            reject[why.split(":")[0].split(" ")[0]] += 1
            continue
        u, rep = u.strip(), rep.strip()
        if intent != "ACK":
            reject["意图不是 ACK"] += 1
            continue
        if conflicts_with_canonical(u, "ACK"):
            reject["与既有标签冲突"] += 1
            continue
        if [str(x).strip() for x in slots if str(x).strip()]:
            reject["ACK 带槽位"] += 1
            continue
        if not (2 <= len(rep) <= 10):
            reject["reply 长度不在 2-10"] += 1
            continue
        # 同一个 user 允许多条不同回复：ACK 的回复池本来就有 59 种说法，
        # 「能听见吗 -> 听见了」「能听见吗 -> 在呢，听着」都是合法的。
        # v9 实测 `能听见吗` 全语料只有 1 条 ACK，被数百条 CHAT 招呼压过判成 CHAT，
        # 单条样本对 20M 模型等于没训。只去重完全相同的 (user, reply) 对。
        if (u, rep) in seen:
            reject["(user,reply) 完全重复"] += 1
            continue
        seen.add((u, rep))
        out.append({"user": u, "reply": rep, "intent": "ACK", "slots": []})

    print("G_tac_ack 通过 %d 条" % len(out))
    for k, v in reject.most_common(8):
        print("   拒 %-22s %d" % (k, v))
    return out


def write_seed(items, path, prefix):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, it in enumerate(items, 1):
            head = it["reply"]
            tail = SEP + CMD + it["intent"]
            if it["slots"]:
                tail += " " + " ".join(it["slots"])
            row = {
                "id": "%s-%06d" % (prefix, i),
                "turns": [
                    {"role": "user", "text": it["user"]},
                    {"role": "assistant", "text": head + tail + EOS},
                ],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("写出 -> %s（%d 条）" % (path, len(items)))


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="组装 G_state / G_tac_ack")
    ap.add_argument("--state", default=os.path.join(RAW, "G_state.jsonl"))
    ap.add_argument("--ack", default=os.path.join(RAW, "G_tac_ack.jsonl"))
    ap.add_argument("--out-state", default=os.path.join(SEED, "G_state.jsonl"))
    ap.add_argument("--out-ack", default=os.path.join(SEED, "G_tac_ack.jsonl"))
    args = ap.parse_args(argv)

    state, stat = build_state(load_jsonl(args.state))
    ack = build_ack(load_jsonl(args.ack))

    write_seed(state, args.out_state, "SEED-GSTATE")
    write_seed(ack, args.out_ack, "SEED-GACK")

    # 终检：任何一条 seed 里出现「无前缀 + 血/弹槽位」即为致命
    fatal = 0
    for it in state:
        if not ANY_PREFIX_RE.match(it["user"]):
            if any(t.startswith("血") or t.startswith("弹") for t in it["slots"]):
                fatal += 1
    print()
    print("终检：无前缀却带血/弹槽位 %d 条（必须为 0）" % fatal)
    if stat["prefix"] < 300 or stat["plain"] < 300:
        print("警告：样本量不足（有前缀 %d / 无前缀 %d，各需 ≥300）"
              % (stat["prefix"], stat["plain"]))
    return 0 if fatal == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
