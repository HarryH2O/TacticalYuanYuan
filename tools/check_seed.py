# -*- coding: utf-8 -*-
"""check_seed.py —— 战术语料种子文件校验器（v2）。

用法：
    python tools/check_seed.py corpus/seed/*.jsonl

v2 相对 v1 的变化（作者 2026-11-28 退回意见）：
  · 新增禁词：脏话、现实军事术语、现实世界词汇、ABCD 点 —— 一律 FAIL
  · 槽位地点表换成游戏枪战地图真实地标（18 个），删掉 点A/点B/点C/点D
  · 新增「近似重复」检查：只改语气词（收到没/收到没啊/收到没呗）视为重复

校验项（任一不通过即打印 FAIL 并以退出码 1 结束）：
    1. 每行是合法 JSON，且恰好含 id / turns 两个字段
    2. id 唯一、前缀合法、序号六位
    3. turns 恰好两轮，顺序为 user → assistant，role 值合法
    4. assistant.text 形如 回复<sep><cmd>意图 槽位…<eos>
    5. 意图在封闭集合内，槽位在封闭词表内，数量 0–3 且不重复
    6. 自然语言部分 1–30 个汉字，不含 < > | 与换行
    7. 同文件内 user.text 去重（含去语气词后的近似重复）
    8. 负样本（CLARIFY/REFUSE）占比 ≥ 20%
    9. user 与 assistant 正文都不含禁词
"""
import io
import json
import os
import re
import sys

INTENTS = {
    "MOVE_TO", "FOLLOW", "HOLD", "REGROUP", "RETREAT", "PUSH", "COVER_ME",
    "SUPPRESS", "FLANK", "CEASE_FIRE", "RELOAD", "SWITCH_WEAPON",
    "THROW_SMOKE", "THROW_FLASH", "THROW_FRAG", "SCOUT", "RESCUE",
    "REPORT_ENEMY", "REPORT_STATUS", "REQUEST_SUPPORT", "ACK", "REFUSE",
    "CLARIFY", "CHAT",
}

# 地点：游戏枪战地图真实地标（18）
LANDMARKS = {"高台", "低地", "楼梯", "门口", "房顶", "洞口", "隧道", "桥", "路口",
             "广场", "箱子", "墙后", "拐角", "通道", "开阔地", "出生点", "撤离点", "补给点"}
# 方位 12
DIRECTIONS = {"东", "南", "西", "北", "东北", "东南", "西北", "西南", "前", "后", "左", "右"}
COUNTS = {"一", "两", "三", "多"}
DISTANCES = {"近", "中", "远"}
TARGETS = {"我", "队友", "全体"}
WEAPONS = {"步枪", "狙", "冲锋", "手枪"}
CLARIFY_OBJECTS = {"地点", "目标", "方位", "指令"}

NEGATIVE = {"CLARIFY", "REFUSE"}

ID_RE = re.compile(r"^[A-Z]+-[A-Z]+-\d{6}$")
VALUE_RE = re.compile(r"^(血|弹)(\d{1,3})$")
HAS_CJK = re.compile(r"[\u4e00-\u9fff]")

# ---- 禁词 ----------------------------------------------------------------
# 脏话：整句里出现即 FAIL
PROFANITY = ["他妈", "妈的", "傻逼", "煞笔", "草泥", "尼玛", "滚蛋", "废物", "垃圾",
             "去死", "脑残", "狗日", "操你", "你妈", "TMD", "nmsl"]
# 现实军事术语
MILITARY = ["火力压制", "压制火力", "侧翼包抄", "战术迂回", "阵地", "交叉火力",
            "掩护射击", "战术协同", "纵深", "突击队", "班组", "作战", "军事",
            "战术动作", "火力覆盖", "弹幕", "掩杀"]
# 现实世界 / 出戏词汇
OUT_OF_WORLD = ["现实", "真实世界", "人类", "AI", "人工智能", "模型", "程序",
                "机器人", "公司", "上班", "吃饭", "天气", "天气怎么样", "手机",
                "电脑", "游戏外", "服务器主"]
# ABCD 点
POINT_ABCD = re.compile(r"[ABCDabcd]\s*点|点\s*[ABCDabcd]")

# 语气词：做近似重复判断时剥掉
FILLER = "啊呗呢呀啦嘛哦哈吧么的了"
PUNCT = "，。！？、,.!?~ 　"


def slot_ok(tok):
    """槽位合法性：类别名 + 值，或澄清对象裸词，或血/弹数值。"""
    if tok in CLARIFY_OBJECTS:
        return True
    for prefix, table in (("地点", LANDMARKS), ("方位", DIRECTIONS),
                          ("数量", COUNTS), ("距离", DISTANCES),
                          ("目标", TARGETS), ("武器", WEAPONS)):
        if tok.startswith(prefix) and len(tok) > len(prefix):
            return tok[len(prefix):] in table
    m = VALUE_RE.match(tok)
    if m:
        v = int(m.group(2))
        return 0 <= v <= 99 if m.group(1) == "血" else 0 <= v <= 30
    return False


def normalize(text):
    """去掉状态前缀、语气词、标点，用于近似重复判定。"""
    t = re.sub(r"^\[[^\]]*\]\s*", "", text)
    for ch in PUNCT:
        t = t.replace(ch, "")
    return "".join(ch for ch in t if ch not in FILLER)


def banned_hits(text):
    """返回该文本命中的禁词列表。"""
    hits = []
    for w in PROFANITY:
        if w in text:
            hits.append("脏话:" + w)
    for w in MILITARY:
        if w in text:
            hits.append("军语:" + w)
    for w in OUT_OF_WORLD:
        if w in text:
            hits.append("出戏:" + w)
    m = POINT_ABCD.search(text)
    if m:
        hits.append("ABCD点:" + m.group(0))
    return hits


def check_file(path):
    errors = []
    if not os.path.isfile(path):
        return ["文件不存在: %s" % path], {}

    ids = set()
    users = set()
    users_norm = {}
    total = 0
    negative = 0
    intent_hist = {}

    with io.open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            where = "%s:%d" % (os.path.basename(path), lineno)

            try:
                obj = json.loads(line)
            except Exception as exc:
                errors.append("%s JSON 解析失败: %s" % (where, exc))
                continue

            if set(obj) != {"id", "turns"}:
                errors.append("%s 字段必须恰好是 id/turns，实际 %s" % (where, sorted(obj)))
                continue

            sid = obj["id"]
            if not isinstance(sid, str) or not ID_RE.match(sid):
                errors.append("%s id 格式非法: %r" % (where, sid))
            elif sid in ids:
                errors.append("%s id 重复: %s" % (where, sid))
            else:
                ids.add(sid)

            turns = obj["turns"]
            if not isinstance(turns, list) or len(turns) != 2:
                errors.append("%s turns 必须恰好两轮" % where)
                continue
            if [t.get("role") for t in turns] != ["user", "assistant"]:
                errors.append("%s turns 顺序必须 user → assistant" % where)
                continue

            user_text = turns[0].get("text", "")
            asst_text = turns[1].get("text", "")
            if not isinstance(user_text, str) or not user_text.strip():
                errors.append("%s user.text 为空" % where)
                continue

            # 7. user 去重（精确 + 去语气词近似）
            if user_text in users:
                errors.append("%s user.text 重复: %s" % (where, user_text[:20]))
            else:
                users.add(user_text)
                norm = normalize(user_text)
                if len(norm) >= 2:
                    if norm in users_norm:
                        errors.append("%s user.text 近似重复（只改语气词）: %s ≈ %s"
                                      % (where, user_text[:20], users_norm[norm]))
                    else:
                        users_norm[norm] = user_text[:20]

            # 9. 禁词
            for h in banned_hits(user_text):
                errors.append("%s user 含%s: %s" % (where, h, user_text[:30]))

            if "<sep>" not in asst_text or not asst_text.endswith("<eos>"):
                errors.append("%s assistant 缺少 <sep> 或 <eos>: %s" % (where, asst_text[:40]))
                continue

            head, tail = asst_text.split("<sep>", 1)
            if not head or not HAS_CJK.search(head):
                errors.append("%s 自然语言部分为空或无中文" % where)
            if len(head) > 30:
                errors.append("%s 自然语言部分超过 30 字（%d）" % (where, len(head)))
            if any(c in head for c in "<>|\n"):
                errors.append("%s 自然语言部分含非法字符" % where)
            for h in banned_hits(head):
                errors.append("%s assistant 含%s: %s" % (where, h, head[:30]))

            if not tail.startswith("<cmd>"):
                errors.append("%s <sep> 后必须以 <cmd> 开头" % where)
                continue
            body = tail[len("<cmd>"):-len("<eos>")]
            parts = body.split()
            if not parts:
                errors.append("%s <cmd> 段为空" % where)
                continue
            intent = parts[0]
            if intent not in INTENTS:
                errors.append("%s 意图不在封闭集合: %s" % (where, intent))
                continue
            slots = parts[1:]
            intent_hist[intent] = intent_hist.get(intent, 0) + 1
            if intent in NEGATIVE:
                negative += 1
            if len(slots) > 3:
                errors.append("%s 槽位超过 3 个: %s" % (where, " ".join(slots)))
            if len(set(slots)) != len(slots):
                errors.append("%s 槽位重复: %s" % (where, " ".join(slots)))
            for s in slots:
                if not slot_ok(s):
                    errors.append("%s 槽位不在词表内: %s" % (where, s))

    if total == 0:
        errors.append("%s 没有任何样本" % path)
    elif negative / total < 0.20:
        errors.append("%s 负样本占比 %.1f%% < 20%%" % (path, 100.0 * negative / total))

    stats = {"total": total, "negative": negative, "unique_user": len(users),
             "intents": intent_hist}
    return errors, stats


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    paths = argv[1:]
    if not paths:
        print("用法: python tools/check_seed.py <file.jsonl> [...]")
        return 2

    failed = 0
    for p in paths:
        errors, stats = check_file(p)
        name = os.path.basename(p)
        if errors:
            failed += 1
            print("FAIL %s  (%d 处问题)" % (name, len(errors)))
            for e in errors[:25]:
                print("   - " + e)
            if len(errors) > 25:
                print("   … 其余 %d 处省略" % (len(errors) - 25))
        else:
            intents = stats["intents"]
            top = sorted(intents.items(), key=lambda kv: -kv[1])[:5]
            print("OK   %s  %d 条 | 负样本 %.1f%% | 意图 %d 种 | top: %s"
                  % (name, stats["total"], 100.0 * stats["negative"] / max(1, stats["total"]),
                     len(intents), " ".join("%s=%d" % kv for kv in top)))
    print("---- %d/%d 通过 ----" % (len(paths) - failed, len(paths)))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
