# -*- coding: utf-8 -*-
"""assemble_corpus.py —— 把教师模型的原始输出组装成训练语料。

教师只产 {user, reply, intent, slots}，本脚本负责：
  1. 校验意图 / 槽位在封闭集合内
  2. 组装成 {"id","turns"} 格式，补 <sep><cmd>…<eos>
  3. 去重（精确 + 去语气词近似）
  4. 统计并报告

用法：
    # 单文件组装
    python tools/assemble_corpus.py --raw corpus/raw/A_part01.jsonl --out corpus/seed/A_mobility.jsonl
    # 追加（多个 part 合成一个组）
    python tools/assemble_corpus.py --raw corpus/raw/A_part02.jsonl --out corpus/seed/A_mobility.jsonl --append
    # 批量：把 corpus/raw 下所有 X_part*.jsonl 按 X 分组
    python tools/assemble_corpus.py --batch
"""
import argparse
import glob
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW_DIR = os.path.join(ROOT, "corpus", "raw")
SEED_DIR = os.path.join(ROOT, "corpus", "seed")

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
HAS_CJK = re.compile(r"[\u4e00-\u9fff]")
FILLER = "啊呗呢呀啦嘛哦哈吧么的了"
PUNCT = "，。！？、,.!?~ 　"
PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")

PROFANITY = ["他妈", "妈的", "傻逼", "煞笔", "草泥", "尼玛", "滚蛋", "废物", "垃圾",
             "去死", "脑残", "狗日", "操你", "你妈", "TMD", "nmsl"]
MILITARY = ["火力压制", "压制火力", "侧翼包抄", "战术迂回", "阵地", "交叉火力",
            "掩护射击", "战术协同", "纵深", "突击队", "班组", "作战", "军事",
            "战术动作", "火力覆盖", "弹幕", "掩杀"]
OUT_OF_WORLD = ["现实", "真实世界", "人类", "AI", "人工智能", "模型", "程序",
                "机器人", "公司", "上班", "吃饭", "天气", "手机", "电脑", "服务器主"]
POINT_ABCD = re.compile(r"[ABCDabcd]\s*点|点\s*[ABCDabcd]")
# 书面语 / 卖萌：玩家不会这么说话
STILTED = ["请前往", "建议您", "请注意", "收到指令", "立即执行", "执行任务",
           "为您", "我方", "贵方", "恳请", "烦请", "遵照", "汇报如下",
           "已完成", "待命中", "遵命", "是的长官"]
MOE = ["~", "～", "qwq", "233", "哈哈", "嘿嘿", "喵"]


def norm_text(text):
    t = PREFIX_RE.sub("", text)
    for ch in PUNCT:
        t = t.replace(ch, "")
    return "".join(ch for ch in t if ch not in FILLER)


def banned(text):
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
    for w in STILTED:
        if w in text:
            hits.append("书面语:" + w)
    for w in MOE:
        if w in text:
            hits.append("卖萌:" + w)
    m = POINT_ABCD.search(text)
    if m:
        hits.append("ABCD点:" + m.group(0))
    return hits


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


def load_raw(path):
    """读教师输出：JSONL，也容忍整文件是一个数组 / 被 ``` 包住。"""
    with io.open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n", "", text)
        text = re.sub(r"\n```$", "", text).strip()
    items = []
    if text.startswith("["):
        try:
            items = json.loads(text)
        except Exception:
            items = []
    if not items:
        for lineno, line in enumerate(text.splitlines(), 1):
            line = line.strip().rstrip(",")
            if not line or line in ("[", "]"):
                continue
            try:
                items.append(json.loads(line))
            except Exception as exc:
                print("  ! 第 %d 行 JSON 失败: %s" % (lineno, exc))
    return items


def validate_item(it):
    """返回 (ok, reason, cleaned)。"""
    if not isinstance(it, dict):
        return False, "不是对象", None
    u = it.get("user")
    r = it.get("reply")
    i = it.get("intent")
    s = it.get("slots", [])
    if not isinstance(u, str) or not u.strip():
        return False, "user 为空", None
    if not isinstance(r, str) or not r.strip():
        return False, "reply 为空", None
    if not isinstance(i, str) or i not in INTENTS:
        return False, "意图非法: %r" % (i,), None
    if not isinstance(s, list):
        return False, "slots 不是数组", None
    s = [str(x).strip() for x in s if str(x).strip()]
    if len(s) > 3:
        return False, "槽位超过 3 个", None
    if len(set(s)) != len(s):
        return False, "槽位重复", None
    for t in s:
        if not slot_ok(t):
            return False, "槽位非法: %s" % t, None

    u = u.strip()
    r = r.strip()
    if len(r) > 30:
        return False, "reply 超过 30 字", None
    if any(c in r for c in "<>|\n"):
        return False, "reply 含非法字符", None
    if not HAS_CJK.search(r):
        return False, "reply 无中文", None
    if any(c in u for c in "<>|\n"):
        return False, "user 含非法字符", None

    for h in banned(u):
        return False, "user 含%s" % h, None
    for h in banned(r):
        return False, "reply 含%s" % h, None

    return True, "", {"user": u, "reply": r, "intent": i, "slots": s}


def assemble(raw_paths, out_path, append, prefix, start_no=1):
    seen_user = set()
    seen_norm = {}
    rows = []
    rejects = {}

    if append and os.path.isfile(out_path):
        with io.open(out_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    old = json.loads(line)
                except Exception:
                    continue
                rows.append(old)
                for t in old.get("turns", []):
                    if t.get("role") == "user":
                        u = t.get("text", "")
                        seen_user.add(u)
                        seen_norm[norm_text(u)] = u[:20]

    added = 0
    for rp in raw_paths:
        items = load_raw(rp)
        print("  %s -> %d 条原始" % (os.path.basename(rp), len(items)))
        for it in items:
            ok, why, c = validate_item(it)
            if not ok:
                rejects[why] = rejects.get(why, 0) + 1
                continue
            u = c["user"]
            if u in seen_user:
                rejects["user 重复"] = rejects.get("user 重复", 0) + 1
                continue
            n = norm_text(u)
            if len(n) >= 2 and n in seen_norm:
                rejects["user 近似重复"] = rejects.get("user 近似重复", 0) + 1
                continue
            seen_user.add(u)
            seen_norm[n] = u[:20]
            cmd = c["intent"] + ((" " + " ".join(c["slots"])) if c["slots"] else "")
            text = "%s<sep><cmd>%s<eos>" % (c["reply"], cmd)
            rows.append({"id": "", "turns": [
                {"role": "user", "text": u},
                {"role": "assistant", "text": text}]})
            added += 1

    # 重新编号，保证 id 连续唯一
    for idx, row in enumerate(rows, 1):
        row["id"] = "SEED-%s-%06d" % (prefix, idx)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with io.open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("  新增 %d 条 | 总计 %d 条 -> %s" % (added, len(rows), os.path.basename(out_path)))
    if rejects:
        top = sorted(rejects.items(), key=lambda kv: -kv[1])[:8]
        print("  剔除: " + "  ".join("%s=%d" % kv for kv in top))
    return len(rows)


GROUP_OF = {"A": ("A_mobility", "MOBIL"), "B": ("B_firefight", "FIRE"),
            "C": ("C_intel", "INTEL"), "D": ("D_social", "SOCIA")}


def batch():
    os.makedirs(SEED_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*_part*.jsonl")))
    if not files:
        print("corpus/raw 下没有 *_part*.jsonl")
        return 1
    by_group = {}
    for p in files:
        base = os.path.basename(p)
        g = base[0].upper()
        by_group.setdefault(g, []).append(p)
    for g in sorted(by_group):
        if g not in GROUP_OF:
            print("跳过未知组: %s" % g)
            continue
        name, prefix = GROUP_OF[g]
        out = os.path.join(SEED_DIR, name + ".jsonl")
        print("== %s 组" % g)
        assemble(sorted(by_group[g]), out, append=False, prefix=prefix)
    return 0


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", default=[])
    ap.add_argument("--out", default="")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--prefix", default="GEN")
    ap.add_argument("--batch", action="store_true")
    args = ap.parse_args(argv[1:])

    if args.batch:
        return batch()
    if not args.raw or not args.out:
        print("用法: --raw <file...> --out <file> [--append] [--prefix MOBIL]")
        return 2
    assemble(args.raw, args.out, args.append, args.prefix)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
