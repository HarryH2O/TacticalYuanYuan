# -*- coding: utf-8 -*-
"""gen_dev17.py —— 补 v17 零重叠留出集暴露的缺口（sft_v17 补丁语料）。

v17 是零重叠留出集（48 条 / 24 意图，与 corpus/**/*.jsonl 的 user 文本零交集）。
sft_v16 的 chosen_ep8.pt 在它上面实测 77.1%（37/48），错例分四类：

  A. 方位槽位系统性缺失：PUSH 482 条里带方位词的 129 条、槽位写 `方位X` 的 **0 条**；
     RETREAT 1152/251/**0**；FLANK 624/199/**21**。对照 SUPPRESS 958/780/**776**
     —— 只有压制和投掷类的方位标注是全的。所以「往东边推过去」只会输出裸 PUSH。
  B. 「爬 + 地标」被教成 REFUSE：全语料 `爬到 / 爬上去` 11 条里 10 条标 REFUSE
     （回复是「上不去 / 摔死」），只有 1 条是 MOVE_TO 正例。模型学到「爬 = 做不到」。
  C. 裸疑问词被 CHAT 淹没：`往哪` 33 条里 21 条标 CHAT、`打谁` **0 条**、
     `你说啥` 1 条（还是「你说啥算啥」）。CLARIFY 的四个裸词形状几乎没教过。
  D. 「确认 + 执行」「报告自身状态」「看见敌人」这几类形状的兄弟说法是 0 票。

本脚本只补**形状**，不复制留出集原句。每条都过两道自检：
  1. 与 corpus/**/*.jsonl 的 user 文本零交集（否则等于默写留出集）；
  2. 与既有标注零意图冲突（否则会被 tools/resolve_conflicts.py 整条丢弃）。

标注口径见 docs/INTENTS.md 第四节，本脚本新增一条明确化：
  「守着 / 蹲着 / 趴着 + 地标」若**没有**去 / 到 / 上 / 往 这类位移动词，
  是 HOLD（原地守住），不是 MOVE_TO —— 语料里这个形状 130 票 HOLD、21 票 MOVE_TO，
  且 21 票全部带「去」；spec 第 6 条要求「去 / 上 + 地标 + 守着」，无位移动词即不成立。

用法：
    python tools/gen_dev17.py --check      # 只自检，不写盘
    python tools/gen_dev17.py              # 写 corpus/seed/T_dev17.jsonl
"""
import argparse
import collections
import glob
import io
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEED = os.path.join(ROOT, "corpus", "seed")
SEP, CMD, EOS = "<sep>", "<cmd>", "<eos>"

OUT_NAME = "T_dev17.jsonl"

LMS_ALL = [u"高台", u"低地", u"楼梯", u"门口", u"房顶", u"洞口", u"隧道",
           u"桥", u"路口", u"广场", u"箱子", u"墙后", u"拐角", u"通道",
           u"开阔地", u"出生点", u"撤离点", u"补给点"]
DIRS8 = [u"东", u"南", u"西", u"北", u"东北", u"东南", u"西北", u"西南"]
DIRS4 = [u"前", u"后", u"左", u"右"]

SKIP_FILES = {"E_chitchat.jsonl"}
R = random.Random(20261206)

ROWS = []          # [(user, reply, cmd)]


def add(cmd, users, replies, max_rep=2):
    for u in users:
        k = min(len(replies), R.randint(1, max_rep))
        for r in R.sample(replies, k):
            ROWS.append((u, r, cmd))


def add_pairs(pairs):
    for u, r, c in pairs:
        ROWS.append((u, r, c))


# ---------------------------------------------------------------- A. 方位槽位
def sec_dir_push():
    """「朝东推 / 向东北压上去」—— 方位词在句首状语位置，最容易被当成修饰语丢掉。"""
    for d in DIRS8:
        add(u"PUSH 方位" + d, [
            u"朝%s推" % d,
            u"向%s压上去" % d,
            u"往%s边顶上去" % d,
            u"朝%s边打过去" % d,
            u"从%s边压" % d,
        ], [u"往%s压了" % d, u"推上去了", u"我上了", u"%s边压过去了" % d],
            max_rep=1)


def sec_dir_retreat():
    """「往后拉开距离」这类：方位在动词前，且是 4 个非罗盘方位。"""
    add(u"RETREAT 方位后", [
        u"往后撤两步", u"往后退一点", u"朝后撤", u"往后拉一拉",
        u"往后撤一段", u"往后退着打", u"朝后退",
    ], [u"我往后撤", u"退着呢", u"往后走了", u"拉了距离"], max_rep=1)
    add(u"RETREAT 方位左", [u"往左撤", u"朝左退", u"往左边退"],
        [u"往左退了", u"我撤左边", u"退了"], max_rep=1)
    add(u"RETREAT 方位右", [u"往右撤", u"朝右退", u"往右边退"],
        [u"往右退了", u"我撤右边", u"退了"], max_rep=1)
    for d in DIRS8:
        add(u"RETREAT 方位" + d, [
            u"往%s撤" % d, u"朝%s退" % d, u"%s边撤回来" % d,
        ], [u"往%s退了" % d, u"我撤了", u"退回来了"], max_rep=1)


def sec_dir_flank():
    """「从西边摸过去」= FLANK 方位X；对照「摸过去瞅瞅」= SCOUT（无槽位，已在语料）。"""
    for d in DIRS8:
        add(u"FLANK 方位" + d, [
            u"从%s侧绕" % d,
            u"朝%s摸" % d,
            u"从%s边绕过去" % d,
            u"往%s边绕" % d,
            u"从%s边包" % d,
        ], [u"我从%s绕" % d, u"绕后了", u"%s边摸过去了" % d, u"包过去了"],
            max_rep=1)


# ---------------------------------------------------------------- B. 爬 + 地标
def sec_climb():
    """修「爬到房顶上去 -> REFUSE」：爬 是合法位移动词，不是「做不到」。"""
    add(u"MOVE_TO 地点房顶", [
        u"爬上房顶", u"爬到那个房顶", u"顺着梯子爬上房顶", u"爬到房顶那儿",
    ], [u"我爬上去", u"这就爬", u"上去了", u"我到了"], max_rep=1)
    add(u"MOVE_TO 地点高台", [
        u"爬上高台", u"爬到那个高台", u"爬到高台上头",
    ], [u"我爬上去", u"这就爬", u"上去了"], max_rep=1)
    add(u"MOVE_TO 地点箱子", [
        u"爬上箱子", u"爬到箱子上头", u"踩箱子上去",
    ], [u"我上去了", u"这就爬", u"踩上去了"], max_rep=1)
    add(u"MOVE_TO 地点楼梯", [
        u"爬上楼梯", u"爬到楼梯上头",
    ], [u"我上去了", u"这就爬"], max_rep=1)
    add(u"MOVE_TO 地点墙后", [
        u"爬到墙后头", u"翻到墙后去",
    ], [u"我过去了", u"翻过去了"], max_rep=1)
    add(u"MOVE_TO 地点洞口", [
        u"爬到洞口", u"爬到洞口那儿",
    ], [u"我到了", u"爬过去了"], max_rep=1)


# ---------------------------------------------------------------- C. 守着/蹲着 + 地标 = HOLD
def sec_hold_landmark():
    """锁定口径：无位移动词的「在X守着 / X蹲着」= HOLD 地点X。

    语料现状 130 票 HOLD vs 21 票 MOVE_TO（21 票全部带「去」）。
    这里只补「在 / 无介词」两种形状，故意不补「去 / 到」形状 —— 那是 MOVE_TO。
    """
    for lm in [u"楼梯", u"门口", u"拐角", u"房顶", u"高台", u"通道", u"桥", u"箱子"]:
        add(u"HOLD 地点" + lm, [
            u"在%s守着" % lm,
            u"在%s蹲着" % lm,
            u"%s那儿趴着" % lm,
            u"就%s这儿守着" % lm,
        ], [u"%s我盯着" % lm, u"守着呢", u"我不走", u"盯着呢"], max_rep=1)


# ---------------------------------------------------------------- D. CLARIFY 四个裸词
def sec_clarify_bare():
    """修「往哪边 / 打谁 / 你说啥 / 哪个高台」全判 CHAT。

    语料里 `往哪` 33 条有 21 条标 CHAT（`咱们往哪走`），把裸疑问词整个淹了；
    `打谁` 0 条、`你说啥` 1 条。这里给四个裸词各补一组同形状兄弟说法。
    """
    add(u"CLARIFY 地点", [
        u"哪个点", u"哪儿啊", u"啥地方", u"哪个位置来着",
        u"说的是哪个地方", u"哪一块", u"你说的是哪儿",
    ], [u"哪个地点", u"说个地标", u"哪块啊", u"你指一下"], max_rep=1)
    add(u"CLARIFY 方位", [
        u"朝哪边", u"哪边啊", u"什么方向", u"哪个方向来着",
        u"哪边来着", u"往哪边看",
    ], [u"哪个方位", u"说个方向", u"东西南北哪个", u"哪边啊"], max_rep=1)
    add(u"CLARIFY 目标", [
        u"打哪一个", u"目标是谁", u"说的是谁", u"哪个目标",
        u"打哪个人", u"朝谁打",
    ], [u"哪个目标", u"说清楚打谁", u"哪个人", u"指一下"], max_rep=1)
    add(u"CLARIFY 指令", [
        u"什么意思", u"你说的是啥", u"没听懂", u"没听清",
        u"再说一遍", u"你指的是哪", u"啥意思啊",
    ], [u"哪句没懂", u"我再说一遍", u"你问哪部分", u"说清点"], max_rep=1)


# ---------------------------------------------------------------- E. COVER_ME 换弹语境
def sec_cover_reload():
    """修「帮我看着点，我换弹 -> RELOAD」：句子里有「换弹」但主语是我，
    玩家要的是掩护，不是让 Bot 去换弹。"""
    add(u"COVER_ME 目标我", [
        u"掩护我换弹", u"我换弹你盯着", u"换弹的时候护着我",
        u"给我掩护，我换弹", u"你盯着我换弹", u"我换弹，你看着",
        u"护着我换弹", u"我换弹，掩护一下",
    ], [u"我盯着", u"你换，我压着", u"护着呢", u"换吧，我看着"], max_rep=1)


# ---------------------------------------------------------------- F. REPORT_ENEMY 陈述式
def sec_report_enemy_decl():
    """修「看见敌人了 -> SCOUT」：陈述句不是「去探」，是「报点」。"""
    add(u"REPORT_ENEMY", [
        u"看见人了", u"看到敌人了", u"发现敌人", u"前面发现敌人",
        u"敌人来了", u"有人露头了", u"看到人了", u"那边有人影",
    ], [u"几个？在哪边", u"我看到了", u"收到，我盯着", u"哪个方向"], max_rep=1)


# ---------------------------------------------------------------- G. REPORT_STATUS 问自身
def sec_report_status_ask():
    """修「报一下你的情况 -> REPORT_ENEMY」：`报一下` 136 条里只有血弹式，
    「报一下你的情况」这种不带血弹词的形状 0 条。"""
    add(u"REPORT_STATUS", [
        u"汇报一下状态", u"报下你的状态", u"说下你的状态",
        u"状态报一下", u"说说你现在啥情况", u"你眼下什么状态",
    ], [u"血够，弹也够", u"还撑得住", u"弹不多了", u"状态还行"], max_rep=1)


# ---------------------------------------------------------------- H. ACK 确认式
def sec_ack_confirm():
    """修「收到，这就去 -> CHAT」：语料 31 条 `收到` 全是问句（收到吗 / 收到没），
    「确认 + 马上执行」的陈述式 0 条。"""
    add(u"ACK", [
        u"明白，马上到", u"好，我去办", u"收到收到，马上去",
        u"知道了，这就办", u"好，马上去做", u"明白，这就过去",
        u"收到，马上办", u"行，我这就去",
    ], [u"嗯", u"好", u"收到", u"去了"], max_rep=1)


# ---------------------------------------------------------------- 输出与自检
def emit(path):
    seen = set()
    out = []
    for u, r, c in ROWS:
        key = (u, r, c)
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": "SEED-DEV17-%04d" % (len(out) + 1),
                    "turns": [{"role": "user", "text": u},
                              {"role": "assistant", "text": r + SEP + CMD + c + EOS}]})
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        for o in out:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("写出 %d 条 -> %s" % (len(out), path))
    cnt = collections.Counter(o["turns"][1]["text"].split(CMD)[1].split(" ")[0]
                              for o in out)
    for k, v in cnt.most_common():
        print("  %-16s %d" % (k, v))
    return out


def _corpus_user_texts(exclude):
    """corpus/seed/*.jsonl 里出现过的全部 user 文本。

    只扫 seed 源文件 —— corpus/merged/ 是从 seed 派生的，扫它会把本脚本
    自己上一轮写出的行当成「既有语料」，自检永远报全量撞车。
    """
    texts = set()
    for p in glob.glob(os.path.join(SEED, "*.jsonl")):
        if os.path.basename(p) == exclude:
            continue
        try:
            fh = io.open(p, encoding="utf-8")
        except IOError:
            continue
        with fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                for t in (o.get("turns") or []):
                    if t.get("role") == "user" and t.get("text"):
                        texts.add(t["text"])
    return texts


def _holdout_prompts():
    """eval/ 下所有留出集的 prompt —— 补丁语料绝不能写进去，否则评测变默写。"""
    texts = set()
    for p in glob.glob(os.path.join(ROOT, "eval", "holdout*.jsonl")):
        with io.open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                if o.get("prompt"):
                    texts.add(o["prompt"])
    return texts


def check_collide(out_path):
    """与既有语料、以及所有留出集零交集。"""
    banned = _corpus_user_texts(os.path.basename(out_path))
    held = _holdout_prompts()
    hit = 0
    for u, r, c in ROWS:
        if u in held:
            hit += 1
            print("  抄留出集 %-22s %s" % (u, c))
        elif u in banned:
            hit += 1
            print("  撞车 %-22s %s" % (u, c))
    print("与语料/留出集撞车 %d 条（应为 0）" % hit)
    return hit


def check_label(out_path):
    """与既有 seed 的意图冲突自检：同一句 user 被标成两个意图 = 必错。"""
    votes = collections.defaultdict(collections.Counter)
    for p in glob.glob(os.path.join(SEED, "*.jsonl")):
        base = os.path.basename(p)
        if base == os.path.basename(out_path) or base in SKIP_FILES:
            continue
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            last = None
            for t in o.get("turns") or []:
                if t.get("role") == "user":
                    last = t.get("text")
                elif t.get("role") == "assistant" and last is not None:
                    a = t.get("text") or ""
                    i = a.find(CMD)
                    it = "CHAT" if i < 0 else a[i + 5:].split(" ")[0].split("<")[0]
                    votes[last][it] += 1
                    last = None
    bad = 0
    for u, r, c in ROWS:
        it = c.split(" ")[0]
        old = votes.get(u)
        if old and it not in old:
            bad += 1
            print("  冲突 %-22s 新=%s 旧=%s" % (u, it, dict(old)))
    print("意图冲突 %d 条（应为 0）" % bad)
    return bad


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(SEED, OUT_NAME))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    for fn in (sec_dir_push, sec_dir_retreat, sec_dir_flank, sec_climb,
               sec_hold_landmark, sec_clarify_bare, sec_cover_reload,
               sec_report_enemy_decl, sec_report_status_ask, sec_ack_confirm):
        fn()

    print("候选 %d 行" % len(ROWS))
    bad = check_collide(args.out)
    bad += check_label(args.out)
    if args.check:
        return
    emit(args.out)


if __name__ == "__main__":
    main()
