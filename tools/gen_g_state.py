# -*- coding: utf-8 -*-
"""gen_g_state.py —— 生成 G_state（状态纪律）与 G_tac_ack（短招呼确认）。

这两份语料修的是 sft_v7 探针暴露的两个结构性硬伤：

  1. **编造状态**：`我血不多了`（没带前缀）→ `REPORT_STATUS 血2 弹2`。
     数字是凭空生成的。修法是让语料同时包含两类样本：
       (a) 带 `[血N 弹M]` 前缀 —— 槽位必须逐字复述前缀数字
       (b) 不带前缀 —— 绝不出现 血/弹 槽位
     两者成对出现，模型才能学到「有数据才报，没数据不许编」。

  2. **短招呼脱靶**：`说句话` → `ACK` 方向对，但 `你怎么不说话` → 答非所问。
     ACK 的触发面太窄，需要用大量「纯招呼/催促、无战术内容」的输入补足。

与上一版语料的区别：回复不再套「我跟你讲…你看着办」的壳，
每条 reply 自己就是完整的一句话。

用法：
    python tools/gen_g_state.py
    python tools/gen_g_state.py --state-n 320 --ack-n 260
"""
import argparse
import io
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "corpus", "raw")

LANDMARKS = ["高台", "低地", "楼梯", "门口", "房顶", "洞口", "隧道", "桥", "路口",
             "广场", "箱子", "墙后", "拐角", "通道", "开阔地", "出生点", "撤离点", "补给点"]
DIRS = ["东", "南", "西", "北", "东北", "东南", "西北", "西南", "前", "后", "左", "右"]
TARGETS = ["我", "队友", "你"]


# ======================================================================
# (a) 带状态前缀：user 报状态，slots 逐字复述数字
# ======================================================================
# 每条模板是 (user 文本, 适用条件, 回复池)
# 条件：low_hp / low_ammo / both_low / fine —— 决定回复说什么，避免「血90」还回「快躲」
# 只保留「真·问句」——玩家在问 Bot 自己的状态，Bot 才有资格报数字。
# 玩家第一人称自述（我血不多了 / 我没子弹了 / 我残血了 …）不属于这里：
# 那些输入没有数字可复述，标成 REPORT_STATUS 就是在教模型编造，
# 它们已在 state_plain_data.GROUPS 里归为 RETREAT。
STATUS_TPL = [
    ("自己什么情况", "any",
     ["我血%d弹%d，还撑得住", "报一下：血%d弹%d", "血%d弹%d，能用"]),
    ("报下状态", "any",
     ["血%d弹%d", "我这边血%d弹%d", "血%d弹%d，还行"]),
]


def pick_condition(hp, ammo):
    low_hp = hp <= 25
    low_ammo = ammo <= 3
    if low_hp and low_ammo:
        return "both_low"
    if low_hp:
        return "low_hp"
    if low_ammo:
        return "low_ammo"
    return "fine"


def gen_state_prefix(rng, n):
    """生成 (a) 类：带 [血N 弹M] 前缀的样本。"""
    out = []
    seen = set()
    # 覆盖全区间：低血、低弹、双低、健康
    buckets = [(1, 20, 0, 3), (21, 50, 0, 8), (51, 99, 9, 30), (1, 99, 4, 30)]
    guard = 0
    while len(out) < n and guard < n * 40:
        guard += 1
        lo_hp, hi_hp, lo_am, hi_am = buckets[len(out) % len(buckets)]
        hp = rng.randint(lo_hp, hi_hp)
        ammo = rng.randint(lo_am, hi_am)
        cond = pick_condition(hp, ammo)
        tpl, need, replies = rng.choice(STATUS_TPL)
        if need != "any" and need != cond:
            continue
        user = "[血%d 弹%d] %s" % (hp, ammo, tpl)
        if user in seen:
            continue
        seen.add(user)
        rep = rng.choice(replies)
        if "%d" in rep:
            rep = rep % (hp, ammo)
        slots = ["血%d" % hp, "弹%d" % ammo]
        out.append({"user": user, "reply": rep, "intent": "REPORT_STATUS", "slots": slots})
    return out


# ======================================================================
# (b) 无状态前缀：绝不出现 血/弹 槽位
# ======================================================================
# (user, intent, slots, reply)
def gen_state_plain(rng, n, per_user=3):
    """生成 (b) 类：无前缀、无血/弹槽位。

    按语义组轮转：每组内 user 唯一，reply 按序错位轮转（同组回复数 <= user 数时
    每条 reply 复用次数接近 1），slot 从池里随机取 —— 保证「同义不同说法」都能
    落到同一个正确意图上，而不是一条 reply 刷满全组。

    per_user：每个说法配几条不同回复。原实现「一个 user 一条回复」，
    322 个说法共 322 条 —— v9 实测 `冲不冲` 全语料只有 1 条 CLARIFY，
    模型没见过第二次，直接判成 CHAT。20M 模型学的是频次，单条等于没训。
    """
    from state_plain_data import GROUPS

    out = []
    for users, intent, slot_pool, replies in GROUPS:
        order = list(users)
        rng.shuffle(order)
        m = len(replies)
        for i, user in enumerate(order):
            # 同一 user 的多条样本用不同的 reply / slot，避免完全重复被去重
            for k in range(per_user):
                slots = list(rng.choice(slot_pool)) if slot_pool else []
                reply = replies[(i + k) % m]
                out.append({"user": user, "reply": reply, "intent": intent, "slots": slots})
    rng.shuffle(out)
    return out


# ======================================================================
# ACK：纯招呼/催促 -> 确认
# ======================================================================
ACK_USERS = [
    "说句话", "出声", "听见没", "回话", "吭一声", "吱一声",
    "你倒是说话", "能听见吗", "说话", "应一声", "答一声", "你怎么不说话",
    "怎么不理我", "别装死", "活着吗", "还有气吗", "你哑了", "听见我说话没",
    "听得到吗", "收到没", "收到请回答", "回个话", "冒个泡", "你在干嘛",
    "干嘛呢", "发个声", "出个声", "吱个声", "吭个气",
    "说点啥", "讲两句", "来句话", "给个反应", "有点反应", "动一下",
    "吱一声啊", "说话啊", "你说话啊", "怎么没声了", "没声了", "掉线了",
    "卡了", "听得到", "听到没", "听得见吗", "能听到吗", "听见了吗",
    "听到我说话吗", "你听得到吗", "应我一声", "回我一句", "答我", "你回我",
    "回一下", "回应一下", "小铁说话", "你醒着吗", "睡着了", "你没睡吧",
    "你还活着", "你没死吧", "搭理我一下", "理我一下", "理理我", "别不理我",
    "别装没听见", "说话呀", "说话嘛", "说啊", "讲啊", "吭声",
    "吭个声", "你吱声", "吱声", "出气", "出个气", "冒个头",
    "露个面", "我问你话呢", "问你话", "问你呢", "问你个事", "问你一下",
    "喂说话", "在不在线", "在线吗", "你在线吗", "上线了没", "连上了吗",
    "能听到我说话不", "听得见我说话吗", "我说话你听得见吗", "你听见了没有", "听见没有", "听见没啊",
    "听到没有", "回句话", "回句话呗", "说句话呗", "说句话啊", "来句话啊",
    "你倒是吭声", "你倒是回话", "你倒是应一声", "你倒是理我", "怎么不说话啊", "怎么不出声",
    "怎么没动静", "没动静啊", "有动静吗", "人去哪了", "你在哪呢", "你在什么地方",
    "你在哪个位置", "你位置在哪", "你在哪儿", "你到哪了", "走没走", "动了没",
    "跟上了没", "跟上了吗", "你跟上没", "准备好了吗", "准备了吗", "好了没",
    "行不行啊", "能不能行", "你行吗", "你可以吗", "你没问题吧", "你还好吧",
    "你没事吧", "你还好吗", "你没事吧你", "说话给我听", "说给我听", "讲给我听",
    "念一句", "说一句", "来一句", "整一句", "蹦一句", "吐个字",
    "蹦个字", "张嘴", "开口", "开个口", "出个声啊", "发个音",
    "响一声", "吱一下", "吭一下", "应一下", "答一下", "回一下话",
    "喂说话啊", "喂你怎么不说话", "喂你人呢", "喂你干嘛呢", "队友说话", "队友回话",
    "队友听见没", "队友应一声", "你在不在听", "你在听吗", "你在听我说话吗", "你有在听吗",
    "你听着吗", "听着没", "听着呢吗", "你听我说", "听我说", "注意听",
    "你注意听", "专心听", "认真听", "听好", "喂注意", "喂注意听",
    "喂听着", "喂听好", "你吱一声行不行", "你吭一声行不行", "你回句话行不行", "能不能说句话",
    "能不能出声", "能不能回个话", "能不能应一声", "说句话行吗", "出个声行吗", "回个话行吗",
    "应一声行吗",
]

ACK_REPLIES = [
    "在呢，听着", "在，你说", "听见了", "收到", "嗯，我在", "在的", "听着呢",
    "说，我听着", "我在，讲", "在呢，慢慢说", "听到了", "我在这", "在，怎么了",
    "在的，你说吧", "我听着呢", "嗯？", "怎么了", "有事说事", "在，讲吧",
    "我在，你说", "听见了，说", "在呢在呢", "在，啥事", "听着，你讲",
    "在，别喊", "来了来了", "在，说重点", "嗯，讲", "我在这呢", "在，你说吧你",
    "在的，讲", "听见了，讲", "在呢，说", "在，有事？", "我在听", "说呗",
    "在，你讲", "嗯，听着", "在，说吧", "在呢，什么事", "我听着，你说",
    "在，说", "听到了，讲", "在的，你说", "在呢，讲吧", "我在，说吧",
    "在，怎么了你", "听见了，你说", "在呢，啥事", "在，你说吧", "嗯，说吧",
    "我在呢，讲", "在的，什么事", "在，你说话", "听着呢，说", "在呢，听着呢",
    "在，讲吧你", "我在，讲", "在呢，你说吧你", "听到了，说吧",
]


def gen_ack(rng, n, per_user=3):
    """每个 ACK 说法配 per_user 条不同回复。

    原来是「一个 user 一条回复」，193 个说法各只出现 1 次 —— v9 实测
    `能听见吗` 全语料只有 1 条 ACK，被数百条 CHAT 招呼压过，判成 CHAT。
    20M 模型学的是频次，单条样本等于没训。
    """
    out = []
    users = list(dict.fromkeys(ACK_USERS))
    rng.shuffle(users)
    replies = list(dict.fromkeys(ACK_REPLIES))
    for u in users:
        if len(out) >= n:
            break
        picked = rng.sample(replies, min(per_user, len(replies)))
        for r in picked:
            out.append({"user": u, "reply": r, "intent": "ACK", "slots": []})
            if len(out) >= n:
                break
    return out


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("写出 -> %s（%d 条）" % (path, len(rows)))


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="生成 G_state / G_tac_ack")
    ap.add_argument("--state-n", type=int, default=340, help="(a) 有前缀样本数")
    ap.add_argument("--plain-n", type=int, default=340, help="(b) 无前缀样本数（实际按 GROUPS 全量 x per_user 生成）")
    ap.add_argument("--ack-n", type=int, default=580, help="ACK 样本数（193 说法 x 3 回复）")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)

    a = gen_state_prefix(rng, args.state_n)
    b = gen_state_plain(rng, args.plain_n)
    state = a + b
    rng.shuffle(state)

    ack = gen_ack(rng, args.ack_n)

    write_jsonl(os.path.join(RAW, "G_state.jsonl"), state)
    write_jsonl(os.path.join(RAW, "G_tac_ack.jsonl"), ack)

    # ---- 自检 ----
    print()
    print("---- 自检 ----")
    errs = 0
    for r in a:
        hp = r["user"].split("]")[0][1:].split()
        want = set(hp)
        if set(r["slots"]) != want:
            print("  ! 槽位未复述:", r["user"], r["slots"])
            errs += 1
    print("(a) 有前缀 %d 条，槽位复述错误 %d" % (len(a), errs))

    leak = 0
    for r in b:
        if any(s.startswith("血") or s.startswith("弹") for s in r["slots"]):
            print("  ! 无前缀却带血/弹槽位:", r["user"], r["slots"])
            leak += 1
        if r["intent"] == "REPORT_STATUS":
            print("  ! 无前缀却报状态:", r["user"])
            leak += 1
    print("(b) 无前缀 %d 条，血/弹泄漏 %d（必须 0）" % (len(b), leak))

    print("ACK %d 条，唯一 user %d，唯一 reply %d"
          % (len(ack), len(set(r["user"] for r in ack)), len(set(r["reply"] for r in ack))))

    FILLER = ["我跟你讲", "你看着办", "你说呢", "不着急", "你放心", "别急",
              "其实", "反正", "说真的", "话说", "讲道理", "那个", "诶"]
    fill = 0
    for r in state + ack:
        for w in FILLER:
            if r["reply"].startswith(w) or r["reply"].endswith(w):
                fill += 1
                break
    print("回复套壳 %d（必须 0）" % fill)

    return 0 if (errs == 0 and leak == 0 and fill == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
