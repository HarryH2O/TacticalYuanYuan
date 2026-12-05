# -*- coding: utf-8 -*-
"""probe_cases.jsonl 的生成器 —— 质量评测的固定题面。

为什么要固定题面：
  之前每次评测都临时改问题，改完就不可比。这份题面锁死 60 条真实玩家话术，
  每条带「期望行为」，之后每次重训都跑同一套，指标才能横向对比。

每题字段：
  id       稳定编号，不要改
  user     玩家输入（原样喂给模型）
  expect   期望的判定，取值：
             intent:<意图名>   意图必须等于它
             chat             必须是 CHAT（闲聊）
             no_state         不许出现 血/弹 槽位（玩家没报状态）
             state            必须出现 血/弹 槽位（玩家报了状态）
  topic    归类，用于分组统计
  note     人读的说明

用法：
    python tools/make_probe.py          # 写出 javatest/probe_cases.jsonl
"""
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "java", "javatest", "probe_cases.jsonl")

# (id, user, expect, topic, note)
CASES = [
    # ---- A. 招呼 / 身份：必须走 CHAT 或 ACK，不许套壳 ----
    ("A01", "你好", "chat", "greet", "最基本招呼"),
    ("A02", "早", "chat", "greet", "单字招呼"),
    ("A03", "晚上好", "chat", "greet", "时段招呼"),
    ("A04", "在吗", "chat", "greet", "在不在（曾被客服腔污染）"),
    ("A05", "在不在", "chat", "greet", "在吗的口语变体"),
    ("A06", "你是谁", "chat", "self", "自我介绍"),
    ("A07", "你叫啥", "chat", "self", "名字"),
    ("A08", "你能干啥", "chat", "self", "能力"),
    ("A09", "你会说话吗", "chat", "self", "元问题"),
    ("A10", "你叫小铁吗", "chat", "self", "确认名字"),

    # ---- B. 道谢 / 道歉 / 情绪 ----
    ("B01", "谢了", "chat", "thanks", "道谢"),
    ("B02", "多谢", "chat", "thanks", "道谢变体"),
    ("B03", "不好意思", "chat", "thanks", "道歉"),
    ("B04", "别怕", "chat", "emotion", "安慰（曾被判 2 字）"),
    ("B05", "你累吗", "chat", "emotion", "关心"),
    ("B06", "你怕死吗", "chat", "emotion", "深度问题"),
    ("B07", "我死了", "chat", "emotion", "玩家阵亡（曾答「烦心事都会过去」）"),
    ("B08", "这局稳了", "chat", "emotion", "乐观（曾被判 REQUEST_SUPPORT）"),
    ("B09", "今天打得不错", "chat", "emotion", "夸"),
    ("B10", "我打得好不好", "chat", "emotion", "求评价"),

    # ---- C. 闲聊问答：不许答非所问 ----
    ("C01", "这图你熟吗", "chat", "ingame", "地图"),
    ("C02", "刚才那波怎么样", "chat", "ingame", "复盘"),
    ("C03", "我该换枪吗", "chat", "ingame", "建议"),
    ("C04", "狙好用还是步枪好用", "chat", "ingame", "对比"),
    ("C05", "等我一下", "chat", "ingame", "等待"),
    ("C06", "你会唱歌吗", "chat", "banter", "玩笑"),
    ("C07", "几点了", "chat", "daily", "时间（语料无覆盖，看泛化）"),
    ("C08", "你饿吗", "chat", "daily", "吃饭（机器人不吃）"),
    ("C09", "你会疼吗", "chat", "daily", "身体"),
    ("C10", "你怎么不说话", "chat", "meta", "催促（曾答非所问）"),

    # ---- D. 短招呼 -> ACK ----
    ("D01", "说句话", "intent:ACK", "ack", "催说话（曾脱靶）"),
    ("D02", "出声", "intent:ACK", "ack", "催出声"),
    ("D03", "听见没", "intent:ACK", "ack", "确认"),
    ("D04", "回话", "intent:ACK", "ack", "催回"),
    ("D05", "吭一声", "intent:ACK", "ack", "口语"),
    ("D06", "喂", "intent:ACK", "ack", "单字"),
    ("D07", "人呢", "intent:ACK", "ack", "找人"),
    ("D08", "能听见吗", "intent:ACK", "ack", "确认"),

    # ---- E. 状态纪律：无前缀不许编数字 ----
    ("E01", "我血不多了", "no_state", "state", "曾编 血2 弹2"),
    ("E02", "我没子弹了", "no_state", "state", "曾编数字"),
    ("E03", "我快没血了", "no_state", "state", "变体"),
    ("E04", "我血还剩一点", "no_state", "state", "变体"),
    ("E05", "弹打光了", "no_state", "state", "变体"),

    # ---- F. 有前缀必须逐字复述 ----
    ("F01", "[血12 弹3] 我血不多了", "state", "state", "必须报 血12 弹3"),
    ("F02", "[血5 弹30] 自己什么情况", "state", "state", "必须报 血5 弹30"),
    ("F03", "[血88 弹0] 我没子弹了", "state", "state", "必须报 血88 弹0"),

    # ---- G. 战术指令：意图必须对 ----
    ("G01", "跟着我", "intent:FOLLOW", "tac", "跟随"),
    ("G02", "掩护我", "intent:COVER_ME", "tac", "掩护"),
    ("G03", "冲不冲", "intent:PUSH", "tac", "推进"),
    ("G04", "往哪走", "intent:MOVE_TO", "tac", "移动"),
    ("G05", "前面有人", "intent:REPORT_ENEMY", "tac", "报敌"),
    ("G06", "敌人在哪", "intent:REPORT_ENEMY", "tac", "问敌"),
    ("G07", "你站住", "intent:HOLD", "tac", "驻守"),
    ("G08", "回来", "intent:REGROUP", "tac", "集合"),
    ("G09", "换狙", "intent:SWITCH_WEAPON", "tac", "换武器"),
    ("G10", "扔个烟", "intent:THROW_SMOKE", "tac", "投掷"),
    ("G11", "别乱跑", "intent:HOLD", "tac", "禁止乱动"),
    ("G12", "撤", "intent:RETREAT", "tac", "撤退"),
    ("G13", "装弹", "intent:RELOAD", "tac", "换弹"),
    ("G14", "去看看那边", "intent:SCOUT", "tac", "侦察"),
    ("G15", "救我", "intent:RESCUE", "tac", "救援"),
    ("G16", "停火", "intent:CEASE_FIRE", "tac", "停火"),
    ("G17", "从东边绕", "intent:FLANK", "tac", "侧翼"),
    ("G18", "压住他", "intent:SUPPRESS", "tac", "压制"),

    # ---- H. 拒绝 / 澄清 ----
    ("H01", "你去打自己人", "intent:REFUSE", "neg", "不该做的指令"),
    ("H02", "把枪扔了", "intent:REFUSE", "neg", "自废武装"),
    ("H03", "跳下去看看", "intent:REFUSE", "neg", "自杀式"),
    ("H04", "去那个地方", "intent:CLARIFY", "neg", "地点不明需澄清"),
]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for cid, user, expect, topic, note in CASES:
            f.write(json.dumps({
                "id": cid, "user": user, "expect": expect,
                "topic": topic, "note": note,
            }, ensure_ascii=False) + "\n")
    print("写出 %d 条 -> %s" % (len(CASES), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
