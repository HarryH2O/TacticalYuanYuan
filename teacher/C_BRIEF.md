# C 组 · 情报与状态（约 900 条）

先读 `teacher/SPEC.md`。本文件只讲 C 组配比。

## 意图配比

| intent            | 目标条数 | 说明                           |
|-------------------|------|------------------------------|
| `REPORT_ENEMY`    | 380  | 报敌人。槽位固定三个：`方位X` `数量X` `距离X` |
| `REPORT_STATUS`   | 200  | 报自己血/弹。槽位 `血N` `弹N`          |
| `REQUEST_SUPPORT` | 160  | 求支援。槽位 `地点X` 或 `方位X`         |
| `REFUSE`          | 100  | 全局人数不知道 / 要精确坐标              |
| `CLARIFY`         | 60   | 地点不认识                        |

## C 组重点：这是 Bot 主动汇报，不是玩家下令

REPORT_ENEMY 的 user 侧是玩家**问**，reply 侧是 Bot **答**。

好的：

```json
{"user": "楼梯有人吗", "reply": "两个，东边，近", "intent": "REPORT_ENEMY", "slots": ["方位东","数量两","距离近"]}
{"user": "高台什么情况", "reply": "一个，北边，远", "intent": "REPORT_ENEMY", "slots": ["方位北","数量一","距离远"]}
{"user": "门口有动静没", "reply": "没看见人", "intent": "REFUSE", "slots": []}
```

reply 必须同时体现数量/方位/距离中的至少两个，且与槽位**一致**。

## 数值约束

`血N`：N 取 0–99（**绝不写 100**）。`弹N`：0–30。
REPORT_STATUS 的 reply 与槽位必须一致，例如 reply `血22，弹5` 配 `["血22","弹5"]`。

## 负样本

- 问全局剩余人数（`对面还剩几个`）→ `REFUSE`，reply `全局我不清楚` `我不知道`
- 要精确坐标（`他坐标多少`）→ `REFUSE`，reply `报不了` `我只能说方位`
- 地点不认识（`E点有人吗`）→ `CLARIFY` + `["地点"]`

## 输出

`corpus/raw/C_part01.jsonl` 到 `corpus/raw/C_part09.jsonl`，每份 100 行。

写完跑 `python tools/assemble_corpus.py --batch` 和 `python tools/audit_corpus.py -v corpus/seed/C_intel.jsonl`。
去重后独立句式占比要 > 92%。
