# 战术对话语料规范 v3（多轮 + 增广）

> v2 的问题（2026-11-28 评测定位）：留出集真实正确率仅 68.1%。
> 根因不是过拟合，是**低频意图样本不足** + **说法泛化不足** + **标签歧义**。
> v3 只解决这三件事，并新增**多轮会话**能力。

## 一、v3 相对 v2 的改动

| 项 | v2 | v3 |
|---|---|---|
| 单轮样本 | 5331 | ~9000（定向增广） |
| 多轮样本 | 0 | ~1200 条，4–12 轮 |
| CEASE_FIRE | 53 | ≥250 |
| PUSH / REGROUP / FLANK / SWITCH_WEAPON | 74–99 | ≥250 各 |
| REPORT_ENEMY 纯询问 | 混在 516 里 | 单列 ≥200（"几个人""哪边有人"） |
| REFUSE 语义 | 混入"不知道/数不清" | 只保留**拒绝执行命令** |
| 标签歧义 | `墙后待着别动`→HOLD | 明确：地点+待着 = HOLD；停手 = CEASE_FIRE |

## 二、多轮会话格式（新增）

`turns` 不再固定 2 轮，改为 4–12 轮交替：

```json
{"id": "SEED-MULTI-000001", "turns": [
  {"role": "user", "text": "去高台架一下"},
  {"role": "assistant", "text": "我上去<sep><cmd>MOVE_TO 地点高台<eos>"},
  {"role": "user", "text": "[血22 弹3] 掩护我"},
  {"role": "assistant", "text": "我顶着<sep><cmd>COVER_ME 目标我<eos>"},
  ...
]}
```

**关键约束（与 `MiniYuanYuan/tools/data.py:encode_row` 第 88–111 行一致）**

`encode_row` 的实际行为：`<bos>` + 每个 segment 前加角色标记 + segment 文本 + `<sep>`，**整条样本末尾才加一个 `<eos>`**。

所以多轮样本里：

- **中间** assistant 轮 = `回复<sep><cmd>INTENT 槽位` —— **不带 `<eos>`**，由 encode_row 补 `<sep>`。
- **最后** assistant 轮 = `回复<sep><cmd>INTENT 槽位` —— 同样不带 `<eos>`，encode_row 补 `<sep>` 后再补 `<eos>`。
- 也就是说：**语料里所有 assistant 轮的尾部 `<eos>` 都要剥掉**（`tools/prep_train.py` 目前只剥 `turns[1]`，v3 必须改成剥所有 assistant 轮）。

线上推理拼接格式（与训练完全一致）：

```
<bos><user>第1句<sep><assistant>第1答<sep><user>第2句<sep><assistant>第2答<sep>...<user>当前句<sep><assistant>
```

历史 assistant 轮只保留 `<sep>` 收口，当前轮由模型自己吐 `<sep><eos>`。

## 三、上下文长度预算

| 项 | 值 |
|---|---|
| `max_position_embeddings` | 1088 |
| 单轮平均 token | 29.5 |
| 10 轮对话 token | ~300 |
| 可容纳轮数 | 最多约 30 轮（受 1088 限制） |

**要求：至少支持 1k 上下文**（一次会话内 10 轮对话）。
10 轮 ≈ 300 token，远低于 1088，余量充足。
多轮样本长度分布必须覆盖到 **800–1050 token**，确保模型在长上下文下不退化。

## 四、意图与槽位（沿用 v2，封闭集合）

24 个意图：
```
MOVE_TO FOLLOW HOLD REGROUP RETREAT PUSH COVER_ME SUPPRESS FLANK
CEASE_FIRE RELOAD SWITCH_WEAPON THROW_SMOKE THROW_FLASH THROW_FRAG
SCOUT RESCUE REPORT_ENEMY REPORT_STATUS REQUEST_SUPPORT ACK REFUSE
CLARIFY CHAT
```

槽位类别：
- `地点` ∈ {高台,低地,楼梯,门口,房顶,洞口,隧道,桥,路口,广场,箱子,墙后,拐角,通道,开阔地,出生点,撤离点,补给点}
- `方位` ∈ {东,南,西,北,东北,东南,西北,西南,前,后,左,右}
- `数量` ∈ {一,两,三,多}
- `距离` ∈ {近,中,远}
- `目标` ∈ {我,队友,全体}
- `武器` ∈ {步枪,狙,冲锋,手枪}
- CLARIFY 追问对象 ∈ {地点,目标,方位,指令}

## 五、语义边界（消歧，v3 重点）

### 5.1 REFUSE vs CEASE_FIRE
- **REFUSE** = 拒绝执行**不合规/危险/自相矛盾**的命令。
  例：`去送死吧`、`打自己人`、`把枪扔了`、`跳下去`。
  回复是"不干"：`不去` / `这个不行` / `打自己人不干`。
- **CEASE_FIRE** = 服从**停止射击**的命令。
  例：`停火`、`别开枪了`、`停手`、`枪放下`。
  回复是"停了"：`收枪` / `不打了` / `停火`。
- **禁止**：REFUSE 里出现"不知道/数不清/没数过"这类**信息不足**的回复 —— 那属于 REPORT_ENEMY 的职责。

### 5.2 REPORT_ENEMY 的纯询问
- 玩家问情报 → REPORT_ENEMY。哪怕只是"几个人""哪边有人""多不多"。
- 回复要给方位/数量/距离槽位，例：`东北角两个，挺远<sep><cmd>REPORT_ENEMY 方位东北 数量两 距离远<eos>`
- **禁止**把这类问题答成 REFUSE 或 CHAT。

### 5.3 HOLD vs MOVE_TO
- 出现"待着/别动/守着/原地/蹲这" → **HOLD**（哪怕带地点）。
  例：`墙后待着别动` → `HOLD 地点墙后`
- 出现"去/上/到/过去" → **MOVE_TO**。
  例：`去墙后` → `MOVE_TO 地点墙后`

### 5.4 SWITCH_WEAPON 说法泛化
每种武器至少覆盖这些句式：
`换个X` `切个X` `换成X` `切成X` `切到X` `拿X来` `给我X` `用X` `上X` `换X用` `X拿出来` `切X`

## 六、口语风格（沿用 v2 红线）

- **零脏话**。
- **零现实军语**：不说"火力压制""侧翼包抄""战术迂回""交叉火力"。
  改说"压住他""从侧面上""绕过去"。
- **零 ABCD 点**：用地标，不用"点A"。
- 玩家说话短、省略主语、带语气词（啊/呗/呢/呀/啦/嘛）。
- 状态前缀 `[血N 弹M]` 占 ~30%，N∈0–99，M∈0–30。
