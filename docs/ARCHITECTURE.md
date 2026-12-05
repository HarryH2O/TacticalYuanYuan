# 战术沅沅 TacticalYuanYuan · 架构与原理

> 本文解释「战术沅沅」（TacticalYuanYuan）是怎么从 MiniYuanYuan 变成现在这个能跑在 JVM 里的 28MB 模型的。
> 意图与槽位的**权威列表**在 [`INTENTS.md`](INTENTS.md)；历史决策与踩坑在 [`../INDEX.md`](../INDEX.md)。

---

## 一、基座：MiniYuanYuan 与我们对它做的变更

### 1.1 基座是什么

[MiniYuanYuan](https://github.com/deng-cn/MiniYuanYuan) 是一个中文微型语言模型，
选它是因为**它在极小参数量下把中文能力做到了很高的水平**：19.7M 参数就能支撑
可用的中文理解与生成。换成同规模的多语言或英文基座，中文这一块会明显掉档 ——
而目标玩家全程用中文口语下指令，没有第二个选择。
我们用的是 `weights/m12l_d384_ep2_fp16.pt`：

| 字段 | 值 |
| --- | --- |
| `arch_type` | `std_gqa_bicross_gate` |
| `hidden_size` | 384 |
| `num_hidden_layers` | 12 |
| `num_attention_heads` | 12 |
| `num_key_value_heads` | 2 |
| `head_dim` | 32 |
| `intermediate_size` | 1152 |
| `ffn_share_group` | 2（每 2 层共享一组 BiCrossGateFFN，共 6 组） |
| `vocab_size` | 8302 |
| `max_position_embeddings` | 1088 |
| `rope_theta` | 1000000.0 |
| `rms_norm_eps` | 1e-6 |
| `tie_word_embeddings` | `true` |
| `eos_token_id` | 3 |
| **参数量** | **19,713,408** |

### 1.2 我们改了它什么

**架构一行没改。** 所有变更都在「训练目标」和「推理实现」两层：

| 层 | 变更 | 为什么 |
| --- | --- | --- |
| 训练目标 | 从「续写中文」改成「**回复 + 结构化指令**」联合生成 | 光会说话没用，语言必须能驱动行为 |
| 词表 | **未改**（沿用 `vocab_v2.json`，8302） | 改词表要重训 embedding，20M 模型经不起折腾 |
| 架构 | **未改** | 改架构 = 丢掉预训练权重，等于从零训练 |
| 推理 | PyTorch → **纯 Java 手写前向** + int8 量化 | 运行时进不了 JVM 的 300MB 预算 |

> **这就是「硬分支」的含义**：不是 fork 改架构，而是拿同一套权重和配置，
> 换一个训练目标、换一套推理实现，产出独立的权重文件与代码库。

**版本代号 dev16**：本项目内部按 SFT 轮次编号，`dev16` 对应 `runs/sft_v16/` 与
`out/sft_v16_int8.tcbw`（第 16 轮微调，val_loss 0.2003，零重叠留出集 37/48 = 77.1%）。
历史上 v1–v15 都是中间态；v16 相对 v15 的主线不是调参，而是**补说法形状** ——
v17 留出集（48 条 / 24 意图，与训练语料 user 文本交集 0）上的真实泛化是 37/48 = 77.1%，
错例集中在 `CLARIFY` 裸词、`PUSH`/`RETREAT`/`FLANK` 的方位槽、「守着/蹲着 + 地标」的
`MOVE_TO`/`HOLD` 边界 —— 都是覆盖缺口，不是推理内核问题。
代号只用于内部追溯，对外统一叫「战术沅沅」（TacticalYuanYuan）。

**权重挑 epoch 的口径**：`best.pt`（按 val_loss）在本任务上不可用 —— val 只有 34 窗，
且与意图正确率不相关。因此改为
`tools/carve_dev.py` 从训练语料里按意图分层切出 276 条真正未见的 dev 集，
用 dev 挑 epoch，**留出集只做最终报告、不参与选型**。

### 1.3 训练格式

每条样本训练成一条序列：

```
<bos><user>去高台架一下<sep><assistant>我上去<sep><cmd>MOVE_TO 地点高台<eos>
```

三个要点：

1. **`<sep>` 是段分隔符，不是句号。** `data.py` 会在 assistant 段末尾补一个，
   所以模型天然会输出「意图`<sep>`」。
2. **`<cmd>` 不在词表里**，被拆成 `<` `c` `m` `d` `>` 五个字符 token。
   这带来一个著名坑（见 4.3）。
3. **`<eos>` 在 `<cmd>` 段之后**，不是回复之后。遇到 `<sep>` 不能停，
   否则 `<cmd>` 段永远生成不出来。

### 1.4 SFT 超参（sft_v16，当前线上版本）

```json
{"init_weights": "MiniYuanYuan/weights/m12l_d384_ep2_fp16.pt",
 "data": "dataset/tactical_v17", "batch": 8, "grad_accum": 2, "max_len": 512,
 "lr": 0.0002, "min_lr_ratio": 0.05, "warmup": 150, "weight_decay": 0.1,
 "grad_clip": 1.0, "epochs": 10, "dtype": "bf16", "device": "cuda", "gpu_index": 1,
 "seed": 1337}
```

- **热启动**：`init_weights` 指向基座 fp16 权重，不是随机初始化。
- **10 epoch / 1140 步 / 8.0 分钟**（RX 7700 XT，19500 tok/s，峰值显存 3310 MB）。
- **val_loss 0.2003（best）**，末段 train loss 降到 0.013；线上挑的是 epoch8（dev 集最优）。
- 学习率峰值 2e-4，cosine 衰减到 1e-5。

---

## 二、语料：怎么造出来的

### 2.1 规模与配比

`corpus/merged/tactical_v17.jsonl`：**21662 条 / 28452 轮**，战术 68.3% / 闲聊 26.8% / 回放 4.9%。

意图分布（按轮）：

| 意图 | 轮数 | 意图 | 轮数 |
| --- | --- | --- | --- |
| CHAT | 9675 | HOLD | 723 |
| REPORT_ENEMY | 2022 | THROW_SMOKE | 628 |
| REPORT_STATUS | 1425 | FLANK | 622 |
| ACK | 1255 | THROW_FRAG | 615 |
| RETREAT | 1149 | RESCUE | 583 |
| REGROUP | 1071 | REFUSE | 581 |
| MOVE_TO | 1022 | THROW_FLASH | 572 |
| SUPPRESS | 958 | RELOAD | 555 |
| SWITCH_WEAPON | 801 | REQUEST_SUPPORT | 502 |
| COVER_ME | 758 | PUSH | 481 |
| CLARIFY | 754 | SCOUT | 400 |
| CEASE_FIRE | 735 | FOLLOW | 344 |

> v16 相对 v15 的增量全部来自 `tools/gen_dev16.py`（6 个补丁节）：补的是**说法形状**
> 而非条数 —— 指代式 MOVE_TO（`上那个高台`）、后缀式投掷（`扔个烟在门口`）、
> 只给指示词的 CLARIFY（`往那边去一下`）、口语「那个角」、以及 4 条稀疏意图的兄弟说法。

### 2.2 生成流水线

```
规范 → 校验器 → 教师模型批量生成 → 审计多样性 → 组装 → 打包
```

| 步骤 | 工具 | 做什么 |
| --- | --- | --- |
| 规范 | `teacher/SPEC.md` | 只写 5 个键（user/reply/intent/slots），禁写 `<sep>`/`<cmd>` |
| 生成 | `tools/gen_*.py` | 教师模型批量产出原始 JSONL |
| 审计 | `tools/audit_corpus.py` | 意图是否在 24 个内、槽位是否来自封闭表、有无重复 |
| 冲突 | `tools/check_label_conflict.py` / `resolve_conflicts.py` | 同一句话不能有两个标签 |
| 组装 | `tools/mix_corpus.py` | 三池混合（战术/闲聊/回放），补丁全量保留 |
| 打包 | `tools/prep_train.py` | 剥尾部 `<eos>`、打乱、round-trip 校验 |
| 切 dev | `tools/carve_dev.py` | 按意图分层切出 `eval/dev_v17_clean.jsonl`，剩下的是训练集 |
| 核验 | `tools/check_splits.py` | train/dev/留出集三方零重叠，泄漏即失败 |
| 转 bin | `MiniYuanYuan/tools/data.py` | 转成 `dataset/tactical_v17/*.bin`（仓库不收录，可重建） |

重建训练数据（`dataset/` 不在仓库里，由语料一条命令重建）：

```bash
python tools/prep_train.py --src corpus/merged/tactical_v17.jsonl \
       --out corpus/merged/tactical_v17_prepped.jsonl
python tools/carve_dev.py --per-intent 12 \
       --src corpus/merged/tactical_v17_prepped.jsonl \
       --dev-out eval/dev_v17_clean.jsonl \
       --train-out corpus/merged/tactical_v17_train.jsonl \
       --holdout eval/holdout_v17.jsonl eval/holdout_v3_clean.jsonl
python MiniYuanYuan/tools/data.py --src corpus/merged/tactical_v17_train.jsonl \
       --out dataset/tactical_v17 --max-len 512
python tools/check_splits.py          # 必须打印「结论：干净」
```

两条 jsonl 中间产物（`*_prepped.jsonl`、`*_train.jsonl`）同样可重建，仓库只保留
`tactical_v17.jsonl` 作为唯一事实来源。

### 2.3 为什么要「回放集」

`corpus/seed/R_replay.jsonl` 是从基座自身语料抽的 5.2%，作用是**防遗忘** ——
只训战术语料会让模型忘掉中文本身，回放集把它按住。

### 2.4 语料的两个真实缺陷

诚实记录，因为它们直接决定了现在的短板：

1. **槽位大量无依据**：`REQUEST_SUPPORT` 259/273 条、`MOVE_TO` 388/717 条
   的 `地点`/`方位`槽位在 `user` 文本里找不到对应词。20M 模型学不出
   「这句话里到底有没有地标」，于是推理侧加了 `BotSlotGuard` 直接丢弃（见 3.4）。
2. **指代式说法标注混乱**：含「上 + 高台/房顶/爬」的样本里
   REFUSE 16 / HOLD 17 / REPORT_ENEMY 17 / PUSH 14 / REGROUP 6 / CHAT 5 /
   RETREAT 4 / FLANK 3 / **MOVE_TO 仅 2**。`爬上去` → `上不去<sep><cmd>REFUSE`、
   `你上高台单干` → `上不去` 都在教「上高台 = 上不去」。
   这是 `MOVE_TO` 长期 0/4 的直接原因，**需要先定标注口径**。

---

## 三、推理：为什么手写 Java

### 3.1 三条路都不通

| 方案 | 运行时开销 | 结论 |
| --- | --- | --- |
| PyTorch JNI | 200 MB+ | 超预算 |
| ONNX Runtime | 100 MB+ | 超预算 |
| 纯 Java 手写 | 0（只有权重 + 激活） | **选它** |

手写后：**权重 28 MB + 激活几十 MB，`-Xmx96m` 就能跑**，实测 RSS 143 MB。

### 3.2 int8 逐行对称量化

`tools/export_weights.py` 的规则：

- 只量化 **2 维**张量；
- **排除** `embed_tokens` / `lm_head` / `norm`；
- `lm_head` 与 `embed_tokens` 是 tied 的（`torch.equal` 实测 True），
  以 `alias_of` 方式**只存一份 fp32**；
- 每行独立求 scale（逐行对称），不是全张量一个 scale。

实测：int8 与 fp32 贪心解码 **22/24 逐位一致**（13 token logits 探针上 13/13 argmax 相同），
int8 质量不比 fp32 差、速度快约 2 倍。两处解码分歧：一处只是措辞分叉（意图槽位不变），
一处落在 fp32 本身已经退化的重复槽位上（两边都不可用，`TcbCommandMask` 会截断）。
逐条比对见 `INDEX.md` 3.3。

### 3.3 手写前向的数值对齐

`SelfTest` 用 `bench/dump_ref_logits.py` 导出的 numpy 参考 logits 做逐 token 比对：

```
worst max|Δ| = 0.00002 (step 9), worst rel = 0.0064
top1 不一致 0 / 13
结论: PASS
```

**坑**：参考 logits 必须与权重同源。换权重后不重导，会得到假 FAIL
（`out/ref_logits.bin` 必须用**同一份权重**重新导出，否则 SelfTest 必然全错 —— 换权重后第一件事就是 `bench/dump_ref_logits.py`）。

### 3.4 约束解码：TcbCommandMask

`<cmd>` 之后是**封闭语法**：24 个意图名 + 六类槽位 + 血/弹数值。
让模型自由生成这一段，实测会：

- 把 `<sep>` 漏进槽位值（`slots=['目标队友<sep>']`）；
- 把意图名切坏（`SUPPRESS` → `SUPPON`）；
- 编出词表外的槽位。

`TcbCommandMask` 用**字符级前缀 Trie** 在每一步把不合法 token 的 logit 置 `-inf`：

```
REPLY ──<sep>──▶ CMD_TAG ──<cmd>──▶ INTENT ──<space>──▶ SLOT
                                          │                │
                                          └─<sep>/<eos>─────┴──▶ END
```

**为什么必须字符级**：分词实测 `SUPPRESS` → `S U P P R E S S` 逐字符展开，
`数量` 是整词但 `数量两` 是 `数量` + `两`。按词做约束做不到。

**性能要点**：每个 Trie 节点**预计算**「从本节点能走通的 token id」。
不预计算的话每步要遍历 8302 个词表去试路径，单 token 几十微秒，
20 token 的命令段直接多出 1ms+，把毫秒预算吃光。

### 3.5 槽位守卫：BotSlotGuard

对 `地点`/`方位`/`目标`/`武器` 四类槽位，检查其值是否**在玩家原话里有依据**
（子串匹配）。没依据就丢弃。

为什么只对槽位这么严、对意图标签反而宽松：**两者的错误代价不对称**。
错一个意图标签，玩家基本看不出来（回一句「压上」而没真压，体感上就是 Bot 没听清）；
但编一个不存在的地标，Bot 会朝一个假坐标跑过去，玩家立刻发现「它根本不知道高台在哪」。
所以这一层守的是**可验证性**，不是准确率。

### 3.6 KV 前缀复用

多轮对话里本轮提示 = 上轮提示 + 上轮回复 + 新一句，前缀完全重合。

`BotChatEngine` 用 `commonPrefix(cachedPrefix, prefix)` 求最长公共前缀传给
`TcbSampler.generate(..., reuse, ...)`：

| 项 | 值 |
| --- | --- |
| 10 轮会话前向 token | 1784 → 496（省 **72.2%**） |
| 另一组实测 | 1596 → 473（省 **70.4%**） |
| 一致性 | `KvReuseTest` 0/10 轮不一致，**逐 token 一致** |

**不记录「属于哪个 Bot」**：KV 内容与 token 序列一致就一定能复用，与是谁的会话无关。
所以 `clearSession` 也不需要额外失效逻辑 —— 历史一清空，前缀自然不同。

### 3.7 短语表：BotPhrasebook

3199 条「短句 → 确定答案」。命中即跳过前向，因为这类输入的答案本就唯一，
交给 20M 模型只会和同形状样本抢概率而稳定出错。

| 口径 | 覆盖率 |
| --- | --- |
| ProbeEval 68 题 | 63 题查表（92.6%）、5 题过模型 |
| v16 语料 28231 轮（全部轮次） | 10730 轮命中（38.0%） |
| v16 语料 21441 条（只看每段首句） | 10402 条命中（48.5%） |

两个口径差别很大：线上玩家开口的第一句最容易命中（48.5%），而长会话进行到
第三轮之后命中率降到 38.0%。对外引用覆盖率时必须说明用的是哪个口径。
复算用 `python tools/check_phrasebook_cov.py`。

**这是必须说清楚的事**：ProbeEval 的 100% 里 63/68 是表答的。
**看模型真实能力必须加 `--no-table`**，否则「表补得越多、分越高」会掩盖模型退化。

### 3.8 状态注入：BotStatusInjector

模型不知道 Bot 现在多少血。做法是把真实状态拼进提示（`[血37 弹12]`），
模型写出的数字再被**改回真值**。带 `asksAction` 互斥，避免「掩护我」被吃成报状态。

---

## 四、踩过的坑（都是真事故）

### 4.1 保留 `<sep>` 不能提前停

训练格式是 `回复<sep><cmd>意图 槽位<sep><eos>`。若遇 `<sep>` 就停，
`<cmd>` 段永远生成不出来，意图识别直接失效。`stopAtSep` 必须为 `false`。

### 4.2 不要做 3-gram 去重屏蔽

`<cmd>` 不在词表里，被拆成 5 个字符 token。多轮历史里每轮都出现 `<cmd>`，
于是 (`<`, `c`, `m`) 三元组反复出现，3-gram 屏蔽会把 `m` 钉死在 `-inf`，
模型只能输出 `<md<`。

**实测症状**：多轮第 2 轮起全是 `救你一把<md<RESCUE`、`我压着<md<SUPPRESS`，
意图名还被切坏成 `SUPPON`。**去掉屏蔽后同一批提示全部恢复正常。**
`TcbSampler` 与 `serve/serve_openai.py` 两侧均已移除。

### 4.3 换个狙 → MOVE_TO 出生点

去掉 3-gram 屏蔽前，`换个狙` 被答成 `MOVE_TO 地点出生点`；去掉后稳定输出
`SWITCH_WEAPON [武器狙]`。同一个根因。

### 4.4 资源没拷 → 短语表静默变空

`build.sh` 里 `cp -r src/main/resources/. $CLS_AI/` 删掉的话，
`BotPhrasebook.getResourceAsStream` 拿 null，短语表退化成空表：
**编译能过、测试全绿，线上却少一层。**

### 4.5 参考 logits 不同源 → 假 FAIL

见 3.3。

---

## 五、性能账

单核口径：`-XX:ActiveProcessorCount=1 -Xmx96m -XX:+UseSerialGC`。

| 项 | 值 |
| --- | --- |
| 权重加载 | 129 ms |
| 纯模型延迟（15 样本） | **平均 41.1 ms** |
| 纯模型 P50 / P95 / 最差 | 41 / 56 / 56 ms |
| 全样本平均（36 样本，21 条走表） | 17.1 ms |
| 纯前向（SelfTest） | 1.684 ms/token |
| 20 token 回复预计 | 33.7 ms |
| 堆已用 / 已提交 / 上限 | 65 / 92 / 92 MB |
| 进程 RSS | **143 MB** |
| 走短语表 | 0 ms |

多轮各轮延迟（10 轮会话，1k 上下文）：
`555 / 70 / 0 / 143 / 53 / 56 / 62 / 0 / 165 / 0 ms`。

**注意**：PyTorch 侧的 `hwbench` 报 CPU 21.3 ms/token（另一次运行 51.8，机器负载
不同会有 2 倍波动）—— 那是带框架开销的数字，和 Java 内核的 1.684 ms/token 不可
直接比，只用于设备间横向对比。

---

## 六、没做的事，以及为什么

| 项 | 状态 | 原因 |
| --- | --- | --- |
| 推理侧 GPU（DirectML/D3D12） | **不做** | 单核纯模型 41 ms 已满足毫秒级；引 GPU 运行时数百 MB，与 300MB 冲突 |
| g32 分组量化 | 暂不做 | 有望把 22/24 提到 24/24，但要改 4 处代码，收益不明显 |
| 改词表 | 不做 | 改词表要重训 embedding，20M 模型经不起 |
| 宿主接线 | **未做** | 交付边界止于纯 Java API，接线由使用者自行完成 |
