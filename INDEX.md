# 战术沅沅 TacticalYuanYuan · 总索引

本目录下所有产物的入口文档。**注意：本库与宿主程序完全解耦**，
只提供纯 Java API，事件注册 / 聊天钩子 / 配置项一律未接线（由使用者自行完成）。

> 本文是**总索引与决策记录**，偏「为什么这么做」和「踩过哪些坑」。
> 第一次来请按下表顺序读。

| 想了解                         | 看这里                                                 |
|-----------------------------|-----------------------------------------------------|
| 这是什么、为什么这么选、怎么跑起来、怎么接进宿主    | **[`README.md`](README.md)** ← 新手入口                 |
| 基座改了什么、为什么手写 Java、量化与约束解码原理 | **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**  |
| 24 个意图和槽位封闭表（写语料/接线必读）      | **[`docs/INTENTS.md`](docs/INTENTS.md)**            |
| 评测数字与 8 张统计图                | **[`out/report/REPORT.md`](out/report/REPORT.md)**  |
| 怎么传到 GitHub、上传前怎么自查         | **[`UPLOAD.md`](UPLOAD.md)**                        |
| 许可、基座署名、我改了基座什么             | **[`NOTICE.md`](NOTICE.md)** / [`LICENSE`](LICENSE) |
| 全部历史决策与踩坑                   | 本文件                                                 |

---

## 一、最终结论（先看这个）

| 项目   | 结果                                                                                        |
|------|-------------------------------------------------------------------------------------------|
| 模型   | MiniYuanYuan `m12l_d384`，**19,713,408 参数**                                                |
| 训练方式 | 预训练权重 `--init-weights` 冷启动 SFT（非从零训练、非大模型量化）                                              |
| 权重文件 | **`out/sft_v16_int8.tcbw`**（29,448,313 B ≈ 28 MB；加载后常驻堆 40 MB）← 当前线上权重                    |
| 训练语料 | `corpus/merged/tactical_v17.jsonl`（**21662 条 / 28452 轮**，战术 68.3% / 闲聊 26.8% / 回放 4.9%）   |
| 单核延迟 | **纯模型 41.1 ms / P95 56 ms / 最差 56 ms**（走模型 15 样本）；命中短语表 0 ms。全样本平均 17.1 ms（36 样本中 21 条走表） |
| 内存占用 | **堆已用 65 MB / 进程 RSS 143 MB**（远低于 300 MB 上限）                                              |
| 意图准确 | **29/29 = 100%**（全路径）｜**29/29 = 100%**（`--no-table`，纯模型）｜零重叠留出集 **37/48 = 77.1%**         |
| 闲聊落点 | **31/31 = 100%**（全路径）｜**29/31 = 93.5%**（`--no-table`）                                     |
| 状态纪律 | 不编造 5/5、复述真值 3/3（两条路径均 100%）                                                              |
| 上下文  | 10 轮会话，`max_position_embeddings` 1088                                                     |

> **关键区别（读数字前必须知道）**：ProbeEval 的 100% 里有 **63/68 题是短语表答的**，
> 只有 5 题真正过模型。短语表是「确定性短句层」，覆盖率约四成（v16 语料 28231 轮中命中
> 10730 轮 = 38.0%；只看每段会话首句是 21441 条中命中 10402 条 = 48.5%，命中处意图与标注
> 100% 一致）；剩下六成仍靠模型。
> **看模型真实能力必须加 `--no-table`**，否则「表补得越多、分越高」会掩盖模型退化。

> **v16 相对 v7 的核心改动**：①语料从 7540 条扩到 21441 条；②新增 `BotPhrasebook`
> 短语表短路层（3199 条）；③新增 `BotSlotGuard` 槽位守卫，杜绝模型编造地点/方位驱动
> Bot 走错路；④`BotStatusInjector` 状态接管加 `asksAction` 互斥，避免「掩护我」被吃成报状态。

---

## 二、目录导航

### 2.1 Java 推理内核 —— `java/src/main/java/com/Harry_H2O/tacticalyuanyuan/llm/`

> **布局**：`llm/`（推理内核）、`core/chat/`（对话层：意图、指令、槽位守卫）、
> `core/bridge/`（宿主适配接口 `WorldView` / `BehaviorSink` / `LandmarkResolver`）
> 全部在 `java/src/main/java/` 下，**零外部依赖**，`bash java/build.sh` 一次编完。

纯 Java 手写前向，**不依赖 PyTorch / ONNX Runtime**（运行时本身就要 200MB+，且带不进 JVM）。

| 文件                                                       | 职责                                                                   |
|----------------------------------------------------------|----------------------------------------------------------------------|
| `TcbWeights.java`                                        | `.tcbw` 格式读取（magic `TCBW` + JSON header + 顺序张量）                      |
| `TcbTokenizer.java`                                      | 分词器；**空格 → `<space>`、换行 → `<newline>`**，特殊 token 最长匹配                |
| `ModelConfig.java`                                       | 结构超参（d=384 / L=12 / nh=12 / nkv=2 / hd=32 / inter=1152 / vocab=8302） |
| `Linear.java`                                            | int8 逐输出通道对称量化线性层（fp32 激活 × int8 权重）                                 |
| `Kernels.java` / `KernelsVec.java`                       | 矩阵向量乘；后者用 `jdk.incubator.vector` 做 SIMD 加速                           |
| `TinyLm.java`                                            | 前向主循环、KV cache、RoPE、GQA、`rewind(n)` / `position()`                   |
| `TcbSampler.java`                                        | 贪心 / top-k 采样，支持 **KV 前缀复用**（`reuse` 参数）                             |
| `TcbCommandParser.java`                                  | 解析 `回复<sep><cmd>意图 槽位`，含意图/槽位合法性校验                                   |
| `SelfTest.java` / `KernelBench.java` / `DebugProbe.java` | 自检与基准工具                                                              |

### 2.2 对话与行为层 —— `java/src/main/java/com/Harry_H2O/tacticalyuanyuan/core/chat/`

| 文件                                           | 职责                                         |
|----------------------------------------------|--------------------------------------------|
| `BotChatEngine.java`                         | 异步推理引擎：单 worker 线程 + 会话表 + KV 前缀复用 + 短语表短路 |
| `ChatSession.java`                           | 10 轮会话历史，拼 `<bos><user>…<sep><assistant>…` |
| `ChatTurnFilter.java`                        | 上下文过滤：强度/刷屏/无意义输入不入历史                      |
| `BotPhrasebook.java`                         | **确定性短句层**：3199 条 `短语→意图→回复`，命中即返回（0 ms）   |
| `BotSlotGuard.java`                          | **槽位守卫**：玩家原话里找不到依据的 `地点`/`方位` 等槽位一律丢弃     |
| `BotStatusInjector.java`                     | 状态前缀注入 / 数值改写 / 状态接管（含 `asksAction` 互斥）    |
| `BotOrder.java`                              | 一条带过期时间的持续战术指令（不可变）                        |
| `BotOrderBoard.java`                         | 每帧把指令重新钉进三层状态机                             |
| `BotOrderDriver.java`                        | 意图 → 具体行为的翻译                               |
| `LandmarkResolver.java`                      | 地标名 → 世界坐标的接口（**由接线方实现**）                  |
| `BotChatContext.java`                        | 状态前缀（`[血37 弹12]`）等上下文                      |
| `WeaponIds.java`                             | 武器名 ↔ ID 映射                                |
| `java/src/main/resources/tcb_phrasebook.txt` | 短语表数据（`短语<TAB>意图<TAB>回复1                   |回复2`，由 `tools/gen_phrasebook.py` 生成） |

### 2.3 训练与工具 —— 仓库根目录

| 路径                                               | 说明                                                                                                          |
|--------------------------------------------------|-------------------------------------------------------------------------------------------------------------|
| `README.md`                                      | **新手入口**：它是什么、为什么这么选、怎么跑、怎么接进宿主                                                                             |
| `docs/corpus_spec.md` / `docs/corpus_spec_v3.md` | 语料规范（单轮 / 多轮）                                                                                               |
| `docs/ARCHITECTURE.md`                           | **架构与原理**：基座变更、训练格式、量化、约束解码、KV 复用、踩坑                                                                        |
| `docs/INTENTS.md`                                | **24 意图 + 槽位封闭表**（权威参考），含行为翻译与加意图的改动清单                                                                      |
| `bench/hwbench.py`                               | 自动识别 CPU / 核显 / 独显，分别跑通并记 TPS（**只测 `torch.zeros` 不够**，必须真跑 matmul）；`--devices all\|cpu\|0,1`                |
| `bench/report.py`                                | **一键复现 8 张统计图 + `out/report/REPORT.md`**；`--reuse` 只重画                                                      |
| `bench/bundle_report.py`                         | 把 `REPORT.md` + 8 张 PNG 打成**单个自包含 HTML**（图片 base64 内嵌，双击即看、可直接外发）；不依赖 markdown/mistune，缺图渲染成红框占位            |
| `run_all.bat`                                    | **一键全流程**：找 Python/Java → 编译 → 硬件探测 → 评测出图 → 打包 HTML；`--reuse` / `--no-hwbench` / `--skip-build` / `--open` |
| `corpus/seed/*.jsonl`                            | 人工种子语料                                                                                                      |
| `corpus/merged/tactical_v17.jsonl`               | **当前训练语料 21662 条 / 28452 轮**（战术 68.3% / 闲聊 26.8% / 回放 4.9%）                                                 |
| `corpus/seed/E_chitchat.jsonl`                   | 闲聊语料（配对生成，正文 p50 11 字）                                                                                      |
| `corpus/seed/R_replay.jsonl`                     | 回放语料（来自基座自身语料，防遗忘）                                                                                          |
| `corpus/seed/D_social.jsonl`                     | 社交/拒绝/澄清语料（REFUSE 按语义分组配对）                                                                                  |
| `corpus/seed/T_probe_fill.jsonl`                 | 探针补样（**每条都必须带 `<cmd>`**，含 CHAT）                                                                             |
| `corpus/seed/T_colloquial.jsonl`                 | 口语补丁 63 条（`打他们`/`谁还有烟`/`跟我上` 等高频说法）                                                                         |
| `tools/gen_phrasebook.py`                        | 语料统计 → 短语表（2 字以上、意图纯度 100%、首轮 ≥3 次）                                                                         |
| `tools/check_phrasebook_cov.py`                  | 按 `BotPhrasebook` 的真实查找逻辑重算覆盖率（图 2 的固定数字来源）                                                                 |
| `tools/gen_colloquial.py`                        | 只补「首轮出现 <3 次」的口语说法                                                                                          |
| `tools/gen_d_corpus.py`                          | REFUSE 回复按关键词分组，杜绝跨语义串味                                                                                     |
| `tools/gen_probe_fill.py`                        | 探针补样；`load_pools` 只读最后一份 merged，避免跨版本污染                                                                     |
| `tools/chitchat_pairs.py`                        | 显式 (user, core) 配对源                                                                                         |
| `tools/gen_chitchat2.py`                         | 配对版闲聊生成器                                                                                                    |
| `tools/build_replay.py`                          | 从基座语料抽回放集                                                                                                   |
| `tools/mix_corpus.py`                            | 三池混合（T/C/R），`KEEP_ALL_FILES` 全量保留补丁                                                                         |
| `tools/prep_train.py`                            | 剥尾部 `<eos>`、打乱、round-trip 校验                                                                                |
| `tools/export_weights.py`                        | `.pt` → `.tcbw`，`--int8` 走逐行对称量化                                                                            |
| `eval/eval_intent_acc.py`                        | 带标准答案的意图/槽位正确率评测                                                                                            |
| `eval/holdout_v3_clean.jsonl`                    | 77 条留出集                                                                                                     |
| `runs/sft_v16/`                                  | **当前线上权重来源**（`chosen_ep8.pt` → `out/sft_v16_int8.tcbw`）                                                     |
| `docs/SFT_V7_REPORT.md`                          | v7 时期的完整工作记录（历史，结论已被 v16 取代）                                                                                |
| `serve/serve_openai.py`                          | OpenAI 兼容 HTTP API（见第四节）                                                                                    |
| `java/build.sh`                                  | **两段编译脚本**（主源码 → 测试），一键 `bash java/build.sh`                                                                |
| `java/javatest/`                                 | Java 侧测试：`ProbeEval` / `ChatBenchmark` / `KvReuseTest` / `SlotGuardEval` / `FilterTest`                     |
| `MiniYuanYuan/`                                  | 基座模型与训练框架（第三方，CC BY-NC 4.0，见 [`NOTICE.md`](NOTICE.md)）                                                      |
| `LICENSE` / `NOTICE.md`                          | 本项目许可（CC BY-NC-SA 4.0）与基座署名、修改声明                                                                            |

---

## 三、关键设计决策（以及为什么）

### 3.1 为什么是「预训练小模型 + SFT」而不是量化大模型

硬指标是 **单核毫秒级 + 300MB 内存**。任何 1B 级模型即使 4bit 量化也要 500MB+，
且单核解码每 token 数十毫秒起步，直接出局。而从零训练 20M 模型在 5000 条语料上必然欠拟合。
唯一兼顾质量与预算的路是：**拿开源微型模型的预训练权重做初始化，再 SFT**。

选 MiniYuanYuan 而不是别的 20M 权重，是因为它**在极小参数量下把中文能力做到了很高的
水平**：19,713,408 参数就能撑起可用的中文理解与生成。这是整个方案的支点 —— 中文能力
由基座预训练给定，SFT 只负责把「说话」扭成「说话 + 吐指令」，不负责从零教它中文。
（注：这里没有做过多基座的横评，「很高水平」的依据是它在 SFT 后的实际表现 ——
见第六节留出集与 ProbeEval 的数字 —— 而不是一份模型榜单。）

### 3.2 为什么是纯 Java 手写前向

PyTorch 的 JNI 运行时本身就占 200MB+，ONNX Runtime 也要 100MB+，都带不进 JVM 的预算里。
手写 int8 前向后：**权重 28MB + 激活几十 MB**，`-Xmx96m` 就能跑。

### 3.3 为什么 int8 逐行对称量化

`export_weights.py` 的 `is_quantizable()` 只量化 2 维张量，且**排除 `embed_tokens` / `lm_head` / `norm`**。
`lm_head` 与 `embed_tokens` 是 tied 的（`torch.equal` 实测 True），以 `alias_of` 方式只存一份 fp32。
实测 int8 版与 fp32 版贪心解码 **22/24 逐位一致**（两处分歧都发生在近并列 token 上，见下），
且 int8 质量不比 fp32 差、速度快约 2 倍。

两处分歧（`Int8GreedyCompare`，24 条探针）：

| 提示       | 首个分歧位 | fp32 | int8 |
|----------|-------|------|------|
| 对面在楼梯口架着 | @1    | 归    | 认    |
| 他们几个人    | @38   | 近    | 中    |

前者只是措辞分叉（`我归队` vs `我认…`），意图与槽位完全相同，都是 `MOVE_TO 地点楼梯`。
后者分歧落在槽位段（`距离近` vs `距离中`），但该样本在 **fp32 下本身就已经退化**——
生成的是 `REPORT_ENEMY 方位西 数量多 距离西 数量多 距离近` 这种重复槽位，int8 只是把
重复里的一个词换成了 `中`。换句话说这处不是量化引入的新问题，两边都不可用；
`TcbCommandMask` 约束解码会把这类重复槽位直接截断。

### 3.4 为什么保留 `<sep>` 不提前停

训练格式是 `回复<sep><cmd>意图 槽位<sep><eos>`。若遇 `<sep>` 就停，`<cmd>` 段永远生成不出来，
意图识别直接失效。`stopAtSep` 必须为 `false`。

### 3.5 为什么不做 3-gram 去重屏蔽（踩过的坑）

`<cmd>` **不在词表里**，被拆成 `<` `c` `m` `d` `>` 五个字符 token。
多轮历史里每轮都出现 `<cmd>`，于是 (`<`, `c`, `m`) 这个三元组反复出现，
3-gram 屏蔽规则会把 `m` 钉死在 `-inf`，模型只能退而求其次输出 `<md<`。

实测症状：多轮第 2 轮起全是 `救你一把<md<RESCUE`、`我压着<md<SUPPRESS`，意图名还被切坏成 `SUPPON`。
**去掉屏蔽后同一批提示全部恢复正常。** `TcbSampler` 与 `serve/serve_openai.py` 两侧均已移除该逻辑。

### 3.6 KV 前缀复用

每轮会话的历史是上一轮的前缀，只有新增部分需要前向。`BotChatEngine` 用
`commonPrefix(cachedPrefix, prefix)` 求最长公共前缀传给 `TcbSampler.generate(..., reuse, ...)`。
实测 10 轮会话前向 token **1596 → 473，省 70.4%**，且与全量重算**逐 token 一致**（`KvReuseTest` 0/10 不一致）。

---

## 四、OpenAI 兼容 API

```bash
cd <仓库根目录>
python serve/serve_openai.py --port 8123 --key sk-your-key
```

- 端点：`GET /health`（免鉴权）、`GET /v1/models`、
  `POST /v1/chat/completions`（支持 `stream`）、`POST /v1/completions`（裸提示词，像基座模型）
- 鉴权：`Authorization: Bearer <key>` 或 `x-api-key`
- 密钥优先级：`--key` > 环境变量 `TCB_API_KEY` > `.api_key` 文件 > 自动生成并落盘

**输入输出都是纯自然语言，不分格式。**

```bash
curl http://127.0.0.1:8123/v1/chat/completions \
  -H "Authorization: Bearer sk-your-key" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"东北那边几个人"}]}'
```

```json
{"choices": [{"message": {"role": "assistant", "content": "东北角两个，挺近"}}],
 "tcb": {"reply": "东北角两个，挺近", "intent": "REPORT_ENEMY",
         "slots": ["方位东北", "数量两", "距离近"], "elapsed_ms": 210.5}}
```

- 请求 `content` 直接写玩家的话，**不需要** `[血37 弹12]` 状态前缀，也不需要任何标记。
- 返回 `content` 只有自然语言，**不含** `<sep>` / `<cmd>` / 意图名 —— 当普通对话模型用即可。
- 需要驱动 Bot 行为时读非标准扩展字段 **`tcb`**：`{reply, intent, slots, history_turns, elapsed_ms, raw}`。
  `raw` 是模型原始输出（`回复<sep><cmd>意图 槽位`），排查问题用。
- 多轮时把返回的自然语言原样作为 assistant 消息回传即可；服务端用 `history_reply()`
  统一压成纯自然语言，即使客户端传的是老格式（带 `<cmd>` 段）也能正确还原成训练见过的历史形状。
- `stream: true` 时先把整轮跑完、再按 4 字符分片吐 SSE —— 因为 `content` 只有自然语言，
  逐 token 流式会把 `<sep>`、`<cmd>` 漏给客户端。`tcb` 在最后一个 chunk 里给出。

注意：Python 侧是 fp32 单核，实测单句平均 **233 ms**、最差 348 ms（Java int8 纯模型 41.1 ms），
比 Java 慢一个量级，属预期。
**线上接入请用 Java 侧 `BotChatEngine`。**

---

## 五、验证命令

Java 侧只需要 JDK 17；Python 侧的脚本（标 `python` 的）先按 `README.md` 5.0 建好虚拟环境并
`pip install -r requirements.txt`。推理不需要 Python。

```bash
cd <仓库根目录>

# 编译（只依赖 JDK 17，无第三方依赖）
bash java/build.sh

# 也可以分段编译
bash java/build.sh ai      # 只编译 java/src/main/java（内核 + 对话层 + bridge）
bash java/build.sh test    # 只编译 java/javatest

# 单核基准（-XX:ActiveProcessorCount=1 模拟单核）
java -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 \
    -XX:ActiveProcessorCount=1 -Xmx96m -XX:+UseSerialGC --add-modules jdk.incubator.vector \
    -cp "java/out/classes;java/out/javatest" \
    ChatDebug out/sft_v16_int8.tcbw out/vocab.json

# KV 复用一致性（要同时加载两份模型，堆给 96m 会 OOM，至少 160m）
java -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 \
    -XX:ActiveProcessorCount=1 -Xmx192m --add-modules jdk.incubator.vector \
    -cp "java/out/classes;java/out/javatest" \
    KvReuseTest out/sft_v16_int8.tcbw out/vocab.json

# Java 内核 vs numpy 参考实现：逐 token 数值对齐（顺带报单线程性能与堆占用）
# 参考值必须与权重同源，换权重后要重新导出，否则是假失败：
TCBC_WEIGHTS="runs/sft_v16/chosen_ep8.pt" python bench/dump_ref_logits.py
# 同一脚本加 TCBC_INT8=0 再导一份 fp32 参考，图7 的 int8/fp32 对照要用它：
TCBC_WEIGHTS="runs/sft_v16/chosen_ep8.pt" TCBC_INT8=0 python bench/dump_ref_logits.py
java -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 \
    --add-modules jdk.incubator.vector -Xmx256m \
    -cp "java/out/classes" \
    com.Harry_H2O.tacticalyuanyuan.llm.SelfTest \
    out/sft_v16_int8.tcbw out/ref_logits.bin out/ref_logits.json

# int8 vs fp32 贪心解码逐位比对（24 条探针；参考序列由 PyTorch 侧导出）
python bench/greedy_decode.py
java -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 \
    --add-modules jdk.incubator.vector -Xmx256m -cp "java/out/classes;java/out/javatest" \
    com.Harry_H2O.tacticalyuanyuan.llm.Int8GreedyCompare \
    out/sft_v16_int8.tcbw out/vocab.json out/greedy_ref.json

# Java int8 内核 vs PyTorch fp32 贪心解码，24 条探针逐 token 比对（量化等价性）
python bench/greedy_decode.py          # 先生成 out/greedy_ref.json
java -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 \
    --add-modules jdk.incubator.vector -cp "java/out/classes;java/out/javatest" \
    com.Harry_H2O.tacticalyuanyuan.llm.Int8GreedyCompare \
    out/sft_v16_int8.tcbw out/vocab.json out/greedy_ref.json

# 单核 + 不同堆上限的 RSS 实测表（PASS/FAIL 取自上面的 SelfTest）
python bench/bench_rss.py

# 意图正确率（带标准答案）
python eval/eval_intent_acc.py \
    --weights runs/sft_v16/chosen_ep8.pt --holdout eval/holdout_v3_clean.jsonl

# 自动识别 CPU / 核显 / 独显并分别测 TPS（核显跑不动会自动跳过并记原因）
python bench/hwbench.py --devices all

# 一键复现 8 张统计图 + out/report/REPORT.md（--reuse 只重画不重跑 Java）
python bench/report.py

# 把报告 + 8 张图打成单个自包含 HTML（图片 base64 内嵌）
python bench/bundle_report.py
```

**最省事的是 `run_all.bat`**（双击即可）：它把上面这些按正确顺序串起来，
产物是 `out/report/REPORT.html` 单文件 —— 8 张图全内嵌，发出去对方双击就能看，
不用解压、不用装 Markdown 阅读器。`run_all.bat --reuse` 只重画不重跑（约 10 秒）。

**坑**：以上命令**必须在 仓库根目录 目录下**跑 —— classpath（`java/out/...`）、权重（`out/...`）、
语料（`corpus/...`）全是相对该目录的路径。在 `java/` 下跑 Java 测试时 classpath 要改成 `out/...`、
权重改成 `../out/...`，两套写法不能混用。
输出中文需 `-Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8`，否则是 GBK 乱码。

---

## 六、已知短板

零重叠留出集 `eval/holdout_v17.jsonl`（48 条 / 24 意图，贪心、单线程）在 `runs/sft_v16/chosen_ep8.pt` 上：
**意图 37/48 = 77.1%**，槽位 34/48 = 70.8%，完全正确 34/48 = 70.8%。这 48 条的 user 文本与
训练语料交集 **0**（`tools/check_splits.py` 核验），所以它是泛化口径。

旧留出集 `eval/holdout_v3_clean.jsonl`（77 条）的 75/77 = 97.4% **已弃用**：那 77 条**全部**进了
后续训练语料，是默写分数，只能当回归测试。`eval/intent_holdout.jsonl` 的 72 条同样有 60 条已入训。

24 个意图里 14 个满分：`FOLLOW`/`REGROUP`/`SCOUT`/`SUPPRESS`/`CEASE_FIRE`/`RELOAD`/`SWITCH_WEAPON`/
`THROW_SMOKE`/`THROW_FLASH`/`THROW_FRAG`/`RESCUE`/`REQUEST_SUPPORT`/`REFUSE`/`CHAT`。

| 问题                               | 现状      | 说明                                                                                   |
|----------------------------------|---------|--------------------------------------------------------------------------------------|
| `CLARIFY`                        | 0/4（0%） | 四个裸词 `哪个高台`/`往哪边`/`打谁`/`你说啥` 被答成 `REPORT_ENEMY`/`CHAT`；语料里 `往哪` 21 票全是 CHAT，`打谁` 0 票 |
| `PUSH`/`RETREAT`/`FLANK`         | 各 1/2   | 意图对但丢方位槽 —— 这三类的 `方位` 标注在语料里几乎为 0（`SUPPRESS`/投掷类是完整的）                                |
| `MOVE_TO`                        | 4/7     | 「守着/蹲着 + 地标」在 `MOVE_TO` 与 `HOLD` 之间摇摆；`爬到` 在语料里只有 1 条且标 `REFUSE`                     |
| `COVER_ME`/`ACK`/`REPORT_STATUS` | 各 0/1   | `帮我看着点，我换弹` 的 `RELOAD` 抢主导；`收到，这就去` 判 CHAT；`报一下你的情况` 判 `REPORT_ENEMY`                |

这些全是**语料覆盖**问题，不是推理内核问题 —— 补说法形状重训即可，无需改代码。
`ProbeEval` 的 68 条探针题已在语料里覆盖过（且 63 条被短语表接管），衡量的是「上线口径」；
留出集衡量的是「没见过的话」。两个数字都要看。

**选型口径**：`best.pt`（按 val_loss）在这个任务上不可用 —— val 只有 34 窗，
且与意图正确率不相关。现在用 `tools/carve_dev.py` 从训练语料按意图分层切出
**276 条真正未见的 dev 集**（每意图 12 条，与留出集文本零重叠），用 dev 挑 epoch，留出集只做最终报告。

注：「换个狙」曾被答成 `MOVE_TO 地点出生点`，**去掉 3-gram 屏蔽后已修复**，现在稳定输出
`SWITCH_WEAPON [武器狙]`。

---

## 七、未完成 / 挂起

- ~~**GPU 加速**：AMD RX 7700 XT（gfx1101）的 ROCm Windows wheel 已确认存在
  （`https://nightly.repo.amd.com/rocm/whl-next/`），但 CloudFront 到本地实测仅 4 MB/min，
  1.1GB 要数小时，已挂起。恢复后 `train_arena.py` 的 `cuda` 分支会自动生效。~~
  → **已完成（2026-11-29）**。源站现在有 2–4.5 MB/s，全套 1.35 GB 约 10 分钟装完。
  环境在 **`<短路径>\rv`**（必须短路径，否则 `rocm-sdk-libraries` 里的 260 字符路径撞 `MAX_PATH`）。
  实测 **11.9× 加速**（1469 → 17497 tok/s），8 epoch 从约 40 分钟降到 3.3 分钟。
  详见 `docs/GPU_TRAIN.md`。注意这里是双显卡，设备 0 是核显（SM 1），脚本会自动选 `cuda:1`（RX 7700 XT, SM 27）。
- ~~**槽位合法率 0%**：`<sep>` 会泄漏到槽位值里（如 `slots=['目标队友<sep>']`）。~~
  → **已解决**。`<sep>` 是训练格式里的合法分隔符（`data.py` 会在 assistant 段末尾补一个），
  模型因此稳定输出「意图`<sep>`」。修法在评测侧：`eval/eval_intent_acc.py:70`
  把 `<cmd>` 段的 `<sep>` 当空白切（`tail = tail.replace("<sep>", " ")`），
  否则意图名会变成 `REGROUP<sep>`。现槽位正确 55/77 = 71.4%，与意图准确率同量级。
- **宿主接线**：**不在本库范围内**。`BotChatEngine` / `BotOrderBoard` / `BotOrderDriver` /
  `LandmarkResolver` 在本仓库内除 `core/chat/` 自身外零引用 —— 没有任何事件注册、
  聊天钩子或配置读取，宿主侧需要自己调用（见 `README.md` 第六节）。
- **推理侧 GPU**：**没做，也不建议做**。单核纯模型 41.1 ms（含短语表 17.1 ms）已满足「毫秒级」要求，而
  `exe/`（纯 C）与 `java/`（纯 Java）两条推理路径都刻意零依赖 —— 引入 DirectML/D3D12
  需要带进一个 GPU 运行时（数百 MB），与「推理内存 ≤300MB」直接冲突。
  真要提速，先走 `KvReuseTest` 已验证的 KV 前缀复用（省 70.4% 前向）。
- **g32 分组量化**：有望把 22/24 提到 24/24（逐行单 scale 换成 32 列一组），但需同时改
  `export_weights.py` / `TcbWeights` / `Linear` / `Kernels` 四处，收益不明显，暂不做。
