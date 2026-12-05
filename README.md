# 战术沅沅 TacticalYuanYuan · 战术对话语言模型

给游戏里的 AI 队友装上「听得懂人话」的能力：玩家说一句口语，Bot 回一句话，
同时吐出一条结构化指令驱动行为（去哪、打谁、扔什么、撤还是压）。

**硬指标**：单核 CPU 毫秒级出话 ｜ 推理内存 ≤ 300 MB ｜ 能搭话、能战术交流、语言能驱动行为。

---

## 一、它是什么

| 项目 | 值                                                                                                        |
|----|----------------------------------------------------------------------------------------------------------|
| 名字 | 中文 **战术沅沅** ／ 英文 **TacticalYuanYuan**（dev16）                                                             |
| 基座 | [MiniYuanYuan](https://github.com/deng-cn/MiniYuanYuan) `m12l_d384_ep2_fp16.pt`                          |
| 参数 | **19,713,408**（d=384 / 12 层 / 12 头 / 2 KV / i=1152 / vocab=8302）                                         |
| 权重 | `out/sft_v16_int8.tcbw`，**文件 28.1 MB / 加载后常驻 40 MB**（int8 逐行对称量化）                                        |
| 推理 | **纯 Java 手写前向**，零原生依赖，`-Xmx96m` 可跑                                                                       |
| 实测 | 单核**纯模型 41.1 ms / 句**（P95 56 ms，最差 56 ms，n=15）；命中短语表则 **0 ms**。全样本平均 17.1 ms（21/36 走表）。进程 RSS **143 MB** |
| 意图 | ProbeEval 全路径 29/29 = 100%｜纯模型 29/29 = 100%｜零重叠留出集 37/48 = 77.1%                                         |

**这不是「套壳调 API」**。模型、语料、训练、量化、推理内核全部在本地，离线可跑，
没有任何网络请求，也没有 Python 运行时进 JVM。

---

## 二、为什么是这条路（而不是量化大模型）

原始需求给了两条路线：

- **A：量化一个小的大语言模型再微调**（如 Qwen2.5-0.5B 的 4bit）
- **B：用大模型生成语料库，本地从零训练**

两条都走不通，原因很硬：

| 路线                | 为什么不行                                                                                                    |
|-------------------|----------------------------------------------------------------------------------------------------------|
| A（量化 0.5B 到 4bit） | 权重就要 350 MB+，还没算 KV cache 和运行时，**直接超过 300 MB**；单核解码 0.5B 每 token 数十毫秒，一句话 30 token 就是 1 秒以上，**够不到「毫秒级」** |
| B（20M 从零训练）       | 5000 条语料喂一个随机初始化的 20M 模型，**必然欠拟合**：它学不会中文的字符分布，输出会是无意义字符流                                                |

所以实际走的是 **B 的变体**：

> 拿一个**在极小参数量下仍有强中文能力**的预训练模型（MiniYuanYuan，19.7M）当初始化，
> 用大模型生成的语料做 **SFT**（`--init-weights` 热启动），再量化成 int8 手写推理。

**选 MiniYuanYuan 不是随便挑的 20M 权重。** 它的价值就在于「极小参数量 + 高性能中文」
这个组合：19,713,408 个参数撑起了可用的中文理解与生成，换同规模的多语言模型或英文模型，
中文这一块会明显掉档，而中文恰恰是主场景 —— 玩家不会用英文喊「东北有人」。

这条路同时满足了三条互相冲突的约束：参数量够小（内存）、中文能力够用（质量）、
纯 Java 手写（不引运行时）。在此基础上再叠一层短语表：高频、答案确定的短句走查表，
把延迟压到 0 ms 且保证确定性；没见过的说法才落到模型上。两层各管一段，不是谁兜谁的底。

---

## 三、它怎么工作

一句话的完整链路：

```
玩家: "东北那边几个人"
   │
   ├─ ① ChatTurnFilter     去重/去刷屏，决定这句要不要进历史
   ├─ ② BotStatusInjector  把 [血37 弹12] 这种真实状态拼进提示
   ├─ ③ BotPhrasebook      短句查表 —— 命中就直接出答案，不过模型（63/68 命中）
   ├─ ④ TinyLm + TcbSampler 模型前向 + KV 前缀复用（10 轮会话省 70.4% 前向）
   ├─ ⑤ TcbCommandMask     命令段字符级 Trie 约束，只允许 24 意图 + 6 类槽位
   ├─ ⑥ TcbCommandParser   解析 <cmd> 段，越界内容整条丢弃
   ├─ ⑦ BotSlotGuard       丢掉语料里没依据的槽位（防止 Bot 跑错地方）
   └─ ⑧ BotOrderDriver     意图 → ActionIntent，交给宿主的状态机
   │
   ▼
Bot: "东北边有一个，远"  +  REPORT_ENEMY[方位东北 数量一 距离远]
```

关键设计是 **⑦ 槽位守卫**：20M 模型学不会「哪句话里真的有地标」，语料里
`REQUEST_SUPPORT` 有 259/273 条槽位无依据。与其指望模型学会，不如**推理侧丢弃无依据槽位** ——
错一个标签玩家看不出来，Bot 跑错方向玩家立刻发现。

详见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) 与 [`docs/INTENTS.md`](docs/INTENTS.md)。

---

## 四、目录

```

├── README.md              ← 你在这里
├── INDEX.md               总索引（含全部历史决策与踩坑记录）
├── LICENSE                本项目许可（CC BY-NC-SA 4.0 全文）
├── NOTICE.md              基座署名、修改声明、第三方组件
├── docs/                  技术文档
│   ├── ARCHITECTURE.md    架构与原理（基座变更、量化、KV 复用、约束解码）
│   ├── INTENTS.md         24 个意图 + 槽位封闭表（写语料/接线的权威参考）
│   ├── corpus_spec.md     单轮语料规范
│   ├── corpus_spec_v3.md  多轮语料规范
│   ├── GPU_TRAIN.md       ROCm 训练环境搭建
│   └── SFT_V7_REPORT.md   v7 时期工作记录（历史）
├── java/                  Java 推理内核 + 对话层 + 测试
│   ├── src/main/java/.../llm/     TinyLm / TcbSampler / TcbCommandMask …
│   ├── src/main/java/.../core/chat/  BotChatEngine / BotOrderDriver …
│   ├── javatest/          ProbeEval / ChatBenchmark / SelfTest …
│   ├── src/main/java/.../core/bridge/  Vec3 / WorldView / ActionIntent …（宿主对接类型）
│   └── build.sh           一键编译（纯 JDK，无第三方依赖）
├── bench/                 基准与评测
│   ├── hwbench.py         自动识别 CPU/iGPU/dGPU 分别测 TPS
│   └── report.py          一键复现全部统计图与 REPORT.md
├── eval/                  意图正确率评测 + 留出集
├── corpus/                语料（seed 源集 / raw 教师原始输出 / merged v16 成品）
├── runs/sft_v16/          **当前线上权重来源**（挑的是 epoch8）
├── tools/                 语料生成器、组装器、校验器、导出器
├── teacher/               教师模型提示词与规范
├── serve/                 OpenAI 兼容 HTTP API
└── requirements.txt       Python 侧依赖（推理侧不需要）
```


`docs/GPU_TRAIN.md`、`docs/DIAGNOSIS_2026-11-29.md` 是当时的实验记录，其中的
`exe/`、`<短路径>/rv` 等写法指代本地路径，与仓库无关。

---

## 五、跑起来

### 5.0 Python 环境（只有训练 / 评测 / 出图需要）

**推理不需要 Python。** 线上跑的是 `java/` 的纯 JDK 内核，JVM 里没有任何 Python 运行时。
下面这些脚本只在「重新训练、重新评测、重新出报告」时才用到：

```bash
cd <仓库根目录>
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt    # Windows
.venv/bin/python -m pip install -r requirements.txt            # Linux / macOS
```

装完之后本文档里所有 `python xxx.py` 都换成 `.venv/Scripts/python.exe xxx.py`
（Linux/macOS 是 `.venv/bin/python`），或者先激活虚拟环境再直接写 `python`。

### 5.1 编译

只依赖 JDK 17，**没有第三方依赖**（无 PyTorch / ONNX / 原生库）：

```bash
cd <仓库根目录>
bash java/build.sh          # 主源码 → 测试，约 5 秒
```

分段编译：

```bash
bash java/build.sh ai       # 只编译 java/src/main/java
bash java/build.sh test     # 只编译 java/javatest
```

需要 JDK 17+。`build.sh` 会依次找 `JAVAC` 环境变量、`JAVA_HOME`、`C:/Program Files/Java/jdk-*` 与 `/usr/lib/jvm/*`，都没有才退回 PATH 上的 `javac`；也可以直接 `JAVAC=/path/to/javac bash java/build.sh`。
**不要漏拷资源** —— `build.sh` 里 `cp -r src/main/resources/. $CLS_AI/` 那行删掉的话，
`BotPhrasebook.getResourceAsStream` 会拿到 null，短语表静默退化成空表：
编译能过、测试全绿，线上却少一层。

### 5.2 单核基准

在 `java/` 下跑（classpath 用 `out/...`、权重用 `../out/...`）。下面的 `java` 指你的 JDK 17+ 可执行文件 —— 若 PATH 上的 `java` 是 Oracle javapath 之类的转发 shim，请换成真实路径（`echo %JAVA_HOME%` 可查）：

```bash
cd java
java --add-modules jdk.incubator.vector \
  -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 \
  -XX:ActiveProcessorCount=1 -Xmx96m -XX:+UseSerialGC \
  -cp "out/javatest;out/classes" \
  ChatDebug ../out/sft_v16_int8.tcbw ../out/vocab.json
```

`ChatDebug` 打三条样例的完整 token 流与解码结果；`ProbeRepeat` 打 10 次采样
的意图稳定性（同一句问 10 遍，看意图是否漂移）。

也可以在仓库根目录把 classpath 写成 `java/out/classes`、权重写成 `out/...`。
**两套写法不能混用** —— 混了就是 `ClassNotFoundException` 或 `NoSuchFileException`。

### 5.3 一键跑完并出单文件报告（推荐）

**双击 `run_all.bat`** 即可。它按顺序做五件事：找 Python/Java → 编译 → 硬件探测 →
全量评测 + 出图 → 打包单文件 HTML。

> 它内部调 `java/build.sh` 一键编译，全部测试（`ProbeEval` / `ChatBenchmark` /
> `FilterTest` / `SlotGuardEval`）都只依赖本仓库代码。不想重跑 Java 的话，
> 可以只跑 `bench/report.py --reuse` 复用仓库里已提交的 `out/report/raw/` 日志重画图。
> 仓库里的 `out/report/REPORT.html` 就是完整跑过一次的产物，可直接看。

```bat
run_all.bat                :: 全量，重跑所有测试（约 5-8 分钟）
run_all.bat --reuse        :: 复用 out\report\raw 旧日志，只重画图并重新打包（约 10 秒）
run_all.bat --no-hwbench   :: 跳过硬件探测，沿用已有 hwbench.json
run_all.bat --skip-build   :: 跳过 Java 编译
run_all.bat --open         :: 结束后自动打开生成的 HTML
```

产物在 `out/report/`：

| 文件                                        | 说明                                    |
|-------------------------------------------|---------------------------------------|
| `REPORT.html`                             | **单文件报告**，8 张图 base64 内嵌，双击就能看、能直接发出去 |
| `REPORT.md`                               | 同内容 Markdown，给仓库/编辑器看                 |
| `fig1_accuracy.png` … `fig8_ablation.png` | 8 张图（HTML 里已内嵌，单独留着方便引用）              |
| `raw/*.txt`                               | 每个测试的完整 stdout，报告里每个数字都能在这里回溯         |

退出码：`0` 全通过 ｜ `1` 环境缺失 ｜ `2` 某一步失败 ｜ `3` 报告缺图。

也可以拆开单独跑：

```bash
python bench/report.py            # 只出图 + REPORT.md
python bench/report.py --reuse    # 复用旧日志重画
python bench/bundle_report.py     # 只把 REPORT.md 打成单文件 HTML
```

`bundle_report.py` 不依赖 markdown/mistune —— 自己写了个够用的行级解析器（本项目报告
只用标题、表格、列表、引用、图片、粗体、行内代码这几种语法）。图片找不到会渲染成
红框「缺失」占位，绝不静默跳过：少一张图的报告比没有报告更误导人。

### 5.4 硬件实测（CPU / 核显 / 独显分别测 TPS）

```bash
python bench/hwbench.py
# 或只测 CPU：
python bench/hwbench.py --devices cpu
```

### 5.5 OpenAI 兼容 API

```bash
python serve/serve_openai.py --port 8123 --key sk-your-key
```

模型名 `tactical-yuanyuan-19m`，`/v1/chat/completions` 兼容，支持流式。
**仅用于调试与对照**，正式接入请走 Java 内核（见下）。

---

## 六、怎么接进宿主（由接入方完成）

本库是**纯 Java、零外部依赖**的独立组件：不注册事件、不挂聊天钩子、不读配置，
只暴露 API。宿主侧要做的事就是把三个接口实现出来（见 6.1），
其余（事件注册、消息发送、每帧调度）由使用者自己接线。

```java
// 1. 启动时加载一次（权重 28MB，加载约 140ms）
BotChatEngine engine = BotChatEngine.open(
        Path.of("config/tacticalyuanyuan/sft_v16_int8.tcbw"),
        Path.of("config/tacticalyuanyuan/vocab.json"));

// 2. 玩家发言 → 异步拿结果（内部单线程队列，不阻塞主线程）
engine.submit(botUuid, "[血37 弹12]", "东北", playerText).thenAccept(reply -> {
    if (reply == null) return;               // 队列满或引擎已关
    say(reply.text);                          // 聊天回显
    BotOrderBoard.instance().post(botUuid, new BotOrder(   // 持续指令（200 tick 后过期）
            reply.intent, reply.slots, playerUuid,
            now, now + 200, reply.text));
});

// 3. 每帧在自主决策之后套一层：把你的 Action 包成 ActionIntent，再取回
ActionIntent proposed = ActionIntent.moveTo(myNextWaypoint);
ActionIntent finalIntent = BotOrderDriver.apply(
        mySink,                 // BehaviorSink
        myWorld,                // WorldView
        proposed,               // 自主决策给出的动作
        BotOrderBoard.instance().current(botUuid, now),
        myLandmarkResolver);    // 可为 LandmarkResolver.NONE
```

### 6.1 三个接口（你实现，库调用）

| 接口                 | 职责                                                                                                          |
|--------------------|-------------------------------------------------------------------------------------------------------------|
| `WorldView`        | 读当前世界：`healthRatio()`、`ammoInMagazine()`、`self()`、`allies()`、`enemies()`                                    |
| `BehaviorSink`     | 写行为状态：`changeTactical(TacticalMode)`、`changeTone(CombatMode)`、`setMovementGoal(Vec3)`、`forceAimPoint(Vec3)` |
| `LandmarkResolver` | 「高台/东边那栋楼」→ 坐标；不实现就用 `LandmarkResolver.NONE`                                                                |

`EntityView` 只有 `uuid()` 和 `position()`，用适配器包住你自己的实体类型即可。
`ActionIntent` 的 `Type` 覆盖 `IDLE/MOVE_TO/AIM/SHOOT/RELOAD/SWITCH_WEAPON/THROW/
SPRINT/CROUCH/JUMP/ROLL/CLIMB`，最后按 `type()` 分派到你自己的动作系统。

### 6.2 两类输出

- **纯对话**（`CHAT` / `REPORT_STATUS` 等）：`reply.text` 直接发聊天框，不产生行为。
- **战术指令**（`MOVE_TO` / `FOLLOW` / `RETREAT` / `COVER_ME` / `THROW_SMOKE` …）：
  `reply.intent` + `reply.slots` 进 `BotOrderBoard`，之后每帧由 `BotOrderDriver` 转成动作。
  槽位里出现的地名一律过 `BotSlotGuard`；`LandmarkResolver` 返回 null 时该指令
  **退回自主决策**，不会带着假坐标乱跑。

`reply.elapsedMs` 是本次真实推理耗时（命中短语表时接近 0），可用于监控。

---

## 七、已知短板

- **零重叠留出集 37/48 = 77.1%**（`eval/holdout_v17.jsonl`，48 条 / 24 意图，与训练语料
  user 文本交集 **0**，`tools/check_splits.py` 核验）：这才是泛化口径。槽位 34/48 = 70.8%。
- **旧留出集 75/77 = 97.4% 已弃用**：`eval/holdout_v3_clean.jsonl` 的 77 条**全部**进了后续
  训练语料，那是默写分数，只能当回归测试（`eval/intent_holdout.jsonl` 的 72 条同样有 60 条已入训）。
- **11 条错分四类**：①`CLARIFY` 四个裸词（`哪个高台`/`往哪边`/`打谁`/`你说啥`）被答成
  `REPORT_ENEMY`/`CHAT`；②`PUSH`/`RETREAT`/`FLANK` 丢掉方位槽（语料里这三类几乎没标过
  `方位`）；③「守着/蹲着+地标」在 `MOVE_TO` 与 `HOLD` 之间摇摆；④
  `帮我看着点，我换弹` 的 `RELOAD` 抢了 `COVER_ME` 的主导。
- 长尾仍是**语料覆盖**问题，不是推理内核问题。补语料重训即可，无需改代码。
- **`best.pt` 不可用**：val 只有 34 窗，按 val_loss 挑出来的 epoch 在本任务上反而差
  在 v17 留出集上 `best.pt` 明显差于 `chosen_ep8.pt`。选型改走独立 dev 集
  （`tools/carve_dev.py` → `eval/dev_v17_clean.jsonl` 276 条），详见 `docs/ARCHITECTURE.md`。

---

## 八、许可

本项目（代码、语料、权重、文档）整体采用 **CC BY-NC-SA 4.0**
（署名-非商业性使用-相同方式共享 4.0 国际），详见 [`LICENSE`](LICENSE)。

基座 MiniYuanYuan 为 **CC BY-NC 4.0**（作者 Deng，
https://github.com/deng-cn/MiniYuanYuan）
。虽然本项目是它的的**硬分支**，但由于本项目的权重是它的衍生作品
（SFT 微调 + int8 量化），因此本仓库同样受该协议约束，并**采用更严格的
CC BY-NC-SA 4.0** 发布。基座的署名、许可与修改声明见 [`NOTICE.md`](NOTICE.md)。
