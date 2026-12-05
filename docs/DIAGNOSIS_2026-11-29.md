# 基座复读 / 战术退化 —— 根因定位报告

> 日期：2026-11-29　诊断对象：`exe/tcb-server.exe`（双模型版 59,177,618 B）
> 结论：**两个问题互不相关，各有独立根因，且都已复现到具体代码行 / 具体语料统计。**

---

## 问题一：基座模型「不论发什么都只回一句」

### 复现

在 PyTorch（`MiniYuanYuan/examples/chat.py`）里，同一权重、同一 `<bos><user>…<sep><assistant>` 格式，四个问题得到四个不同回答 —— **模型本身没坏**：

| 输入 | PyTorch 输出 |
|---|---|
| 你好，你是谁？ | 我是沅沅，来自湘西龙舟之乡沅陵县。 |
| 掩护我 | 先别急着往下说，你现在最想让我帮你理一理？ |
| 今天天气怎么样 | 是呀，今天天气不错，祝你今天开心。 |
| 讲个笑话 | 怎么了，是心里堵得慌？ |

C 服务端（`--model base`）用字符串 `content` 时也全部正常。**只有一种输入会退化**：

```python
# content 是字符串 → 正常，四个问题四个回答
{"role": "user", "content": "你好"}

# content 是数组（OpenAI 多模态标准格式）→ 全部退化成同一句
{"role": "user", "content": [{"type": "text", "text": "你好"}]}
```

实测输出（三个不同问题，逐字相同）：

> 周末的科技馆展厅里，人们会在展厅里进行，展厅里人来人往，大家围着它走，大家就在这儿等着。

**与线上报告的句子一字不差。**

### 根因

`exe/http.c:196`

```c
const char *content = json_str(json_get(m, "content"));
```

`json.c:423` 的 `json_str` 只认 `J_STR`：

```c
const char *json_str(const JVal *v) {
    return (v && v->t == J_STR) ? v->str : NULL;
}
```

当 `content` 是数组时返回 `NULL`，`build_prompt()` 里所有 `content ? content : ""` 全部落到空串，于是**每一轮对话的 user 内容都被抹成空**。最终提示词恒为：

```
<bos><user><sep><assistant>
```

模型对这个空提问的贪心续写是固定的 —— 就是那句「周末的科技馆展厅里…」。**跟发什么完全无关，因为发的内容根本没进提示词。**

### 连带影响

- `system` 消息同样走 `json_str`，数组格式的 system 也被丢弃（`http.c:199` 直接 `continue`，本来就不支持 system，影响较小）。
- `assistant` 历史消息若为数组，`historyReply("")` 也会把历史清空。
- 空 `content` 字符串（`""`）**不是**这个 bug，但同样会触发那句固定输出 —— 这是模型对空输入的固有贪心续写，属于正常现象，只需在上游拒绝空消息。

### 修复方案（未实施，等确认）

在 `build_prompt()` 里加一个把「字符串或数组」统一取文本的辅助函数：

```c
/* content 可能是字符串，也可能是 OpenAI 多模态数组
 * [{"type":"text","text":"..."}, {"type":"image_url",...}]
 * 数组时把所有 type=="text" 的 text 拼起来；没有文本则返回空串。 */
static char *content_text(const JVal *m) { ... }
```

替换 `http.c:196`、`:217` 两处 `json_str(json_get(m,"content"))`。
另在 `handleChat` 里对「所有 user 内容拼完仍为空」的请求返回 400，而不是让模型对空提示词瞎编。

---

## 问题二：战术模型语言能力退化，只会战术层面

### 实测

C 服务端（当时的模型名 `tcb-tactical-19m`，现为 `tactical-yuanyuan-19m`）：

| 闲聊输入 | 输出 | 意图 |
|---|---|---|
| 你好 | 知道了 | ACK |
| 你是谁 | 你队友友还是你自己弄 | CHAT |
| 今天天气怎么样 | 一般 | CHAT |
| 讲个笑话 | 笑话好 | CHAT |
| 你喜欢吃什么 | 我偏爱 | CHAT |
| 我叫小明 | 我不叫 | REFUSE |
| 你累不累 | 不累 | CHAT |
| 谢谢 | 不客气 | CHAT |
| 在吗 | 嗯 | ACK |
| 我们聊聊天吧 | 行 | ACK |

战术类则完全正常：`掩护我`→我压着/COVER_ME、`敌人在哪`→右边那边三个，远/REPORT_ENEMY、`撤退`→我跑/RETREAT、`扔雷`→炸完了我上/THROW_FRAG。

**不是「不会说话」，是「只会说 2–4 个字」。**

### 根因：语料的长度分布就是 2–4 字

`corpus/merged/tactical_v3.jsonl` 共 8337 条 / 14672 个 assistant 轮，统计：

| 指标 | 值 |
|---|---|
| 含 `<cmd>` 的 assistant 轮 | **14672 / 14672 = 100.0%** |
| 纯闲聊样本（不含 `<cmd>`） | **0 条** |
| 回复正文长度中位数 | **4 字** |
| 回复正文长度均值 | 4.1 字 |
| 1–3 字占比 | **48.7%** |
| ≥8 字占比 | **7.4%** |
| 最大长度 | 11 字 |

直方图：

```
 1 字:   360 次
 2 字:  2371 次
 3 字:  4412 次
 4 字:  3429 次
 5 字:  1339 次
 6 字:   763 次
 7 字:   905 次
 8 字:   442 次
 9 字:   322 次
10 字:   256 次
11 字:    73 次
```

### 三个叠加因素

1. **100% 的样本都带 `<cmd>`** —— 模型从未见过「只说话、不输出指令」的形态，任何输入都会强制接一个 `<cmd>`。这是设计如此（战术模型必须驱动行为），但它挤压了纯对话能力。
2. **中位数 4 字** —— 模型的长度先验就是 2–4 字。就算语义理解对了（"今天天气怎么样"→"一般" 确实答对了），也被长度先验截断成电报体。
3. **`max_tokens` 默认 48，但模型自己 4 个字就吐 `<sep><eos>`** —— 不是解码截断，是模型学到的分布。

另注：`user` 侧 32.6%（4782/14672）带 `[血10 弹30]` 状态前缀，其余是裸口语。所以模型见过「无状态前缀」的输入，输入侧不是问题。

### 修复方向（未实施，等确认）

保持「一句话 + `<cmd>`」的骨架，但**把正文长度分布拉长**，同时补闲聊：

1. **补纯闲聊语料**（约 3000–5000 条）：assistant 只回话、`<cmd>CHAT`，正文 10–40 字。覆盖问候、自我介绍、天气、闲聊、情绪、提问反问。
2. **拉长现有战术回复的正文**：把「我压着」扩成「我压着，你先走」，把「我跑」扩成「我跑，你别跟丢」。同一意图保留短版和长版，让模型学会按语境选长度。
3. **加长度控制标记**（可选）：在 user 侧加 `[简短]` / `[多说点]`，让长度可控。
4. **训练时对闲聊样本上采样**，避免被 14672 条战术样本淹没。

**代价**：正文变长 → 生成 token 数变多 → 延迟上升。已确认「可以牺牲一些速度」。

---

## 附：本次诊断用到的复现命令

```bash
# 1. 起基座服务
cd exe
./tcb-server.exe --model base --port 8124 --no-key

# 2. 复现 content 数组 bug（返回固定一句）
curl -s http://127.0.0.1:8124/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"miniyuanyuan-base-19m","messages":[{"role":"user","content":[{"type":"text","text":"你好"}]}],"max_tokens":64}'

# 3. 对照：content 字符串（正常）
curl -s http://127.0.0.1:8124/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"miniyuanyuan-base-19m","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

PyTorch 侧对照（证明模型没坏）：

```bash
cd MiniYuanYuan
<短路径>/rv/Scripts/python.exe examples/chat.py --model weights/m12l_d384_ep2_fp16.pt --prompt "你好，你是谁？"
```
