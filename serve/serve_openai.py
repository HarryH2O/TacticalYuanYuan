# -*- coding: utf-8 -*-
"""serve_openai.py —— 把 sft_v16 战术小模型包成一个 OpenAI 兼容的 HTTP 接口。

用途：不启动宿主程序也能验证模型效果，给别的程序（或 Java 侧联调）当后端。
线上游戏内实际跑的是纯 Java int8 内核（{@code core/.../llm/}），本脚本只是**等价验证服务**，
两者拼串规则、贪心/采样参数完全一致。

启动（在仓库根目录下）：
    python serve_openai.py
    python serve_openai.py --port 8000 --key sk-你的密钥

不带 --key 时会自动生成一个随机密钥，写进 .api_key 文件并打印出来。
也可用环境变量 TCB_API_KEY 指定。

调用示例（输入输出都是纯自然语言，跟基座模型一样）：
    curl http://127.0.0.1:8000/v1/chat/completions ^
      -H "Authorization: Bearer sk-..." -H "Content-Type: application/json" ^
      -d "{\"messages\":[{\"role\":\"user\",\"content\":\"东北那边几个人\"}]}"

    -> {"choices":[{"message":{"content":"东北角两个，挺近"}}],
        "tcb":{"reply":"东北角两个，挺近","intent":"REPORT_ENEMY",
               "slots":["方位东北","数量两","距离近"]}}

★ 输入输出不分格式（本版改动的重点）
  请求 content 直接写玩家的话，不用带 [血37 弹12] 这类状态前缀，也不用带任何标记；
  返回 content 就是 Bot 的自然语言回复，**不含** `<sep>` / `<cmd>` / 意图名。
  结构化结果放在非标准扩展字段 tcb 里（reply / intent / slots / elapsed_ms），
  需要驱动行为时读 tcb.intent + tcb.slots，不需要就当普通对话模型用。
  历史里客户端回传 assistant 的自然语言即可，服务端会自动补成训练见过的形状。

★ 只依赖标准库 + torch：不假定运行环境里有 flask/fastapi，为了不额外增加依赖，
  HTTP 用 http.server 手写。

★ 单核毫秒级：torch.set_num_threads(1)，与线上 Java 内核的线程模型对齐。
  CPU 上约 11 ms/token，一句 15 token 约 170 ms —— 比 Java int8 内核慢一个量级，
  这是 Python + fp32 的代价，仅用于验证，不代表线上延迟。

另提供 /v1/completions（裸提示词）：prompt 原样送进模型，返回纯文本，适合拿它当基座模型试。
"""

import argparse
import io
import json
import os
import re
import secrets
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MINI = os.path.join(ROOT, "MiniYuanYuan")
sys.path.insert(0, MINI)
sys.path.insert(0, os.path.join(MINI, "tools"))
sys.path.insert(0, os.path.join(MINI, "moxing"))

MODEL_NAME = "tactical-yuanyuan-19m"
CONFIG = os.path.join(MINI, "configs", "m12l_d384_stdgqa_kv2_bicrossgate1152_share2_w1088.json")
VOCAB = os.path.join(MINI, "corpus", "vocab_v2.json")
DEFAULT_WEIGHTS = os.path.join(ROOT, "runs", "sft_v16", "chosen_ep8.pt")
KEY_FILE = os.path.join(ROOT, ".api_key")

MAX_NEW_TOKENS = 48
TOP_K = 40
TEMP = 0.6
MAX_TURNS = 10          # 与 ChatSession.MAX_TURNS 一致
STREAM_CHUNK = 4        # 流式返回时每次吐几个字符


# ------------------------------------------------------------------ 拼串
def history_reply(text):
    """把客户端回传的 assistant 内容压成「纯自然语言」这一种形状。

    客户端可能回传三种东西：
      1. 我们新版返回的纯自然语言          -> 原样用
      2. 老版返回的 `回复<sep><cmd>意图 槽位` -> 截掉 <cmd> 之后
      3. 用户自己塞的带 <eos>/<sep> 尾巴     -> 截掉尾巴
    统一之后历史里每一轮都只有自然语言，不会出现 `意图 槽位` 这种模型没在
    「历史位置」见过的片段（训练语料里历史轮本来就只保留自然语言）。
    """
    s = (text or "").strip()
    for _ in range(4):
        t = re.sub(r"(?:<sep>\s*)?<cmd>.*$", "", s, flags=re.S)
        t = re.sub(r"<eos>\s*$", "", t).strip()
        t = re.sub(r"<sep>\s*$", "", t).strip()
        if t == s:
            break
        s = t
    # <space>/<newline> 是词表里的特殊 token，还原成普通空白；encode 时还会映射回去。
    return s.replace("<space>", " ").replace("<newline>", " ").strip()


def build_prompt(messages):
    """按 ChatSession.prompt 的规则拼提示串。

    规则：`<bos>` + 每轮 `<user>{用户}<sep><assistant>{助手}<sep>` + 末尾 `<user>{当前}<sep><assistant>`。
    历史 assistant 轮只放自然语言、**不带** `<eos>` —— 只有当前待生成的一轮才由模型自己吐 `<eos>` 收口。
    system 消息没有训练过对应格式，直接忽略（不塞进 user，否则模型会把它当玩家发言的一部分）。
    """
    turns = []
    pending_user = None
    for m in messages or []:
        role = (m.get("role") or "").lower()
        content = m.get("content") or ""
        if role == "system":
            continue
        if role == "user":
            if pending_user is not None:
                # 连续两条 user：前一条没有对应回复，按训练语料不存在这种形状，
                # 合并成一条，避免拼出模型没见过的结构。
                pending_user = pending_user + " " + content.strip()
            else:
                pending_user = content.strip()
        elif role == "assistant":
            if pending_user is not None:
                turns.append((pending_user, history_reply(content)))
                pending_user = None
    if pending_user is None:
        return None, 0
    parts = ["<bos>"]
    for u, a in turns[-MAX_TURNS:]:
        parts.append("<user>" + u + "<sep>")
        parts.append("<assistant>" + a + "<sep>")
    parts.append("<user>" + pending_user + "<sep>")
    parts.append("<assistant>")
    return "".join(parts), len(turns)


def parse_cmd(text):
    """与 TcbCommandParser.parse 同口径：拆出自然语言、意图、槽位。

    只在服务端内部用（生成 tcb 扩展字段）；返回值不会原样出现在 content 里。
    """
    t = text.replace("<space>", " ").replace("<newline>", " ")
    if "<cmd>" not in t:
        return t.replace("<sep>", "").replace("<eos>", "").strip(), "CHAT", []
    head, tail = t.split("<cmd>", 1)
    tail = tail.split("<eos>")[0].replace("<sep>", " ")
    parts = tail.split()
    reply = head.replace("<sep>", "").replace("<eos>", "").strip()
    if not parts:
        return reply, "CHAT", []
    return reply, parts[0], parts[1:]


# ------------------------------------------------------------------ 模型
class Engine(object):
    """单线程推理引擎：一次只跑一个请求，用锁串行化。"""

    def __init__(self, weights, threads=1):
        import torch
        from model_p4 import LMP4, cfg_p4
        from tokenizer import Tokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        with io.open(VOCAB, encoding="utf-8") as f:
            vd = json.load(f)
        with io.open(CONFIG, encoding="utf-8") as f:
            raw = json.load(f)
        raw.pop("_说明", None)
        raw["vocab_size"] = vd["total"]
        raw["eos_token_id"] = 3
        raw["attn_backend"] = "math"
        raw["grad_checkpoint"] = False
        cfg = cfg_p4(**raw)
        model = LMP4(cfg)
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model.load_state_dict(state)
        model.eval()
        self.model = model
        self.tk = Tokenizer(vd)
        self.lock = threading.Lock()
        self.loaded_at = time.time()

    def _logits(self, ids, past, past_len):
        """取最后一个位置的 logits（带 KV cache）。"""
        torch = self.torch
        out = self.model(ids[:, past_len:], None, past, use_cache=True,
                         logits_to_keep=1, position_offset=past_len)
        return out["logits"][0, -1].float(), out["past_key_values"]

    def _pick(self, logits, seen, greedy, temperature, top_k):
        torch = self.torch
        x = logits.clone()
        if temperature and temperature > 0:
            x = x / max(temperature, 1e-5)
        # 不要加 3-gram 去重屏蔽。`<cmd>` 不在词表里，是被拆成 `<` `c` `m` `d` `>` 五个
        # 字符 token 编码的；多轮历史里每轮都出现 `<cmd>`，于是 (`<`,`c`,`m`) 这个三元组
        # 反复出现，屏蔽规则就会把 `m` 钉死在 -inf，模型只能退而求其次输出 `<md<`。
        # 实测：多轮第 2 轮起全是 `救你一把<md<RESCUE`、`我压着<md<SUPPRESS`，
        # 意图名还会被切坏（`SUPPON`）。去掉屏蔽后同一批提示全部恢复正常。
        if greedy or not temperature or temperature <= 0:
            return int(torch.argmax(x).item())
        k = min(int(top_k or TOP_K), x.numel())
        kth = torch.topk(x, k)[0][-1]
        x = x.masked_fill(x < kth, float("-inf"))
        prob = torch.softmax(x, dim=-1)
        return int(torch.multinomial(prob, 1).item())

    def generate(self, prompt, max_new=MAX_NEW_TOKENS, greedy=True,
                 temperature=0.0, top_k=TOP_K):
        """流式生成，逐个 yield (token_id, 是否结束)。

        收口条件：<eos> 或达到 max_new 或到达 max_position_embeddings。
        <sep> 不停 —— 训练格式里 <sep> 后面还有 <cmd> 段。
        """
        torch = self.torch
        ids = torch.tensor([self.tk.encode(prompt)], dtype=torch.long)
        max_pos = int(self.model.cfg["max_position_embeddings"])
        seen = [int(x) for x in ids[0].tolist()]
        past = None
        past_len = 0
        eos_id = self.tk.eos_id
        with torch.inference_mode():
            logits, past = self._logits(ids, past, past_len)
            for _ in range(max_new):
                if ids.shape[1] >= max_pos:
                    return
                nxt = self._pick(logits, seen, greedy, temperature, top_k)
                seen.append(nxt)
                ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long)], dim=-1)
                if nxt == eos_id:
                    yield nxt, True
                    return
                yield nxt, False
                logits, past = self._logits(ids, past, ids.shape[1] - 1)

    def run(self, prompt, max_new, greedy, temperature, top_k):
        """跑完整一轮，返回 (整段文本, token 数, 毫秒)。"""
        ids = []
        with self.lock:
            for tid, done in self.generate(prompt, max_new, greedy, temperature, top_k):
                if not done:
                    ids.append(tid)
                if tid == self.tk.eos_id:
                    break
        return self.tk.decode(ids, skip_special_tokens=False), len(ids)


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "TCBOpenAI/1.0"

    # --- 基础设施 ---
    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg, typ="invalid_request_error"):
        self._json(code, {"error": {"message": msg, "type": typ, "code": code}})

    def _auth(self):
        """校验 Bearer key；失败时已写好响应，返回 False。"""
        expect = self.server.api_key
        got = (self.headers.get("Authorization") or "").strip()
        if got.lower().startswith("bearer "):
            got = got[7:].strip()
        if not got:
            got = (self.headers.get("x-api-key") or "").strip()
        if not got:
            self._err(401, "缺少 API key：请加请求头 Authorization: Bearer <key>",
                      "authentication_error")
            return False
        if not secrets.compare_digest(got, expect):
            self._err(401, "API key 不正确", "authentication_error")
            return False
        return True

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", "/"):
            self._json(200, {"status": "ok", "model": MODEL_NAME,
                             "uptime_s": round(time.time() - self.server.engine.loaded_at, 1)})
            return
        if path in ("/v1/models", "/models"):
            if not self._auth():
                return
            self._json(200, {"object": "list", "data": [
                {"id": MODEL_NAME, "object": "model", "created": int(self.server.engine.loaded_at),
                 "owned_by": "tacticalyuanyuan"}]})
            return
        self._err(404, "未知路径 " + path, "not_found")

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/v1/chat/completions", "/chat/completions"):
            self._chat()
            return
        if path in ("/v1/completions", "/completions"):
            self._complete()
            return
        self._err(404, "未知路径 " + path, "not_found")

    # --- 参数解析 ---
    @staticmethod
    def _opts(req):
        max_new = int(req.get("max_tokens") or MAX_NEW_TOKENS)
        max_new = max(1, min(max_new, 256))
        temperature = req.get("temperature")
        temperature = TEMP if temperature is None else float(temperature)
        greedy = temperature <= 0
        top_k = int(req.get("top_k") or TOP_K)
        return max_new, greedy, temperature, top_k

    def _read_body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception as ex:
            self._err(400, "请求体不是合法 JSON：" + str(ex))
            return None

    # --- /v1/chat/completions ---
    def _chat(self):
        if not self._auth():
            return
        req = self._read_body()
        if req is None:
            return

        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            self._err(400, "messages 不能为空")
            return
        prompt, hist = build_prompt(messages)
        if prompt is None:
            self._err(400, "messages 里至少要有一条 user 消息")
            return

        max_new, greedy, temperature, top_k = self._opts(req)
        stream = bool(req.get("stream"))
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        engine = self.server.engine

        if stream:
            self._stream_chat(engine, cid, created, prompt, max_new,
                              greedy, temperature, top_k, hist)
            return

        t0 = time.perf_counter()
        text, ntok = engine.run(prompt, max_new, greedy, temperature, top_k)
        ms = (time.perf_counter() - t0) * 1000.0
        reply, intent, slots = parse_cmd(text)
        npt = len(engine.tk.encode(prompt))
        self._json(200, {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_NAME,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": npt, "completion_tokens": ntok,
                      "total_tokens": npt + ntok},
            # 非标准扩展：给需要驱动行为的一方用，不用自己解析标记。
            "tcb": {"reply": reply, "intent": intent, "slots": slots,
                    "history_turns": hist, "elapsed_ms": round(ms, 1),
                    "raw": text},
        })

    def _stream_chat(self, engine, cid, created, prompt, max_new,
                     greedy, temperature, top_k, hist):
        """先跑完整轮，再把自然语言分片吐出去。

        为什么不做逐 token 流式：content 现在只有自然语言，而模型先生成的是
        `回复<sep><cmd>意图 槽位`，逐 token 会把 `<sep>`、`<cmd>` 这些标记漏给客户端。
        等整轮收口再切分，语义上仍然是 SSE 流式，客户端体验一致。
        """
        text, ntok = engine.run(prompt, max_new, greedy, temperature, top_k)
        reply, intent, slots = parse_cmd(text)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self._cors()
        self.end_headers()

        def send(obj):
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n")
                             .encode("utf-8"))
            self.wfile.flush()

        base = {"id": cid, "object": "chat.completion.chunk", "created": created,
                "model": MODEL_NAME}
        send(dict(base, choices=[{"index": 0, "delta": {"role": "assistant"},
                                  "finish_reason": None}]))
        for i in range(0, len(reply), STREAM_CHUNK):
            send(dict(base, choices=[{"index": 0,
                                      "delta": {"content": reply[i:i + STREAM_CHUNK]},
                                      "finish_reason": None}]))
        send(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
                  tcb={"reply": reply, "intent": intent, "slots": slots,
                       "history_turns": hist}))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    # --- /v1/completions（裸提示词，像基座模型那样用） ---
    def _complete(self):
        if not self._auth():
            return
        req = self._read_body()
        if req is None:
            return

        prompt = req.get("prompt")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        prompt = (prompt or "").strip()
        if not prompt:
            self._err(400, "prompt 不能为空")
            return
        if not prompt.startswith("<bos>"):
            prompt = "<bos>" + prompt

        max_new, greedy, temperature, top_k = self._opts(req)
        engine = self.server.engine
        cid = "cmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        t0 = time.perf_counter()
        text, ntok = engine.run(prompt, max_new, greedy, temperature, top_k)
        ms = (time.perf_counter() - t0) * 1000.0
        npt = len(engine.tk.encode(prompt))
        self._json(200, {
            "id": cid, "object": "text_completion", "created": created,
            "model": MODEL_NAME,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": npt, "completion_tokens": ntok,
                      "total_tokens": npt + ntok},
            "tcb": {"elapsed_ms": round(ms, 1)},
        })


def load_key(cli_key):
    """密钥优先级：--key > 环境变量 TCB_API_KEY > .api_key 文件 > 新生成。"""
    if cli_key:
        return cli_key, "命令行 --key"
    env = os.environ.get("TCB_API_KEY")
    if env:
        return env, "环境变量 TCB_API_KEY"
    if os.path.isfile(KEY_FILE):
        with io.open(KEY_FILE, encoding="utf-8") as f:
            k = f.read().strip()
        if k:
            return k, KEY_FILE
    k = "sk-tcb-" + secrets.token_urlsafe(24)
    with io.open(KEY_FILE, "w", encoding="utf-8") as f:
        f.write(k)
    return k, "新生成（已写入 " + KEY_FILE + "）"


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="sft_v16 战术小模型的 OpenAI 兼容接口")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--host", default="127.0.0.1",
                    help="默认只监听 127.0.0.1；要对外提供服务用 0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--key", default="", help="API key；不传则自动生成并落盘 .api_key")
    ap.add_argument("--threads", type=int, default=1, help="torch 线程数，默认 1（对齐线上单核）")
    ap.add_argument("--max-new", type=int, default=MAX_NEW_TOKENS)
    args = ap.parse_args()

    if not os.path.isfile(args.weights):
        print("找不到权重：" + args.weights, file=sys.stderr)
        return 2

    t0 = time.time()
    print("加载 %s ..." % args.weights)
    engine = Engine(args.weights, threads=args.threads)
    print("加载完成 %.1f s ｜ 词表 %d ｜ 线程 %d" % (time.time() - t0, len(engine.tk), args.threads))

    key, src = load_key(args.key)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.engine = engine
    srv.api_key = key
    srv.daemon_threads = True

    print()
    print("=" * 66)
    print("  对话    http://%s:%d/v1/chat/completions" % (args.host, args.port))
    print("  补全    http://%s:%d/v1/completions" % (args.host, args.port))
    print("  模型    %s" % MODEL_NAME)
    print("  密钥    %s" % key)
    print("  来源    %s" % src)
    print("=" * 66)
    print("  测试：curl http://127.0.0.1:%d/v1/chat/completions \\" % args.port)
    print("          -H \"Authorization: Bearer %s\" \\" % key)
    print("          -H \"Content-Type: application/json\" \\")
    print("          -d \"{\\\"messages\\\":[{\\\"role\\\":\\\"user\\\","
          "\\\"content\\\":\\\"东北那边几个人\\\"}]}\"")
    print()
    print("  Ctrl+C 停止")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
