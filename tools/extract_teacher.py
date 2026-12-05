"""从子智能体会话记录里把教师的原始 JSONL 输出抽出来。

子智能体的最终回复只在内核通知里截断显示，完整文本在
`~/.dsh/sessions/<会话目录>/<session>/session.v4.jsonl.zstd`。
本脚本解压后取最后一条 assistant 文本，按行过滤出合法 JSON，落盘到 corpus/raw/。

用法：
    python tools/extract_teacher.py <session-id> <out.jsonl> [...]
"""
import json
import re
import sys
import zlib
from pathlib import Path

import zstandard

ROOT = Path.home() / ".dsh" / "sessions" / "<会话目录>"
KEYS = ("user", "reply", "intent", "slots")


def read_lines(session_id: str):
    p = ROOT / session_id / "session.v4.jsonl.zstd"
    if not p.exists():
        raise SystemExit(f"找不到会话文件: {p}")
    raw = zstandard.ZstdDecompressor().stream_reader(open(p, "rb")).read()
    for ln in raw.decode("utf-8", "replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            yield json.loads(ln)
        except json.JSONDecodeError:
            continue


def assistant_texts(records):
    """按出现顺序产出所有 assistant 文本块。

    会话文件是事件流：`{"type":"assistant/message","data":{"message":{...}}}`。
    """
    for rec in records:
        if rec.get("type") != "assistant/message":
            continue
        msg = (rec.get("data") or {}).get("message") or {}
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("text", "output_text"):
                    yield part.get("text") or ""


def extract_jsonl(text: str):
    """从自由文本里抓出所有形如 {...} 的单行 JSON 对象。"""
    out = []
    for ln in text.splitlines():
        s = ln.strip().rstrip(",")
        if not (s.startswith("{") and s.endswith("}")):
            continue
        try:
            o = json.loads(s)
        except json.JSONDecodeError:
            continue
        if all(k in o for k in KEYS) and isinstance(o.get("slots"), list):
            out.append(o)
    return out


def main(argv):
    if len(argv) < 3 or len(argv) % 2 != 1:
        raise SystemExit(__doc__)
    pairs = list(zip(argv[1::2], argv[2::2]))
    for session_id, out_path in pairs:
        recs = list(read_lines(session_id))
        texts = list(assistant_texts(recs))
        best, best_rows = "", []
        for t in texts:
            rows = extract_jsonl(t)
            if len(rows) > len(best_rows):
                best, best_rows = t, rows
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as f:
            for o in best_rows:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        uniq_user = len({o["user"] for o in best_rows})
        uniq_reply = len({o["reply"] for o in best_rows})
        print(f"{session_id[:8]} -> {dest.name}: {len(best_rows)} 行, "
              f"独立user={uniq_user}, 独立reply={uniq_reply}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
