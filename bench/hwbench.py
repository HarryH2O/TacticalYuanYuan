# -*- coding: utf-8 -*-
"""hwbench.py —— 自动识别运行环境的 CPU / 集成显卡 / 独立显卡，分别测「效果 + TPS」。

为什么需要这个脚本
------------------
这个项目的硬指标是「单核 CPU 毫秒级 + 推理内存 ≤300MB」，但部署环境千差万别：
有的玩家只有核显，有的有独显，有的用 Java 内核跑，有的用 exe（纯 C）跑。
「在当前环境下到底能不能跑、跑多快、答得对不对」必须在**同一份题面**上量，
否则不同机器之间的数字没有可比性。

测什么
------
1. **设备枚举**：CPU 逻辑核数 / 物理核数、内存总量；torch 能看到的每个 CUDA(HIP) 设备，
   逐个做一次「能不能真正算一个 matmul」的探针 —— 只测到 `torch.zeros` 成功是不够的，
   本项目实测核显（gfx1036）分配成功但任何 kernel 都抛 `invalid kernel file`。
2. **TPS**：同一段 prompt、同一份权重、贪心解码，量 `ms/token` 与 `tok/s`。
3. **效果**：同一批题面跑贪心解码，比对意图标签，算意图准确率 —— 换了后端如果答错，
   TPS 再高也没意义。
4. **一致性**：各后端生成 token 序列是否与 CPU 参照逐位相同（量化/后端差异的护栏）。

用法
----
    python bench/hwbench.py                    # 全部设备
    python bench/hwbench.py --devices cpu      # 只测 CPU
    python bench/hwbench.py --skip-igpu        # 跳过核显
    python bench/hwbench.py --out out/report/hwbench.json

产物
----
    out/report/hwbench.json   机器可读结果（report.py 直接消费）
    out/report/hwbench.txt    人读摘要

注意：本脚本只用 PyTorch 侧模型做「设备能力」对比；线上真正跑的 Java 内核
（`bench_rss.py` / `ChatBenchmark`）另算，两者的 ms/token 不可直接比 ——
PyTorch 带框架开销，Java 是手写 forward。
"""
import argparse
import io
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MINI = ROOT / "MiniYuanYuan"

sys.path.insert(0, str(MINI))
sys.path.insert(0, str(MINI / "tools"))
sys.path.insert(0, str(MINI / "moxing"))

CONFIG = MINI / "configs" / "m12l_d384_stdgqa_kv2_bicrossgate1152_share2_w1088.json"
VOCAB = MINI / "corpus" / "vocab_v2.json"
DEFAULT_WEIGHTS = ROOT / "runs" / "sft_v16" / "chosen_ep8.pt"
# 零重叠留出集：48 条 / 24 意图，与训练语料 user 文本交集 0。
# 旧的 holdout_v3_clean.jsonl 77/77 全部命中训练集，只能当回归测试。
HOLDOUT = ROOT / "eval" / "holdout_v17.jsonl"
OUT_DIR = ROOT / "out" / "report"

# 与 eval_intent_acc.py 完全一致的生成参数，保证数字可比。
GEN_KW = dict(
    max_new_tokens=48, temperature=0.0, top_p=1.0, top_k=0,
    do_sample=False, repetition_penalty=1.1, no_repeat_ngram_size=3,
)

# TPS 用的固定 prompt：与 ProbeEval / dump_ref_logits 同源，便于横向对照。
TPS_PROMPT = "<bos><user>东北那边几个人<sep><assistant>"
TPS_REPEAT = 3
TPS_TOKENS = 24


# --------------------------------------------------------------------------- #
# 设备枚举
# --------------------------------------------------------------------------- #
def cpu_info() -> dict:
    """逻辑核 / 物理核 / 内存总量。只用标准库，避免依赖 psutil。"""
    info = {
        "logical_cores": os.cpu_count(),
        "physical_cores": None,
        "total_mem_gb": None,
        "machine": platform.machine(),
        "processor": platform.processor(),
        # platform.processor() 在 Windows 上只给 "AMD64 Family 26 Model 68
        # Stepping 0" —— 没有型号名，读者无法判断是几代什么 CPU。单独取一次
        # Win32_Processor.Name（wmic 在新系统上可能已被移除，失败就算了）。
        "model": None,
    }
    try:
        if os.name == "nt":
            out = subprocess.run(
                ["wmic", "cpu", "get", "Name", "/value"],
                capture_output=True, text=True, timeout=10,
            ).stdout
            for line in out.splitlines():
                if line.startswith("Name=") and line.split("=", 1)[1].strip():
                    info["model"] = line.split("=", 1)[1].strip()
                    break
        else:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        info["model"] = line.split(":", 1)[1].strip()
                        break
    except Exception:
        pass
    # 物理核：Windows 走 wmic，Linux 走 lscpu
    try:
        if os.name == "nt":
            out = subprocess.run(
                ["wmic", "cpu", "get", "NumberOfCores", "/value"],
                capture_output=True, text=True, timeout=10,
            ).stdout
            vals = [int(l.split("=")[1]) for l in out.splitlines()
                    if l.startswith("NumberOfCores=") and l.split("=")[1].strip()]
            if vals:
                info["physical_cores"] = sum(vals)
        else:
            out = subprocess.run(["lscpu"], capture_output=True, text=True,
                                 timeout=10).stdout
            for line in out.splitlines():
                if line.startswith("CPU(s):"):
                    info["physical_cores"] = int(line.split(":")[1].strip())
                    break
    except Exception:
        pass

    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            info["total_mem_gb"] = round(m.ullTotalPhys / 2 ** 30, 1)
        else:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        info["total_mem_gb"] = round(
                            int(line.split()[1]) / 2 ** 20, 1)
                        break
    except Exception:
        pass
    return info


def enumerate_devices() -> list:
    """返回 [{kind, index, name, backend, usable, reason}]。

    kind ∈ {cpu, igpu, dgpu}。核显/独显按显存 + 名称启发式判断：
    torch 不告诉我们哪块是核显，只能看名字里有没有 "Graphics"（无具体型号）
    以及显存是否与系统内存共享（≥ 系统内存一半基本就是共享显存 = 核显）。
    """
    import torch

    # 名字优先用真实型号（AMD Ryzen 7 9700X ...），platform.processor() 只是
    # "AMD64 Family 26 Model 68 Stepping 0"，截到 32 字符后完全看不出是什么 CPU。
    _ci = cpu_info()
    devs = [{"kind": "cpu", "index": -1,
             "name": _ci.get("model") or platform.processor() or "CPU",
             "backend": "torch-cpu", "usable": True, "reason": ""}]

    if not torch.cuda.is_available():
        return devs

    total_ram = cpu_info().get("total_mem_gb") or 0
    for i in range(torch.cuda.device_count()):
        try:
            name = torch.cuda.get_device_name(i)
            props = torch.cuda.get_device_properties(i)
            vram_gb = round(props.total_memory / 2 ** 30, 1)
            sm = getattr(props, "multi_processor_count", None)
            arch = getattr(props, "gcnArchName", "") or ""
        except Exception as e:
            devs.append({"kind": "dgpu", "index": i, "name": "?",
                         "backend": "?", "usable": False,
                         "reason": "枚举失败: %s" % e})
            continue

        # 判定核显：名字里只有 "Graphics" 没有具体型号，或显存 ≈ 系统内存（共享）
        looks_igpu = ("Graphics" in name and not any(
            k in name for k in ("RX", "RTX", "GTX", "Arc", "Vega", "Radeon Pro")))
        shared_vram = total_ram and vram_gb >= total_ram * 0.5
        kind = "igpu" if (looks_igpu or shared_vram) else "dgpu"

        devs.append({
            "kind": kind, "index": i, "name": name,
            "backend": "torch-%s" % ("rocm" if torch.version.hip else "cuda"),
            "vram_gb": vram_gb, "sm": sm, "arch": arch,
            "usable": True, "reason": "",
        })
    return devs


def probe_device(dev_index: int) -> tuple:
    """真正跑一次 matmul + softmax，确认后端能算。

    只做 `torch.zeros` 是不够的：本项目实测核显（gfx1036）分配成功，
    但 add/matmul/softmax 全抛 `CUDA error: invalid kernel file`。
    必须在真实 kernel 上探，否则会把「能分配」误报成「能用」。

    @return (ok, reason)
    """
    import torch
    if dev_index < 0:
        return True, ""
    d = torch.device("cuda:%d" % dev_index)
    try:
        with torch.no_grad():
            a = torch.randn(128, 128, device=d)
            b = torch.randn(128, 128, device=d)
            c = a @ b
            s = torch.softmax(c, dim=-1)
            v = float(s.sum().item())
        if abs(v - 128.0) > 1.0:
            return False, "softmax 归一化异常 sum=%.3f" % v
        return True, ""
    except Exception as e:
        msg = str(e).splitlines()[0] if str(e) else type(e).__name__
        return False, msg[:200]


# --------------------------------------------------------------------------- #
# 模型加载与测量
# --------------------------------------------------------------------------- #
def load_model(weights: Path, threads: int = 1):
    import torch
    from model_p4 import LMP4, cfg_p4
    from tokenizer import Tokenizer

    torch.set_num_threads(threads)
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
    ck = torch.load(str(weights), map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state)
    model.eval()
    return model, Tokenizer(vd)


def parse_cmd(text: str):
    """与 eval_intent_acc.parse_cmd 同口径（<sep> 当空白切）。"""
    text = text.replace("<space>", " ").replace("<newline>", " ")
    if "<cmd>" not in text:
        return text.replace("<sep>", "").strip(), None, []
    head, tail = text.split("<cmd>", 1)
    tail = tail.split("<eos>")[0]
    tail = tail.replace("<sep>", " ")
    parts = tail.split()
    if not parts:
        return head.replace("<sep>", "").strip(), None, []
    return head.replace("<sep>", "").strip(), parts[0], parts[1:]


def gen_one(model, tk, prompt: str, device):
    import torch
    ids = torch.tensor([tk.encode(prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        r = model.generate(
            ids, eos_token_id=[tk.eos_id],
            context_len=ids.shape[1], **GEN_KW)
    return [int(x) for x in r["new_tokens"]]


def bench_device(model, tk, dev: dict, cases: list, ref_tokens: dict) -> dict:
    """在指定设备上量 TPS + 意图准确率 + 与 CPU 参照的 token 一致性。"""
    import torch

    idx = dev["index"]
    d = torch.device("cpu") if idx < 0 else torch.device("cuda:%d" % idx)
    row = dict(dev)
    row.update({"ms_per_token": None, "tok_per_s": None,
                "intent_acc": None, "intent_ok": 0, "intent_total": 0,
                "token_match": None, "token_match_n": 0, "tokens": 0,
                "error": ""})

    try:
        m = model.to(d)

        # ---- 预热：第一轮含 CUDA context 初始化 / 权重上显存，不计时 ----
        gen_one(m, tk, TPS_PROMPT, d)
        if idx >= 0:
            torch.cuda.synchronize()

        # ---- TPS ----
        t0 = time.perf_counter()
        n_tok = 0
        for _ in range(TPS_REPEAT):
            ids = gen_one(m, tk, TPS_PROMPT, d)
            n_tok += len(ids)
        if idx >= 0:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        row["tokens"] = n_tok
        row["ms_per_token"] = round(dt * 1000.0 / max(1, n_tok), 2)
        row["tok_per_s"] = round(n_tok / dt, 1) if dt > 0 else None

        # ---- 效果 + 一致性 ----
        ok = 0
        same = 0
        for c in cases:
            prompt = "<bos><user>" + c["prompt"] + "<sep><assistant>"
            ids = gen_one(m, tk, prompt, d)
            out = tk.decode(ids, skip_special_tokens=False).split("<eos>")[0]
            _, intent, _ = parse_cmd(out)
            if intent == c["expect_intent"]:
                ok += 1
            ref = ref_tokens.get(c["id"])
            if ref is not None:
                row["token_match_n"] += 1
                if ref == ids:
                    same += 1
        row["intent_ok"] = ok
        row["intent_total"] = len(cases)
        row["intent_acc"] = round(100.0 * ok / max(1, len(cases)), 1)
        if row["token_match_n"]:
            row["token_match"] = "%d/%d" % (same, row["token_match_n"])

        m.cpu()
        if idx >= 0:
            torch.cuda.empty_cache()
    except Exception as e:
        row["error"] = "%s: %s" % (type(e).__name__,
                                   (str(e).splitlines() or [""])[0][:200])
        traceback.print_exc(limit=2)

    return row


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="CPU / 核显 / 独显 推理基准")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--holdout", default=str(HOLDOUT))
    ap.add_argument("--devices", default="all",
                    help="all | cpu | 0,1 …（CUDA 设备号）")
    ap.add_argument("--skip-igpu", action="store_true", help="跳过核显")
    ap.add_argument("--limit", type=int, default=0,
                    help="效果评测只跑前 N 条（0=全部）")
    ap.add_argument("--threads", type=int, default=1, help="CPU 线程数")
    ap.add_argument("--out", default=str(OUT_DIR / "hwbench.json"))
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        sys.exit("找不到权重 %s" % weights)

    import torch

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cpu = cpu_info()
    print("=" * 74)
    print("机器：%s / %s" % (platform.node(), platform.system()))
    print("CPU：逻辑 %s 核 ｜ 物理 %s 核 ｜ 内存 %s GB" % (
        cpu["logical_cores"], cpu["physical_cores"], cpu["total_mem_gb"]))
    print("型号：%s ｜ %s" % (cpu.get("model") or "-", cpu["processor"] or "-"))
    print("torch %s ｜ cuda(HIP) %s ｜ 可见设备 %s" % (
        torch.__version__, torch.version.hip or torch.version.cuda,
        torch.cuda.device_count() if torch.cuda.is_available() else 0))
    print("权重：%s" % weights)
    print("=" * 74)

    # ---- 枚举 + 探针 ----
    devs = enumerate_devices()
    print("\n---- 设备探测 ----")
    for d in devs:
        if d["kind"] == "cpu":
            print("  cpu        %-32s 可用" % d["name"][:32])
            continue
        ok, why = probe_device(d["index"])
        d["usable"] = ok
        d["reason"] = why
        tag = "可用" if ok else "不可用"
        extra = "" if ok else "  原因: %s" % why
        print("  %-4s #%-2d %-32s %s%s%s" % (
            d["kind"], d["index"], d["name"][:32], tag,
            ("  %s GB" % d.get("vram_gb")) if d.get("vram_gb") else "", extra))

    # ---- 过滤 ----
    sel = args.devices.strip().lower()
    if sel != "all":
        want = {s.strip() for s in sel.split(",")}
        keep = []
        for d in devs:
            if d["kind"] == "cpu" and "cpu" in want:
                keep.append(d)
            elif d["index"] >= 0 and str(d["index"]) in want:
                keep.append(d)
        devs = keep
    if args.skip_igpu:
        devs = [d for d in devs if d["kind"] != "igpu"]

    usable = [d for d in devs if d["usable"]]
    skipped = [d for d in devs if not d["usable"]]

    # ---- 题面 ----
    cases = []
    with io.open(args.holdout, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    if args.limit:
        cases = cases[: args.limit]
    print("\n效果题面 %d 条 <- %s" % (len(cases), Path(args.holdout).name))

    # ---- 逐设备 ----
    model, tk = load_model(weights, args.threads)
    rows = []
    ref_tokens = {}

    print("\n---- 逐设备测量 ----")
    print("  %-6s %-30s %10s %9s %9s %9s" % (
        "设备", "名称", "ms/token", "tok/s", "意图", "一致性"))
    for d in usable:
        row = bench_device(model, tk, d, cases, ref_tokens)
        # CPU 结果同时作为其它设备的一致性参照
        if d["kind"] == "cpu" and not ref_tokens:
            for c in cases:
                prompt = "<bos><user>" + c["prompt"] + "<sep><assistant>"
                ref_tokens[c["id"]] = gen_one(model, tk, prompt,
                                              torch.device("cpu"))
            row["token_match"] = "参照"
        rows.append(row)
        print("  %-6s %-30s %10s %9s %9s %9s" % (
            d["kind"] + ("#%d" % d["index"] if d["index"] >= 0 else ""),
            d["name"][:30],
            row["ms_per_token"] if row["ms_per_token"] is not None else "-",
            row["tok_per_s"] if row["tok_per_s"] is not None else "-",
            ("%d/%d" % (row["intent_ok"], row["intent_total"]))
            if row["intent_total"] else "-",
            row["token_match"] or "-"))
        if row["error"]:
            print("        !! %s" % row["error"])

    for d in skipped:
        rows.append(dict(d, ms_per_token=None, tok_per_s=None,
                         intent_acc=None, intent_ok=0, intent_total=0,
                         token_match=None, error=d.get("reason", "")))

    # ---- 落盘 ----
    result = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
        "weights": str(weights),
        "weights_mb": round(weights.stat().st_size / 2 ** 20, 1),
        "holdout": str(args.holdout),
        "cases": len(cases),
        "threads": args.threads,
        "gen_kw": {k: v for k, v in GEN_KW.items()},
        "cpu": cpu,
        "devices": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("\n写入 %s" % out)

    # ---- 摘要 ----
    txt = out.with_suffix(".txt")
    lines = ["hwbench 摘要  %s" % result["generated_at"],
             "CPU 逻辑 %s 核 / 物理 %s 核 / 内存 %s GB" % (
                 cpu["logical_cores"], cpu["physical_cores"],
                 cpu["total_mem_gb"]), ""]
    for r in rows:
        if r.get("ms_per_token") is None:
            lines.append("%-8s %-30s 跳过（%s）" % (
                r["kind"], r["name"][:30], r.get("error") or "-"))
        else:
            lines.append("%-8s %-30s %8.2f ms/token %7.1f tok/s  意图 %d/%d  一致 %s" % (
                r["kind"], r["name"][:30], r["ms_per_token"], r["tok_per_s"],
                r["intent_ok"], r["intent_total"], r["token_match"] or "-"))
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("写入 %s" % txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
