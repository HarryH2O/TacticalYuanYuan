# -*- coding: utf-8 -*-
"""bench_rss.py —— 从外部采样 JVM 进程的 Working Set，量出「推理内存占用」这条红线。

为什么要单独一个脚本：
  Java 自己报的 `Runtime.totalMemory()` 只是堆，不含 Metaspace / 代码缓存 / 线程栈 /
  直接内存。玩家机器上看到的是任务管理器里的 RSS，所以必须从**外部**读
  `psapi.GetProcessMemoryInfo`，而且要边跑边采样（峰值只在生成过程中出现）。

为什么必须用真实 JDK 的 java.exe：
  PATH 上的 `java` 是 Oracle javapath 的转发 shim，采样它只能读到 ~7 MB
  （真正的 JVM 是它的子进程）。

用法：
    python bench/bench_rss.py
    python bench/bench_rss.py --weights out/sft_v16_int8.tcbw

前提：先 `bash java/build.sh`。
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JAVA_DIR = ROOT / "java"

# 编译产物在 java/out/classes（见 java/build.sh）
CP = str(JAVA_DIR / "out" / "classes")

def _find_java() -> str:
    """定位真实 JDK 的 java 可执行文件。

    顺序：环境变量 JAVA > JAVA_HOME > 常见安装目录 > PATH 上的 java。
    不用 PATH 作首选：Oracle 的 javapath 是转发 shim，采样它只能读到 ~7 MB，
    且可能不带 jdk.incubator.vector。
    """
    import glob as _glob
    env = os.environ.get("JAVA")
    if env and os.path.isfile(env):
        return env
    home = os.environ.get("JAVA_HOME")
    cands = []
    if home:
        cands.append(os.path.join(home, "bin", "java.exe" if os.name == "nt" else "java"))
    if os.name == "nt":
        for pat in (r"C:\Program Files\Java\jdk-*", r"C:\Program Files\Java\latest",
                    r"C:\Program Files\Eclipse Adoptium\jdk-*"):
            cands.extend(_glob.glob(os.path.join(pat, "bin", "java.exe")))
    else:
        cands.extend(_glob.glob("/usr/lib/jvm/*/bin/java"))
    for c in cands:
        if os.path.isfile(c):
            return c
    return shutil.which("java") or "java"


MAIN = "com.Harry_H2O.tacticalyuanyuan.llm.SelfTest"

# 找不到时依次尝试这些真实 JDK；PATH 上的 java 一律不用（见文件头）。
JAVA_CANDIDATES = []  # 由 _find_java() 探测；这里留空表示「自动」

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_psapi = ctypes.WinDLL("psapi", use_last_error=True)


def rss_mb(pid: int) -> int:
    h = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return 0
    try:
        c = PROCESS_MEMORY_COUNTERS()
        c.cb = ctypes.sizeof(c)
        if not _psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return 0
        return c.WorkingSetSize // (1024 * 1024)
    finally:
        _k32.CloseHandle(h)


def find_java() -> str:
    for p in JAVA_CANDIDATES:
        if os.path.isfile(p):
            return p
    found = _find_java()
    if found and os.path.isfile(found):
        return found
    sys.exit("找不到 java：请安装 JDK 17+，或设 JAVA_HOME / JAVA 指向它")


def run(java: str, weights: Path, vocab: Path, label: str, jvm_args: list) -> dict:
    # JVM 默认按系统代码页输出，中文会是 GBK；不指定的话下面解析「生成后 N MB」的
    # 正则永远匹配不到，堆占用会显示成 ?。
    cmd = [java, "-Dfile.encoding=UTF-8", "-Dstdout.encoding=UTF-8",
           *jvm_args, "-cp", CP, MAIN, str(weights), str(vocab)]
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    peak = 0
    while p.poll() is None:
        peak = max(peak, rss_mb(p.pid))
        time.sleep(0.01)
    out = p.stdout.read() if p.stdout else ""
    ms = re.search(r"([\d.]+) ms/token", out)
    heap = re.search(r"生成后 (\d+) MB", out)
    verdict = "PASS" if "PASS" in out else ("FAIL" if "FAIL" in out else "?")
    row = {
        "label": label,
        "verdict": verdict,
        "rss_mb": peak,
        "heap_mb": int(heap.group(1)) if heap else None,
        "ms_per_token": float(ms.group(1)) if ms else None,
    }
    print("  %-22s %s  峰值RSS=%3d MB  堆=%3s MB  %s ms/token"
          % (label, verdict, row["rss_mb"],
             row["heap_mb"] if row["heap_mb"] is not None else "?",
             row["ms_per_token"] if row["ms_per_token"] is not None else "?"))
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="从外部采样 JVM 推理进程的 RSS")
    ap.add_argument("--weights", default=str(ROOT / "out" / "sft_v16_int8.tcbw"))
    ap.add_argument("--vocab", default=str(ROOT / "out" / "vocab.json"))
    args = ap.parse_args()

    weights, vocab = Path(args.weights), Path(args.vocab)
    for p in (weights, vocab):
        if not p.is_file():
            sys.exit("找不到 %s" % p)

    java = find_java()
    print("java   : %s" % java)
    print("weights: %s (%.1f MB)" % (weights, weights.stat().st_size / 2 ** 20))
    print("结论红线：单核毫秒级 + 推理内存 ≤ 300 MB\n")

    # 第一组不传参考 logits，只量内存与延迟（数值对齐由 SelfTest 单独跑）。
    cases = [
        ("默认堆 + SIMD", ["--add-modules", "jdk.incubator.vector"]),
        ("-Xmx256m + SIMD", ["--add-modules", "jdk.incubator.vector", "-Xmx256m"]),
        ("-Xmx96m + SIMD", ["--add-modules", "jdk.incubator.vector", "-Xmx96m"]),
        ("-Xmx64m + SIMD", ["--add-modules", "jdk.incubator.vector", "-Xmx64m"]),
        ("-Xmx96m 标量兜底", ["-Xmx96m"]),
    ]
    rows = [run(java, weights, vocab, label, jvm) for label, jvm in cases]

    print()
    over = [r for r in rows if r["rss_mb"] > 300]
    if over:
        print("超 300 MB 红线：%s" % ", ".join("%s(%d MB)" % (r["label"], r["rss_mb"]) for r in over))
    else:
        print("全部组合都在 300 MB 以内。")
    best = min(rows, key=lambda r: r["rss_mb"])
    print("最省内存：%s -> %d MB；延迟 %s ms/token"
          % (best["label"], best["rss_mb"],
             best["ms_per_token"] if best["ms_per_token"] is not None else "?"))
    print("\n提示：默认堆会按物理内存 1/4 预分配，实测会破 300 MB。"
          "线上务必显式 `-Xmx96m`（或 128m），并保留 `--add-modules jdk.incubator.vector`。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
