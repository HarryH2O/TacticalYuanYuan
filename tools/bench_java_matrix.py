"""Java 内核性能矩阵：SIMD/标量 × int8 原生/加载期反量化。

用 JDK 17 跑，java/out/classes 是 `--release 17` 编出的字节码。
"""
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JAVA = os.environ.get("JAVA") or (
    os.path.join(os.environ["JAVA_HOME"], "bin", "java.exe")
    if os.environ.get("JAVA_HOME") else "java"
)
CP = str(ROOT / "java" / "out" / "classes")
MAIN = "com.Harry_H2O.tacticalyuanyuan.llm.SelfTest"
W = str(ROOT / "out" / "sft_v16_int8.tcbw")
REFBIN = str(ROOT / "out" / "ref_logits.bin")
REFJSON = str(ROOT / "out" / "ref_logits.json")

CASES = [
    ("SIMD + int8", ["--add-modules", "jdk.incubator.vector", "-Xmx96m"]),
    ("scalar + int8", ["-Xmx96m"]),
    ("scalar + dequant", ["-Xmx96m", "-Dtcb.llm.dequant=true"]),
    ("SIMD + dequant", ["--add-modules", "jdk.incubator.vector", "-Xmx96m",
                        "-Dtcb.llm.dequant=true"]),
]


def main():
    for name, args in CASES:
        p = subprocess.run([JAVA, *args, "-cp", CP, MAIN, W, REFBIN, REFJSON],
                           capture_output=True, text=True, errors="replace", timeout=900)
        out = p.stdout + p.stderr
        ms = re.findall(r"([\d.]+)\s*ms/token", out)
        heap = re.findall(r"生成后\s*(\d+)\s*MB", out)
        ok = "PASS" if "PASS" in out else "FAIL"
        print("%-18s %s  ms/token=%-8s heap=%s MB" % (
            name, ok, ms[0] if ms else "?", heap[0] if heap else "?"))
        if ok == "FAIL":
            tail = [ln for ln in out.splitlines() if ln.strip()][-4:]
            for ln in tail:
                print("    " + ln)


if __name__ == "__main__":
    main()
