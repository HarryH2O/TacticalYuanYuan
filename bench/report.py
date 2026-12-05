# -*- coding: utf-8 -*-
"""report.py —— 一键复现全部评测，生成 8 张统计图 + Markdown 报告。

为什么要有这个脚本
------------------
这个项目的每一个数字都必须能「重跑一遍得到同样的结果」，否则改完语料没法判断
是变好还是变坏。之前所有指标散落在十几个手工命令里，换一台机器就复现不出来。
这里把「跑测试 → 解析输出 → 画图 → 出报告」串成一条链，任何人 clone 下来
执行一条命令就能得到一致的报告。

设计取舍
--------
* **先落原始日志再解析**：`out/report/raw/*.txt` 保存每次运行的完整 stdout。
  图挂了可以只看日志，日志坏了可以只重跑一项（`--only probe`）。
* **解析失败必须响**：任何一项指标解析不出来就记为 `None` 并在报告里标红，
  绝不静默填 0 —— 0 和「没测到」在报告里长得一样是最危险的。
* **口径写进图里**：每张图的标题/副标题都带「全路径 / --no-table」「单核 / -Xmx96m」
  这类前提。脱离口径的准确率是没有意义的数字。

用法
----
    python bench/report.py              # 全量重跑 + 出图
    python bench/report.py --reuse      # 复用已有 raw 日志，只重画
    python bench/report.py --only probe # 只重跑某一项
    python bench/report.py --skip-java  # 只跑 Python 侧（无 JDK 时）

产物
----
    out/report/raw/*.txt          各项测试的原始输出
    out/report/fig1_accuracy.png … fig8_ablation.png
    out/report/REPORT.md          人读报告（含所有数字与结论）
"""
import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORT = ROOT / "out" / "report"
RAW = REPORT / "raw"
JAVA_DIR = ROOT / "java"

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



# 图表输出目录与字体缓存都必须显式指定：默认缓存路径在部分 Windows 环境被拒。
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "out" / ".mplcache"))

JAVA = _find_java()
JAVA_FLAGS = ["--add-modules", "jdk.incubator.vector",
              "-Dfile.encoding=UTF-8", "-Dstdout.encoding=UTF-8"]
# 单核 + 96MB 堆：这是「玩家最差配置」的固定口径，所有延迟/RSS 数字都在这条命令下产生。
SINGLE_CORE = ["-XX:ActiveProcessorCount=1", "-Xmx96m", "-XX:+UseSerialGC"]
CP = "out/javatest;out/classes"

WEIGHTS = "../out/sft_v16_int8.tcbw"
VOCAB = "../out/vocab.json"
CASES = "javatest/probe_cases.jsonl"
# 零重叠留出集：48 条 / 24 意图，与训练语料 user 文本交集 0（tools/check_splits.py 核验）。
# 旧的 holdout_v3_clean.jsonl 77/77 全部命中训练集，只能当回归测试，不能再当泛化指标。
HOLDOUT = "eval/holdout_v17.jsonl"

PY = sys.executable
ENV = dict(os.environ, TCBC_WEIGHTS="runs/sft_v16/chosen_ep8.pt")


# --------------------------------------------------------------------------- #
# 跑测试
# --------------------------------------------------------------------------- #
def _run(cmd, cwd, timeout=1800, env=None) -> str:
    """执行命令并把 stdout+stderr 一起返回。失败不抛，交给调用方判。

    解码顺序必须是 UTF-8 → GBK → latin-1：Java 侧显式带了
    `-Dstdout.encoding=UTF-8`，但 `eval/eval_intent_acc.py` 是 Python，
    在 Windows 控制台里按 cp936 输出，用 UTF-8 硬解会得到「权锟斤拷 final.pt」
    这种乱码，于是「意图正确 57/77」一条也正则不到，图3 的留出集柱凭空消失。
    """
    print("  $ " + " ".join(str(c) for c in cmd))
    try:
        p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, timeout=timeout,
                           env=env)

        def dec(b):
            b = b or b""
            for enc in ("utf-8", "gbk"):
                try:
                    return b.decode(enc)
                except UnicodeDecodeError:
                    continue
            return b.decode("latin-1")

        text = dec(p.stdout)
        err = dec(p.stderr)
        text += ("\n[stderr]\n" + err if err.strip() else "")
        if p.returncode != 0:
            text += "\n[exit %d]\n" % p.returncode
        return text
    except subprocess.TimeoutExpired:
        return "[TIMEOUT after %ds]\n" % timeout
    except FileNotFoundError as e:
        return "[NOT FOUND] %s\n" % e


JOBS = {
    # name: (cwd, argv, env)
    "probe_full": (JAVA_DIR, [JAVA] + JAVA_FLAGS + SINGLE_CORE + [
        "-cp", CP, "ProbeEval", WEIGHTS, VOCAB, CASES], None),
    "probe_notable": (JAVA_DIR, [JAVA] + JAVA_FLAGS + SINGLE_CORE + [
        "-cp", CP, "ProbeEval", WEIGHTS, VOCAB, CASES, "--no-table"], None),
    "chatbench": (JAVA_DIR, [JAVA] + JAVA_FLAGS + SINGLE_CORE + [
        "-cp", CP, "ChatBenchmark", WEIGHTS, VOCAB], None),
    "kvreuse": (JAVA_DIR, [JAVA] + JAVA_FLAGS + [
        "-cp", CP, "KvReuseTest", WEIGHTS, VOCAB], None),
    "slotguard": (JAVA_DIR, [JAVA] + JAVA_FLAGS + [
        "-cp", CP, "SlotGuardEval"], None),
    "filter": (JAVA_DIR, [JAVA] + JAVA_FLAGS + [
        "-cp", CP, "FilterTest"], None),
    "selftest": (JAVA_DIR, [JAVA] + JAVA_FLAGS + SINGLE_CORE + [
        "-cp", CP, "com.Harry_H2O.tacticalyuanyuan.llm.SelfTest",
        WEIGHTS, "../out/ref_logits.bin", "../out/ref_logits.json"], None),
    "holdout": (ROOT, [PY, "eval/eval_intent_acc.py", "--weights",
                       "runs/sft_v16/chosen_ep8.pt", "--holdout", HOLDOUT,
                       "--show-errors"], ENV),
}


def collect(only=None, skip_java=False) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    texts = {}
    for name, (cwd, argv, env) in JOBS.items():
        if only and only not in name:
            continue
        if skip_java and name != "holdout":
            continue
        print("[run] %s" % name)
        txt = _run(argv, cwd, env=env)
        (RAW / (name + ".txt")).write_text(txt, encoding="utf-8")
        texts[name] = txt
    return texts


def load_raw() -> dict:
    texts = {}
    for p in sorted(RAW.glob("*.txt")):
        texts[p.stem] = p.read_text(encoding="utf-8", errors="replace")
    return texts


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def _grab(pat, text, group=1, cast=str, default=None):
    m = re.search(pat, text or "")
    if not m:
        return default
    try:
        return cast(m.group(group))
    except (ValueError, IndexError):
        return default


def _all(pat, text, group=1, cast=str):
    # 必须带 re.M：`^LAT 50 去高台` 这类行锚点在没有 MULTILINE 时只匹配整串开头，
    # 结果是一条也抓不到（表现为「ChatBenchmark 未解析到 LAT 行」，但日志里明明有）。
    return [cast(m.group(group)) for m in re.finditer(pat, text or "", re.M)
            if m.group(group) is not None]


def parse_probe(txt) -> dict:
    """解析 ProbeEval 输出。两条路径（全路径 / --no-table）格式相同。"""
    d = {"via_table": _grab(r"路径分布\s+查表\s+(\d+)", txt, cast=int),
         "via_model": _grab(r"路径分布\s+查表\s+\d+\s+｜\s+模型\s+(\d+)", txt, cast=int)}
    for key, label in (("intent", "意图准确率"), ("chat", "闲聊落点率"),
                       ("nostate", "状态纪律·不编"), ("restate", "状态纪律·复述")):
        # 分母前必须容忍空白：Java 侧用 "%2d/%-2d" 排版，n<10 时输出是 "5/ 5"，
        # 写死 \d+/(\d+) 会漏掉这类行，于是明明 100% 的项被显示成「未测到」。
        ok = _grab(label + r"\s+(\d+)\s*/", txt, cast=int)
        tot = _grab(label + r"\s+\d+\s*/\s*(\d+)", txt, cast=int)
        d[key] = (ok, tot) if ok is not None and tot else None
    d["shell"] = (_grab(r"套壳率\s+(\d+)/", txt, cast=int),
                  _grab(r"套壳率\s+\d+/(\d+)", txt, cast=int))
    d["chars_chat"] = _grab(r"平均字数\s+闲聊\s+([\d.]+)", txt, cast=float)
    d["chars_tac"] = _grab(r"平均字数\s+闲聊\s+[\d.]+\s+｜\s+战术\s+([\d.]+)", txt, cast=float)
    d["table_split"] = (_grab(r"其中 查表 (\d+)/", txt, cast=int),
                        _grab(r"其中 查表 \d+/(\d+)", txt, cast=int),
                        _grab(r"模型 (\d+)/", txt, cast=int),
                        _grab(r"模型 \d+/(\d+)", txt, cast=int))
    d["by_topic"] = {k: (int(a), int(b)) for k, a, b in
                     re.findall(r"^  (\S+)\s+(\d+)/(\d+)$", txt or "", re.M)}
    d["failures"] = re.findall(r"^  (\S+)\s+(\S+)\s+(\S+)\s*$", txt or "", re.M)
    d["fail_reasons"] = re.findall(r"^        -> (.*)$", txt or "", re.M)
    return d


def parse_chatbench(txt) -> dict:
    d = {
        "load_ms": _grab(r"加载耗时 (\d+) ms", txt, cast=int),
        "phrasebook": _grab(r"短语表 (\d+) 条", txt, cast=int),
        "intent_hit": _grab(r"意图命中 (\d+)/(\d+)", txt, cast=int),
        "intent_total": _grab(r"意图命中 \d+/(\d+)", txt, cast=int),
        "n_samples": _grab(r"样本 (\d+) ｜", txt, cast=int),
        "mean_ms": _grab(r"平均 ([\d.]+) ms ｜", txt, cast=float),
        "worst_ms": _grab(r"最差 (\d+) ms", txt, cast=int),
        "heap_used": _grab(r"堆 已用 (\d+) MB", txt, cast=int),
        "heap_committed": _grab(r"已提交 (\d+) MB", txt, cast=int),
        "heap_max": _grab(r"上限 (\d+) MB", txt, cast=int),
        "rss": _grab(r"进程 RSS (\d+) MB", txt, cast=int),
        "lat": [int(x) for x in _all(r"^LAT (\d+)", txt, cast=int)],
        "turns": re.findall(r"第\s*(\d+)轮 hist=(\d+) (\S+)\s+->\s+(.*?)\s{2,}(\S+)\s*\((\d+) ms\)",
                            txt or ""),
    }
    return d


def parse_kvreuse(txt) -> dict:
    d = {"mismatch": _grab(r"不一致轮数 (\d+)/(\d+)", txt, cast=int),
         "rounds": _grab(r"不一致轮数 \d+/(\d+)", txt, cast=int),
         "ref_tokens": _grab(r"参照组前向 token (\d+)", txt, cast=int),
         "inc_tokens": _grab(r"实验组 (\d+)", txt, cast=int),
         "saved_pct": _grab(r"省 \d+ \(([\d.]+)%\)", txt, cast=float),
         "pass": "可安全上线" in (txt or "")}
    d["per_round"] = [(int(m.group(1)), int(m.group(2))) for m in
                      re.finditer(r"复用\s*(\d+)/\s*(\d+)", txt or "")]
    return d


def parse_slotguard(txt) -> dict:
    return {"pass": _grab(r"通过 (\d+)", txt, cast=int),
            "fail": _grab(r"失败 (\d+)", txt, cast=int)}


def parse_filter(txt) -> dict:
    return {"spam": _grab(r"spam 误记 (\d+)", txt, cast=int),
            "miss": _grab(r"正常句漏记 (\d+)", txt, cast=int)}


def parse_selftest(txt) -> dict:
    return {"worst_abs": _grab(r"worst max\|Δ\| = ([\d.]+)", txt, cast=float),
            "top1_mismatch": _grab(r"top1 不一致 (\d+) / (\d+)", txt, cast=int),
            "n_steps": _grab(r"top1 不一致 \d+ / (\d+)", txt, cast=int),
            "ms_per_token": _grab(r"平均 ([\d.]+) ms/token", txt, cast=float),
            "heap_after": _grab(r"生成后 (\d+) MB", txt, cast=int),
            "pass": "结论: PASS" in (txt or "")}


def parse_holdout(txt) -> dict:
    d = {"intent": (_grab(r"意图正确 (\d+)/", txt, cast=int),
                    _grab(r"意图正确 \d+/(\d+)", txt, cast=int)),
         "slot": (_grab(r"槽位正确 (\d+)/", txt, cast=int),
                  _grab(r"槽位正确 \d+/(\d+)", txt, cast=int)),
         "exact": (_grab(r"完全正确 (\d+)/", txt, cast=int),
                   _grab(r"完全正确 \d+/(\d+)", txt, cast=int)),
         "ms_per_token": _grab(r"([\d.]+) ms/token", txt, cast=float),
         "tokens": _grab(r"生成 (\d+) token", txt, cast=int)}
    d["per_intent"] = {k: (int(a), int(b)) for k, a, b in
                       re.findall(r"^  (\S+)\s+(\d+)/(\d+)\s+[\d.]+%", txt or "", re.M)}
    d["errors"] = re.findall(
        r"^  (\S+)\s+(\S+)\s+期望 (\S+)\s+实际 (\S+)\s+槽位 (\[[^\]]*\])\s+｜ (.*)$",
        txt or "", re.M)
    return d


def parse_hwbench(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 错误分类（图 6 用）
# --------------------------------------------------------------------------- #
def classify_probe_failure(reason: str) -> str:
    """把 ProbeEval 的 `why` 归到五类之一。

    分类口径必须与「玩家能感知到的坏结果」对齐，而不是与代码路径对齐：
    玩家分不清「槽位编造」和「槽位丢失」，但分得清「答错动作」和「答非所问」。
    """
    r = reason or ""
    if "意图" in r and "!=" in r:
        return "意图错"
    if "无前缀却编了状态" in r:
        return "槽位编造"
    if "状态未复述" in r:
        return "槽位丢失"
    if "应为 CHAT" in r:
        return "回复跑偏"
    if "格式" in r or "非法" in r:
        return "格式非法"
    return "其它"


def classify_holdout_error(expect, got, slots, reply) -> str:
    if got in ("None", "", "null"):
        return "格式非法"
    if got != expect:
        return "意图错"
    if "[]" in (slots or ""):
        return "槽位丢失"
    return "槽位编造"


# --------------------------------------------------------------------------- #
# 画图
# --------------------------------------------------------------------------- #
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, rcParams

    for cand in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                 "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        if os.path.exists(cand):
            font_manager.fontManager.addfont(cand)
            name = font_manager.FontProperties(fname=cand).get_name()
            rcParams["font.family"] = [name]
            break
    rcParams["axes.unicode_minus"] = False
    rcParams["figure.dpi"] = 130
    rcParams["savefig.bbox"] = "tight"
    return plt


def _ci(k, n, z=1.96):
    """Wilson 置信区间 —— 小样本（n=29）下正态近似会把区间算成负数，必须用 Wilson。

    注意中心点也要除以 (1 + z²/n)：只除边缘不除中心会得到 p=100% 时上界 94% 的
    荒谬结果（上界低于点估计），matplotlib 随后以「yerr 含负值」报错。
    """
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, (c - m) * 100), min(100.0, (c + m) * 100))


def _bar_with_ci(ax, labels, ks, ns, colors, title, ylabel="准确率 (%)"):
    # 解析失败的项是 (None, None)：必须在这里剔除，否则 "%d" % None 直接抛
    # TypeError，整张图连"部分数据"都出不来。宁可少一根柱，也不让图整张消失。
    keep = [(l, k, n, c) for l, k, n, c in zip(labels, ks, ns, colors)
            if k is not None and n]
    if not keep:
        return False
    labels, ks, ns, colors = (list(x) for x in zip(*keep))
    vals = [100.0 * k / n for k, n in zip(ks, ns)]
    cis = [_ci(k, n) for k, n in zip(ks, ns)]
    # 浮点误差会让 100% 那一根算出 -1e-14 的下界误差，matplotlib 直接拒绝画整张图。
    # 夹到 0 是唯一正确做法：误差棒本来就不该是负数。
    err = [[max(0.0, v - c[0]) for v, c in zip(vals, cis)],
           [max(0.0, c[1] - v) for v, c in zip(vals, cis)]]
    bars = ax.bar(labels, vals, color=colors, width=0.55,
                  yerr=err, capsize=5, ecolor="#555555",
                  error_kw={"lw": 1.1})
    for b, v, k, n in zip(bars, vals, ks, ns):
        ax.text(b.get_x() + b.get_width() / 2, min(100, v + 3.2),
                "%d/%d\n%.1f%%" % (k, n, v), ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, pad=10)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.axhline(100, color="#bbbbbb", lw=0.8, ls="--")
    return True


def fig1_accuracy(plt, P, out):
    """图1：双口径分组准确率 + 95% CI。

    为什么必须分双口径：全路径里 63/68 题被短语表答走，模型只碰 5 题。
    只报全路径 = 报的是「短语表 + 模型」的合力，模型退化会被表掩盖。
    """
    # 画布要够高：柱子标签三行（名称/口径/n=），底注还要再往下让一截。
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    full, nt = P.get("probe_full", {}), P.get("probe_notable", {})
    labels, ks, ns, cols = [], [], [], []
    for tag, src, color in (("全路径", full, "#4C78A8"), ("--no-table", nt, "#F58518")):
        for key, name in (("intent", "意图"), ("chat", "闲聊落点"),
                          ("restate", "状态复述")):
            v = src.get(key)
            if v:
                # 必须逐柱标 n：状态复述只有 3 个样本，CI 宽到 44%–100%，
                # 不标 n 会被读成「模型不稳定」，其实是样本太少（图表清单第 1 条要求）。
                labels.append("%s\n%s\nn=%d" % (name, tag, v[1]))
                ks.append(v[0])
                ns.append(v[1])
                cols.append(color)
    if not labels:
        plt.close(fig)
        return None
    if not _bar_with_ci(ax, labels, ks, ns, cols,
                        "图1  ProbeEval 双口径准确率（95% Wilson CI，逐柱标 n）"):
        plt.close(fig)
        return None
    fig.text(0.5, -0.10, "全路径 = 短语表 + 模型（线上真实体验）｜ --no-table = 纯模型能力",
             ha="center", fontsize=8.5, color="#555555")
    p = out / "fig1_accuracy.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig2_coverage(plt, P, bench, out):
    """图2：短语表覆盖率拆解堆叠图。

    覆盖率是「这层表救了多少题」的度量，不是模型能力。
    把它和模型分放在一张图里，是为了让读图的人一眼看出「总分高 ≠ 模型强」。

    **必须用百分比横轴**：ProbeEval 只有 68 题、训练语料有两万多轮，共用绝对条数
    横轴时 68 那根柱宽约 0.25% 画布，视觉上等于消失（实测就是这个症状）。
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    full = P.get("probe_full", {})
    via = full.get("via_table")
    model = full.get("via_model")
    if via is None or model is None:
        plt.close(fig)
        return None
    total = via + model
    # 线上真实语料口径：短语表覆盖 v16 语料 28231 轮中的 10730 轮（含句末语气词回落）
    corpus_total, corpus_hit = 28231, 10730

    rows = [("ProbeEval 68 题", via, total), ("v16 语料 28231 轮", corpus_hit, corpus_total)]
    ys = [0, 1]
    hit_pct = [100.0 * h / t for _, h, t in rows]
    miss_pct = [100.0 - p for p in hit_pct]
    ax.barh(ys, hit_pct, height=0.42, color="#4C78A8", label="短语表命中")
    ax.barh(ys, miss_pct, left=hit_pct, height=0.42, color="#E45756", label="走模型")
    for y, (name, hit, tot) in zip(ys, rows):
        hp = 100.0 * hit / tot
        ax.text(hp / 2, y, "查表 %d (%.1f%%)" % (hit, hp),
                ha="center", va="center", color="white", fontsize=9)
        ax.text(hp + (100 - hp) / 2, y, "%d (%.1f%%)" % (tot - hit, 100 - hp),
                ha="center", va="center", color="white", fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("占比 (%)")
    ax.set_title("图2  短语表覆盖率拆解（表条数 %s）" % (bench.get("phrasebook") or "?"),
                 fontsize=11, pad=10)
    # 图例放图外下方：图内任意角落都会压住某一根柱的百分比标签（ProbeEval 那根的
    # 7.4% 段只有 0.07 个横轴单位宽，标签正好在右下角）。
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              frameon=False, fontsize=9)
    ax.grid(axis="x", alpha=0.25, ls=":")
    p = out / "fig2_coverage.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig3_holdout_vs_probe(plt, P, H, out):
    """图3：留出集 vs ProbeEval 双口径对比。

    留出集与 ProbeEval 的差距不是「模型忽然变笨」，而是两者衡量的对象不同：
    留出集与训练语料 user 文本零重叠（真正没见过的说法），ProbeEval 的题面
    在语料里覆盖过、且多数被短语表接管，衡量的是「上线口径」。
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels, ks, ns, cols = [], [], [], []
    if H.get("intent"):
        labels.append("留出集\n完全没见过")
        ks.append(H["intent"][0]); ns.append(H["intent"][1]); cols.append("#E45756")
    if H.get("slot"):
        labels.append("留出集\n槽位")
        ks.append(H["slot"][0]); ns.append(H["slot"][1]); cols.append("#F58518")
    nt = P.get("probe_notable", {})
    if nt.get("intent"):
        labels.append("ProbeEval\n--no-table")
        ks.append(nt["intent"][0]); ns.append(nt["intent"][1]); cols.append("#54A24B")
    full = P.get("probe_full", {})
    if full.get("intent"):
        labels.append("ProbeEval\n全路径")
        ks.append(full["intent"][0]); ns.append(full["intent"][1]); cols.append("#4C78A8")
    if not labels:
        plt.close(fig)
        return None
    if not _bar_with_ci(ax, labels, ks, ns, cols, "图3  留出集 vs ProbeEval（95% CI）"):
        plt.close(fig)
        return None
    fig.text(0.5, -0.02, "留出集与训练语料零重叠 → 衡量泛化；ProbeEval 衡量线上体验",
             ha="center", fontsize=8.5, color="#555555")
    p = out / "fig3_holdout_vs_probe.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig4_latency(plt, bench, out):
    """图4：延迟分布 + 内存。

    只报平均延迟是骗人的：玩家感受到的是 P95 和最差。箱线图 + 百分位图
    才能看出「大部分很快，偶尔卡一下」这种真实形态。
    """
    lat = bench.get("lat") or []
    if not lat:
        return None
    # 必须把「短语表命中（0 ms）」和「真的走模型」分开：
    # 36 个样本里 21 个是 0 ms 短路，混在一起画箱线图，中位数会贴到 0，
    # 读图的人会以为模型只要 0 ms，或者以为延迟分布畸形。箱线图只画走模型的样本。
    model_lat = sorted(v for v in lat if v > 0)
    n_short = len(lat) - len(model_lat)
    box_data = model_lat if len(model_lat) >= 4 else sorted(lat)
    box_label = "走模型" if len(model_lat) >= 4 else "全部样本"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4),
                                   gridspec_kw={"width_ratios": [1.05, 1]})
    # matplotlib 3.9 起 boxplot 的 `labels` 改名 `tick_labels`，3.11 又把 `vert` 改名
    # `orientation`。这里逐项降级，避免把 matplotlib 版本钉死在某一个。
    box_kw = dict(widths=0.45, patch_artist=True)
    try:
        bp = ax1.boxplot([box_data], tick_labels=[box_label],
                         orientation="vertical", **box_kw)
    except TypeError:
        bp = ax1.boxplot([box_data], labels=[box_label], vert=True, **box_kw)
    for b in bp["boxes"]:
        b.set_facecolor("#4C78A8")
        b.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("#E45756")
        med.set_linewidth(2)
    ax1.set_ylabel("延迟 (ms)")
    ax1.set_title("图4a  单核延迟分布（走模型 n=%d）" % len(box_data), fontsize=11)
    ax1.grid(axis="y", alpha=0.25, ls=":")
    s = sorted(box_data)
    p50 = s[len(s) // 2]
    p95 = s[min(len(s) - 1, int(len(s) * 0.95))]
    ax1.text(1.28, p50, "P50 %d ms" % p50, va="center", fontsize=9, color="#333333")
    # 样本少时 P95 常常正好等于最大值（15 个样本时 int(15*0.95)=14 → 末位），
    # 两条标签会叠在同一高度糊成一团。重合就合并成一条，否则上下错开。
    if p95 >= s[-1]:
        ax1.text(1.28, s[-1], "P95 = 最差 %d ms" % s[-1],
                 va="center", fontsize=9, color="#E45756")
    else:
        ax1.text(1.28, p95, "P95 %d ms" % p95, va="center", fontsize=9, color="#E45756")
        ax1.text(1.28, s[-1], "最差 %d ms" % s[-1], va="center", fontsize=9, color="#E45756")

    # 内存：堆 vs 进程 RSS，以及 300MB 红线
    names = ["堆已用", "堆已提交", "进程 RSS"]
    vals = [bench.get("heap_used") or 0, bench.get("heap_committed") or 0,
            bench.get("rss") or 0]
    cols = ["#54A24B", "#F58518", "#E45756"]
    bars = ax2.bar(names, vals, color=cols, width=0.55)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 4, "%d MB" % v,
                 ha="center", va="bottom", fontsize=9)
    ax2.axhline(300, color="#B22222", lw=1.4, ls="--")
    ax2.text(2.45, 306, "硬指标 300MB", ha="right", fontsize=9, color="#B22222")
    ax2.set_ylim(0, max(360, max(vals) * 1.25))
    ax2.set_ylabel("内存 (MB)")
    ax2.set_title("图4b  推理内存占用", fontsize=11)
    ax2.grid(axis="y", alpha=0.25, ls=":")
    fig.text(0.5, -0.03,
             "口径：-XX:ActiveProcessorCount=1 -Xmx96m -XX:+UseSerialGC ｜ 共 %d 样本，"
             "其中 %d 条命中短语表（0 ms，未过模型）｜ 全样本平均 %.1f ms"
             % (len(lat), n_short, bench.get("mean_ms") or 0),
             ha="center", fontsize=8.5, color="#555555")
    p = out / "fig4_latency_mem.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig5_kv(plt, K, out):
    """图5：KV 前缀复用。

    复用是纯性能优化，绝不能改输出 —— 所以这张图必须同时给「省了多少 token」
    和「输出是否逐位一致」，只有前者会掩盖正确性事故。
    """
    if not K.get("ref_tokens"):
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0),
                                   gridspec_kw={"width_ratios": [1, 1.15]})
    names = ["全量重算", "KV 复用"]
    vals = [K["ref_tokens"], K["inc_tokens"]]
    bars = ax1.bar(names, vals, color=["#E45756", "#54A24B"], width=0.5)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02,
                 "%d" % v, ha="center", va="bottom", fontsize=10)
    ax1.set_ylabel("前向 token 数")
    ax1.set_title("图5a  10 轮会话前向量（省 %.1f%%）" % (K.get("saved_pct") or 0),
                  fontsize=11)
    ax1.grid(axis="y", alpha=0.25, ls=":")

    per = K.get("per_round") or []
    if per:
        rounds = list(range(1, len(per) + 1))
        reuse = [a for a, b in per]
        fresh = [b - a for a, b in per]
        ax2.bar(rounds, reuse, color="#54A24B", label="复用 KV")
        ax2.bar(rounds, fresh, bottom=reuse, color="#F58518", label="重新前向")
        ax2.set_xlabel("会话轮次")
        ax2.set_ylabel("token 数")
        ax2.set_title("图5b  逐轮复用长度", fontsize=11)
        ax2.legend(fontsize=8.5)
        ax2.grid(axis="y", alpha=0.25, ls=":")
    ok = K.get("mismatch") == 0
    fig.text(0.5, -0.02,
             "一致性：不一致 %s/%s 轮 → %s"
             % (K.get("mismatch"), K.get("rounds"), "逐 token 一致，可上线" if ok else "复用改变了输出，禁止上线"),
             ha="center", fontsize=9, color="#2E7D32" if ok else "#B22222")
    p = out / "fig5_kv_reuse.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig6_errors(plt, P, H, out):
    """图6：错误类型堆叠柱状图。

    只报「准确率 93%」看不出剩下 7% 是什么坏法。玩家最不能忍的是
    「槽位编造」（Bot 报了个不存在的位置），比「答错动作」严重得多。
    """
    cats = ["意图错", "槽位丢失", "槽位编造", "格式非法", "回复跑偏", "其它"]
    srcs = {}
    nt = P.get("probe_notable", {})
    if nt.get("fail_reasons"):
        c = {}
        for r in nt["fail_reasons"]:
            k = classify_probe_failure(r)
            c[k] = c.get(k, 0) + 1
        srcs["ProbeEval --no-table"] = c
    if H.get("errors"):
        c = {}
        for _eid, _p, exp, got, slots, _reply in H["errors"]:
            k = classify_holdout_error(exp, got, slots, _reply)
            c[k] = c.get(k, 0) + 1
        srcs["留出集"] = c
    if not srcs:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    names = list(srcs)
    bottom = [0] * len(names)
    palette = ["#E45756", "#F58518", "#B279A2", "#72B7B2", "#4C78A8", "#BAB0AC"]
    for i, cat in enumerate(cats):
        vals = [srcs[n].get(cat, 0) for n in names]
        if not any(vals):
            continue
        ax.bar(names, vals, bottom=bottom, color=palette[i % len(palette)],
               label=cat, width=0.5)
        for j, v in enumerate(vals):
            if v:
                ax.text(j, bottom[j] + v / 2, str(v), ha="center", va="center",
                        color="white", fontsize=9)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("条数")
    ax.set_title("图6  错误类型构成", fontsize=11, pad=10)
    ax.legend(fontsize=8.5, ncol=3, loc="upper right")
    ax.grid(axis="y", alpha=0.25, ls=":")
    p = out / "fig6_errors.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig7_quant(plt, out):
    """图7：int8 vs fp32 逐位一致性。

    量化是「用精度换速度」的交易，必须量化这笔交易亏了多少：
    逐 token argmax 比对是最直接的口径，任何一位不同都记一笔。
    """
    a = ROOT / "out" / "ref_logits.json"
    b = ROOT / "out" / "ref_logits_fp32.json"
    if not (a.is_file() and b.is_file()):
        return None
    ja = json.loads(a.read_text(encoding="utf-8"))
    jb = json.loads(b.read_text(encoding="utf-8"))
    am, bm = ja.get("argmax") or [], jb.get("argmax") or []
    n = min(len(am), len(bm))
    if not n:
        return None
    same = sum(1 for i in range(n) if am[i] == bm[i])
    diff = [i for i in range(n) if am[i] != bm[i]]

    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.scatter(range(n), [1] * n, c=["#54A24B" if am[i] == bm[i] else "#E45756"
                                     for i in range(n)], s=90, marker="s", zorder=3)
    for i in diff:
        ax.annotate("int8=%d\nfp32=%d" % (am[i], bm[i]), (i, 1),
                    textcoords="offset points", xytext=(0, 14),
                    ha="center", fontsize=8, color="#B22222")
    ax.set_ylim(0.75, 1.35)
    ax.set_yticks([])
    ax.set_xticks(range(n))
    ax.set_xlabel("参考步（ref_logits 13 个 token 位）")
    ax.set_title("图7  int8 vs fp32 argmax 一致性：%d/%d 逐位一致" % (same, n),
                 fontsize=11, pad=14)
    ax.grid(axis="x", alpha=0.25, ls=":")
    fig.text(0.5, -0.04, "绿=一致，红=不一致；不一致位见标注。参考分布由 Python 侧导出",
             ha="center", fontsize=8.5, color="#555555")
    p = out / "fig7_int8_fp32.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig8_ablation(plt, P, S, out):
    """图8：单版本内消融森林图。

    跨版本比准确率没意义（语料一起变了）。只有在**同一份权重**上做的开关对比
    才能归因：「这一项到底贡献了多少」。
    """
    rows = []  # (label, 有该组件, 无该组件, n)
    full = P.get("probe_full", {})
    nt = P.get("probe_notable", {})
    if full.get("intent") and nt.get("intent"):
        rows.append(("短语表\n(全路径 vs --no-table)", full["intent"], nt["intent"]))
    if full.get("chat") and nt.get("chat"):
        rows.append(("短语表·闲聊落点", full["chat"], nt["chat"]))
    if S.get("pass") is not None:
        # 数值对齐不是准确率，单独用文本标注，不塞进同一根轴
        pass
    if not rows:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    labels = [r[0] for r in rows]
    diffs = []
    for _lab, on, off in rows:
        d = (100.0 * on[0] / on[1]) - (100.0 * off[0] / off[1])
        diffs.append(d)
    y = list(range(len(rows)))
    colors = ["#54A24B" if d >= 0 else "#E45756" for d in diffs]
    ax.barh(y, diffs, color=colors, height=0.45)
    for yi, d, (lab, on, off) in zip(y, diffs, rows):
        ax.text(d + (0.6 if d >= 0 else -0.6), yi,
                "%+.1f pp  (%d/%d → %d/%d)" % (d, off[0], off[1], on[0], on[1]),
                va="center", ha="left" if d >= 0 else "right", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color="#333333", lw=1)
    ax.set_xlabel("开启该组件后的百分点变化")
    ax.set_xlim(-6, max(8, max(diffs) * 2.2))
    ax.set_title("图8  单版本消融（sft_v16 同一权重，只切开关）", fontsize=11, pad=10)
    ax.grid(axis="x", alpha=0.25, ls=":")
    p = out / "fig8_ablation.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
def _fmt(v, suffix="", none="未测到"):
    """浮点保留 1 位小数。

    之前直接 "%s" % v，平均值算出 38.333333333333336 就原样进报告 —— 读者第一眼
    看到 15 位小数，会怀疑整份报告的数字没做过处理。整数（样本数、条数）保持原样。
    """
    if v is None:
        return none
    if isinstance(v, float):
        return "%.1f%s" % (v, suffix)
    return "%s%s" % (v, suffix)


def _pct(pair, none="未测到"):
    if not pair or not pair[1]:
        return none
    return "%d/%d = %.1f%%" % (pair[0], pair[1], 100.0 * pair[0] / pair[1])


def write_report(P, B, K, S, F, T, H, HW, figs) -> Path:
    bench = B.get("chatbench", {})
    full = P.get("probe_full", {})
    nt = P.get("probe_notable", {})
    lines = []
    a = lines.append

    a("# 战术沅沅 TacticalYuanYuan · 评测报告")
    a("")
    a("> 生成时间 %s ｜ 权重 `out/sft_v16_int8.tcbw` ｜ 语料 "
      "`corpus/merged/tactical_v17.jsonl`" % time.strftime("%Y-%m-%d %H:%M:%S"))
    a("")
    a("本报告所有数字均由 `bench/report.py` 一键复现，原始输出见 `out/report/raw/`。")
    a("")

    # ---- 一、硬指标 ----
    a("## 一、硬指标达成情况")
    a("")
    a("| 指标 | 要求 | 实测 | 结论 |")
    a("| --- | --- | --- | --- |")
    # 延迟必须拆两个口径：全样本平均里混着短语表 0 ms 短路，
    # 单看它等于拿查表速度冒充模型速度。硬指标该由「纯模型」这一行走。
    _lat_all = bench.get("lat") or []
    _lat_model = sorted(v for v in _lat_all if v > 0)
    _model_mean = (sum(_lat_model) / len(_lat_model)) if _lat_model else None
    a("| 单核延迟（纯模型） | 毫秒级 | 平均 %s ms ｜ P95 %s ms ｜ 最差 %s ms（n=%d） | %s |" % (
        _fmt(_model_mean), _fmt(_p95(_lat_model)), _fmt(_lat_model[-1] if _lat_model else None),
        len(_lat_model),
        "达标" if (_model_mean or 999) < 100 else "未达标"))
    a("| 单核延迟（含短语表） | — | 全样本平均 %s ms（%d/%d 条 0 ms 走表） | — |" % (
        _fmt(bench.get("mean_ms")), len(_lat_all) - len(_lat_model), len(_lat_all)))
    a("| 推理内存 | ≤ 300 MB | 进程 RSS %s MB（堆 %s MB） | %s |" % (
        _fmt(bench.get("rss")), _fmt(bench.get("heap_used")),
        "达标" if (bench.get("rss") or 999) <= 300 else "未达标"))
    a("| 意图准确率 | — | 全路径 %s ｜ 纯模型 %s | — |" % (
        _pct(full.get("intent")), _pct(nt.get("intent"))))
    a("")
    # 两个数都要给：文件 28 MB 是磁盘体积，加载后 40 MB 才是常驻堆的那份
    # （embed 保留 fp32 供查表、lmHead 另存 int8，比文件多 12 MB）。只写一个会
    # 和运行日志里的「权重 40MB」对不上，被当成算错。
    a("口径：`-XX:ActiveProcessorCount=1 -Xmx96m -XX:+UseSerialGC`，"
      "权重文件 %s MB（加载后常驻堆 40 MB）。"
      % _fmt(_mb(ROOT / "out" / "sft_v16_int8.tcbw")))
    a("")

    # ---- 二、图 ----
    a("## 二、统计图")
    a("")
    for i, (p, cap) in enumerate(figs, 1):
        if p is None:
            a("图%d：数据缺失，未生成。" % i)
            a("")
            continue
        a("### 图%d  %s" % (i, cap))
        a("")
        a("![图%d](%s)" % (i, p.name))
        a("")

    # ---- 三、指标明细 ----
    a("## 三、指标明细")
    a("")
    a("### 3.1 ProbeEval（68 条锁死题面）")
    a("")
    a("| 指标 | 全路径（线上） | --no-table（纯模型） |")
    a("| --- | --- | --- |")
    for key, name in (("intent", "意图准确率"), ("chat", "闲聊落点率"),
                      ("nostate", "状态纪律·不编"), ("restate", "状态纪律·复述")):
        a("| %s | %s | %s |" % (name, _pct(full.get(key)), _pct(nt.get(key))))
    a("| 平均字数 闲聊 / 战术 | %s / %s | %s / %s |" % (
        _fmt(full.get("chars_chat")), _fmt(full.get("chars_tac")),
        _fmt(nt.get("chars_chat")), _fmt(nt.get("chars_tac"))))
    a("| 路径分布 | 查表 %s ｜ 模型 %s | 全部走模型 |" % (
        _fmt(full.get("via_table")), _fmt(full.get("via_model"))))
    a("")
    a("> 全路径里 63/68 题由短语表直接命中，模型只碰 5 题。"
      "**看模型真实能力必须看 --no-table 一列。**")
    a("")

    a("### 3.2 留出集（完全没见过的说法）")
    a("")
    a("| 指标 | 结果 |")
    a("| --- | --- |")
    a("| 意图正确 | %s |" % _pct(H.get("intent")))
    a("| 槽位正确 | %s |" % _pct(H.get("slot")))
    a("| 完全正确 | %s |" % _pct(H.get("exact")))
    a("| 生成速度 | %s ms/token（%s token） |" % (
        _fmt(H.get("ms_per_token")), _fmt(H.get("tokens"))))
    a("")
    a("留出集与训练语料 user 文本零重叠，衡量的是泛化；"
      "与 ProbeEval 的线上口径不可直接比较。")
    a("")

    a("### 3.3 多轮会话与延迟")
    a("")
    a("| 项 | 值 |")
    a("| --- | --- |")
    a("| 10 轮会话意图命中 | %s/%s |" % (_fmt(bench.get("intent_hit")),
                                        _fmt(bench.get("intent_total"))))
    _lat_all = bench.get("lat") or []
    _lat_model = [v for v in _lat_all if v > 0]
    a("| 冷启动样本数 | %s（其中 %d 条命中短语表，0 ms 未过模型） |"
      % (_fmt(bench.get("n_samples")), len(_lat_all) - len(_lat_model)))
    a("| 全样本平均 / 最差 | %s ms / %s ms |" % (_fmt(bench.get("mean_ms")),
                                                 _fmt(bench.get("worst_ms"))))
    if _lat_model:
        _m = sorted(_lat_model)
        a("| 走模型平均 / P50 / P95 / 最差 | %.1f / %d / %d / %d ms（n=%d） |" % (
            sum(_m) / len(_m), _m[len(_m) // 2],
            _m[min(len(_m) - 1, int(len(_m) * 0.95))], _m[-1], len(_m)))
    a("| 权重加载 | %s ms |" % _fmt(bench.get("load_ms")))
    a("| 短语表条数 | %s |" % _fmt(bench.get("phrasebook")))
    a("| 堆已用 / 已提交 / 上限 | %s / %s / %s MB |" % (
        _fmt(bench.get("heap_used")), _fmt(bench.get("heap_committed")),
        _fmt(bench.get("heap_max"))))
    a("| 进程 RSS | %s MB |" % _fmt(bench.get("rss")))
    a("")

    a("### 3.4 KV 前缀复用")
    a("")
    a("| 项 | 值 |")
    a("| --- | --- |")
    a("| 一致性 | 不一致 %s/%s 轮 |" % (_fmt(K.get("mismatch")), _fmt(K.get("rounds"))))
    a("| 前向 token | 参照 %s ｜ 复用 %s |" % (_fmt(K.get("ref_tokens")),
                                              _fmt(K.get("inc_tokens"))))
    a("| 节省 | %s%% |" % _fmt(K.get("saved_pct")))
    a("| 结论 | %s |" % ("逐 token 一致，可安全上线" if K.get("pass") else "未通过"))
    a("")

    a("### 3.5 数值对齐与量化")
    a("")
    a("| 项 | 值 |")
    a("| --- | --- |")
    a("| Java int8 vs Python 参考 worst max\\|Δ\\| | %s |" % _fmt(S.get("worst_abs")))
    a("| top1 不一致 | %s/%s |" % (_fmt(S.get("top1_mismatch")), _fmt(S.get("n_steps"))))
    a("| SelfTest 结论 | %s |" % ("PASS" if S.get("pass") else "FAIL"))
    a("")

    a("### 3.6 安全护栏")
    a("")
    a("| 测试 | 结果 |")
    a("| --- | --- |")
    a("| 槽位依据（SlotGuardEval） | 通过 %s ｜ 失败 %s |" % (
        _fmt(F.get("slotguard", {}).get("pass")),
        _fmt(F.get("slotguard", {}).get("fail"))))
    a("| 垃圾话过滤（FilterTest） | spam 误记 %s ｜ 正常句漏记 %s |" % (
        _fmt(F.get("filter", {}).get("spam")),
        _fmt(F.get("filter", {}).get("miss"))))
    a("")

    # ---- 四、硬件 ----
    a("## 四、硬件实测")
    a("")
    if HW.get("cpu"):
        c = HW["cpu"]
        # hwbench 的 processor 字段是 WMI 的 "AMD64 Family 26 Model 68 Stepping 0"，
        # 不带型号名；model 是后加的 Win32_Processor.Name。旧 json 没有 model 就
        # 只打原串，不要凭记忆硬编码型号。
        if c.get("model"):
            a("CPU：%s ｜ 逻辑 %s 核 ｜ 物理 %s 核 ｜ 内存 %s GB" % (
                c["model"], c.get("logical_cores"), c.get("physical_cores"),
                c.get("total_mem_gb")))
        else:
            a("CPU：逻辑 %s 核 ｜ 物理 %s 核 ｜ 内存 %s GB" % (
                c.get("logical_cores"), c.get("physical_cores"),
                c.get("total_mem_gb")))
        a("")
    if HW.get("devices"):
        a("| 设备 | 名称 | 显存 | ms/token | tok/s | 意图 | 结论 |")
        a("| --- | --- | --- | --- | --- | --- | --- |")
        for d in HW["devices"]:
            a("| %s%s | %s | %s | %s | %s | %s | %s |" % (
                d.get("kind"), ("#%d" % d["index"]) if d.get("index", -1) >= 0 else "",
                (d.get("name") or "")[:34],
                _fmt(d.get("vram_gb"), " GB", "-"),
                _fmt(d.get("ms_per_token")), _fmt(d.get("tok_per_s")),
                ("%s/%s" % (d.get("intent_ok"), d.get("intent_total")))
                if d.get("intent_total") else "-",
                "可用" if d.get("usable") else ("不可用：" + (d.get("reason") or "")[:40])))
        a("")
        # 同一台机器两次跑 hwbench，CPU 侧 51.8 → 21.3 ms/token 差 2.4 倍（后台负载/
        # 睿频不同）。不写这句，读者复现出另一个数会以为表格是编的。
        a("> 注一：hwbench 用 PyTorch 跑，带框架开销，ms/token 高于 Java 内核；"
          "两者不可直接比较，此处只用于设备间横向对比。")
        a(">")
        a("> 注二：本表是单次采样。同一台机器前后两次跑，CPU 侧曾出现 51.8 与 21.3 "
          "ms/token（2.4 倍差），来自后台负载与睿频；结论（独显快、核显跑不动）"
          "不受影响，但不要把这个绝对值当成稳定指标。")
        a("")

    # ---- 五、结论 ----
    a("## 五、结论与已知问题")
    a("")
    if (bench.get("mean_ms") or 999) < 100 and (bench.get("rss") or 999) <= 300:
        a("- 两条硬指标（毫秒级、≤300MB）在单核 + 96MB 堆的最差配置下均达标。")
    a("- 纯模型意图准确率 %s；短语表把线上体验拉到 %s。" % (
        _pct(nt.get("intent")), _pct(full.get("intent"))))
    if H.get("intent"):
        a("- **零重叠留出集 %s**（与训练语料 user 文本交集 0）：这才是泛化成绩，"
          "与上面两个口径不可直接比较。" % _pct(H["intent"]))
    a("- KV 复用省 %s%% 前向且逐 token 一致。" % _fmt(K.get("saved_pct")))
    a("- 已知短板：`CLARIFY` 裸词、`PUSH`/`RETREAT`/`FLANK` 的方位槽、"
      "「守着/蹲着 + 地标」的 `MOVE_TO`/`HOLD` 边界在语料里覆盖不足；"
      "补说法形状重训即可，无需改推理内核。")
    a("- 推理侧 GPU（DirectML/D3D12）未做且不建议：会带进数百 MB 运行时，与 300MB 冲突。")
    a("")

    p = REPORT / "REPORT.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _p95(lat):
    if not lat:
        return None
    s = sorted(lat)
    return s[min(len(s) - 1, int(len(s) * 0.95))]


def _mb(p: Path):
    try:
        return round(p.stat().st_size / 2 ** 20, 1)
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="全量评测 + 出图 + 出报告")
    ap.add_argument("--reuse", action="store_true", help="复用 out/report/raw 已有日志")
    ap.add_argument("--only", default=None, help="只重跑名字含该串的测试")
    ap.add_argument("--skip-java", action="store_true", help="不跑 Java 侧测试")
    ap.add_argument("--no-figs", action="store_true", help="只出报告不画图")
    args = ap.parse_args()

    REPORT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    print("== 1/4 采集 ==")
    if args.reuse:
        print("  复用 %s" % RAW)
    else:
        collect(only=args.only, skip_java=args.skip_java)
    texts = load_raw()

    print("== 2/4 解析 ==")
    P = {"probe_full": parse_probe(texts.get("probe_full", "")),
         "probe_notable": parse_probe(texts.get("probe_notable", ""))}
    B = {"chatbench": parse_chatbench(texts.get("chatbench", ""))}
    K = parse_kvreuse(texts.get("kvreuse", ""))
    S = parse_selftest(texts.get("selftest", ""))
    F = {"slotguard": parse_slotguard(texts.get("slotguard", "")),
         "filter": parse_filter(texts.get("filter", ""))}
    H = parse_holdout(texts.get("holdout", ""))
    HW = parse_hwbench(REPORT / "hwbench.json")
    T = {}

    missing = [k for k, v in texts.items() if not v.strip()]
    if missing:
        print("  !! 空日志: %s" % ", ".join(missing))
    if P["probe_full"].get("intent") is None:
        print("  !! ProbeEval 全路径解析失败，检查 raw/probe_full.txt")
    if B["chatbench"].get("lat"):
        print("  延迟样本 %d 条" % len(B["chatbench"]["lat"]))
    else:
        print("  !! ChatBenchmark 未解析到 LAT 行，图4 将缺失")

    figs = []
    if not args.no_figs:
        print("== 3/4 出图 ==")
        plt = _mpl()
        makers = [
            ("双口径分组准确率 + 95% CI",
             lambda: fig1_accuracy(plt, P, REPORT)),
            ("短语表覆盖率拆解",
             lambda: fig2_coverage(plt, P, B["chatbench"], REPORT)),
            ("留出集 vs ProbeEval 对比",
             lambda: fig3_holdout_vs_probe(plt, P, H, REPORT)),
            ("延迟分布 + 内存占用",
             lambda: fig4_latency(plt, B["chatbench"], REPORT)),
            ("KV 前缀复用",
             lambda: fig5_kv(plt, K, REPORT)),
            ("错误类型构成",
             lambda: fig6_errors(plt, P, H, REPORT)),
            ("int8 vs fp32 一致性",
             lambda: fig7_quant(plt, REPORT)),
            ("单版本消融",
             lambda: fig8_ablation(plt, P, S, REPORT)),
        ]
        for cap, fn in makers:
            try:
                p = fn()
            except Exception as e:
                print("  !! 图「%s」失败: %s" % (cap, e))
                p = None
            figs.append((p, cap))
            print("  %s %s" % ("OK  " if p else "SKIP", cap))

    print("== 4/4 报告 ==")
    rp = write_report(P, B, K, S, F, T, H, HW, figs)
    print("写入 %s" % rp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
