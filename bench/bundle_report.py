# -*- coding: utf-8 -*-
"""bundle_report.py —— 把 REPORT.md + 8 张 PNG 打成单个自包含 HTML。

为什么要单文件
--------------
`out/report/` 是一个目录：一份 Markdown + 8 张 PNG。发给别人要么打包 zip（对方还要解压、
还要有 Markdown 阅读器），要么截图（图糊、数字不可复制）。这里把 PNG 全部 base64 内嵌、
Markdown 渲染成 HTML，产出一个双击就能看、能直接发微信/邮件的 .html。

依赖为零：不装 markdown / mistune，自己写一个够用的行级解析器 —— 本项目的报告只用
标题、表格、列表、引用、图片、粗体、行内代码这几种语法，为它们引一个第三方库不值。

设计取舍
--------
* **图片缺失必须显式标出**：找不到 PNG 就渲染成红框「缺失」占位，绝不静默跳过 ——
  一份少了图的报告比没有报告更误导人。
* **表格里的 `\\|` 是转义竖线**：REPORT.md 有 `worst max\\|Δ\\|` 这种写法，切分前必须
  先保护，否则会被切碎成两列。
* **产物自证完整**：页脚列出每张图的原始字节数与总大小，收到文件的人能核对图有没有丢。

用法
----
    python bench/bundle_report.py
    python bench/bundle_report.py --out out/report/报告.html
"""
import argparse
import base64
import html
import io
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORT_DIR = ROOT / "out" / "report"

CSS = """
:root{--fg:#1f2328;--muted:#656d76;--line:#d0d7de;--bg:#fff;--soft:#f6f8fa;
      --accent:#0969da;--warn:#cf222e;}
*{box-sizing:border-box}
body{margin:0;padding:0;background:var(--soft);color:var(--fg);
     font:15px/1.75 -apple-system,"Segoe UI","Microsoft YaHei",system-ui,sans-serif;
     -webkit-font-smoothing:antialiased}
.wrap{max-width:960px;margin:0 auto;padding:32px 24px 64px}
article{background:var(--bg);border:1px solid var(--line);border-radius:12px;
        padding:36px 44px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
h1{font-size:26px;margin:0 0 6px;letter-spacing:-.2px}
h2{font-size:20px;margin:34px 0 12px;padding-bottom:7px;border-bottom:1px solid var(--line)}
h3{font-size:16px;margin:24px 0 10px;color:#24292f}
p{margin:11px 0}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
code{background:rgba(175,184,193,.2);padding:.15em .4em;border-radius:5px;
     font:13px/1.5 "Cascadia Mono",Consolas,monospace}
blockquote{margin:14px 0;padding:10px 16px;border-left:3px solid var(--line);
           color:var(--muted);background:var(--soft);border-radius:0 6px 6px 0}
blockquote p{margin:4px 0}
ul{margin:10px 0;padding-left:24px}
li{margin:5px 0}
hr{border:0;border-top:1px solid var(--line);margin:28px 0}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px;
      display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:8px 12px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600;white-space:nowrap}
tbody tr:nth-child(2n){background:#fcfcfd}
figure{margin:20px 0;text-align:center}
figure img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:8px;
           background:#fff}
figcaption{margin-top:8px;font-size:13px;color:var(--muted)}
.missing{border:2px dashed var(--warn);color:var(--warn);padding:26px;
         border-radius:8px;font-size:14px;background:#fff5f5}
.meta{color:var(--muted);font-size:13px;margin:0 0 22px}
.toc{background:var(--soft);border:1px solid var(--line);border-radius:10px;
     padding:14px 20px;margin:0 0 26px;font-size:14px}
.toc b{display:block;margin-bottom:6px;color:var(--muted);font-size:12px;
       letter-spacing:.08em;text-transform:uppercase}
.toc a{display:block;padding:2px 0}
.toc .l3{padding-left:16px;font-size:13px;color:var(--muted)}
footer{margin-top:26px;color:var(--muted);font-size:12px;line-height:1.9}
footer code{font-size:11px}
@media print{
  body{background:#fff}
  .wrap{max-width:none;padding:0}
  article{border:0;box-shadow:none;padding:0}
  .toc{display:none}
  figure{break-inside:avoid}
  table{font-size:11px}
}
"""


# ---------------------------------------------------------------- 行内语法
def _inline(s: str) -> str:
    """转义 + 粗体 / 行内代码 / 链接。顺序要紧：先转义，再上标记。"""
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', s)
    return s


def _split_row(line: str) -> list:
    """切表格行。`\\|` 是转义竖线（REPORT.md 里 `worst max\\|Δ\\|` 用到），先保护。"""
    tmp = line.replace("\\|", "\x00").strip()
    if tmp.startswith("|"):
        tmp = tmp[1:]
    if tmp.endswith("|"):
        tmp = tmp[:-1]
    return [c.strip().replace("\x00", "|") for c in tmp.split("|")]


_ALIGN = re.compile(r"^\|[\s:|-]+\|$")


def _align_of(cell: str) -> str:
    cell = cell.strip()
    if cell.startswith(":") and cell.endswith(":"):
        return "center"
    if cell.endswith(":"):
        return "right"
    return ""


# ---------------------------------------------------------------- 块级解析
def md_to_html(md: str, resolve_img) -> tuple:
    """返回 (body_html, toc)。resolve_img(name) -> (data_uri|None, nbytes)。"""
    lines = md.splitlines()
    out, toc = [], []
    i, n = 0, len(lines)
    slug = [0]

    while i < n:
        line = lines[i]
        s = line.strip()

        if not s:
            i += 1
            continue

        # 图片单独成行 → figure
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m:
            alt, src = m.group(1), m.group(2)
            uri, nb = resolve_img(src)
            if uri:
                # REPORT.md 的 alt 是「图1」「图2」，而紧挨着的 h3 已经写了完整图题，
                # 再挂一个只写「图1」的 figcaption 就是纯重复。只在 alt 有信息量时渲染。
                cap = "" if re.fullmatch(r"图\s*\d+", alt.strip()) else alt
                out.append('<figure><img src="%s" alt="%s">%s</figure>' % (
                    uri, html.escape(alt),
                    ("<figcaption>%s</figcaption>" % html.escape(cap)) if cap else ""))
            else:
                out.append('<figure><div class="missing">图片缺失：<code>%s</code>'
                           '（打包时未在 <code>out/report/</code> 找到）</div></figure>'
                           % html.escape(src))
            i += 1
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            lvl = len(m.group(1))
            txt = m.group(2).strip()
            slug[0] += 1
            hid = "s%d" % slug[0]
            if lvl in (2, 3):
                toc.append((lvl, hid, txt))
            out.append('<h%d id="%s">%s</h%d>' % (lvl, hid, _inline(txt), lvl))
            i += 1
            continue

        # 水平线（表格分隔行已在上面的表格分支里消费，不会到这里）
        if re.match(r"^-{3,}$", s) or re.match(r"^\*{3,}$", s):
            out.append("<hr>")
            i += 1
            continue

        # 表格
        if s.startswith("|") and i + 1 < n and _ALIGN.match(lines[i + 1].strip()):
            head = _split_row(s)
            aligns = [_align_of(c) for c in _split_row(lines[i + 1])]
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i].strip()))
                i += 1
            h = ["<table><thead><tr>"]
            for k, c in enumerate(head):
                al = aligns[k] if k < len(aligns) else ""
                h.append("<th%s>%s</th>" % (' style="text-align:%s"' % al if al else "", _inline(c)))
            h.append("</tr></thead><tbody>")
            for r in rows:
                h.append("<tr>")
                for k, c in enumerate(r):
                    al = aligns[k] if k < len(aligns) else ""
                    h.append("<td%s>%s</td>" % (' style="text-align:%s"' % al if al else "", _inline(c)))
                h.append("</tr>")
            h.append("</tbody></table>")
            out.append("".join(h))
            continue

        # 引用块
        if s.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            body = "<br>".join(_inline(x) for x in buf if x.strip())
            out.append("<blockquote><p>%s</p></blockquote>" % body)
            continue

        # 无序列表
        if re.match(r"^[-*]\s+", s):
            items = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            out.append("<ul>%s</ul>" % "".join("<li>%s</li>" % _inline(x) for x in items))
            continue

        # 段落（吃到空行或下一个块起始）
        buf = [s]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith("#") or nxt.startswith("|")
                    or nxt.startswith(">") or re.match(r"^[-*]\s+", nxt)
                    or re.match(r"^!\[", nxt) or re.match(r"^-{3,}$", nxt)):
                break
            buf.append(nxt)
            i += 1
        out.append("<p>%s</p>" % _inline(" ".join(buf)))

    return "\n".join(out), toc


# ---------------------------------------------------------------- 打包
def build_html(md_text: str, md_dir: Path, title: str) -> tuple:
    seen = []

    def resolve(name: str):
        p = (md_dir / name).resolve()
        if not p.is_file():
            seen.append((name, None))
            return None, 0
        raw = p.read_bytes()
        seen.append((name, len(raw)))
        ext = p.suffix.lower().lstrip(".") or "png"
        mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
                "svg": "image/svg+xml", "webp": "image/webp"}.get(ext, "image/png")
        return "data:%s;base64,%s" % (mime, base64.b64encode(raw).decode("ascii")), len(raw)

    body, toc = md_to_html(md_text, resolve)

    # 目录插在一级标题之后、正文之前。放在最前面会让读者先看一屏目录才看到标题，
    # 发出去像「目录文件」而不是报告。
    toc_html = ""
    if toc:
        items = []
        for lvl, hid, txt in toc:
            cls = ' class="l3"' if lvl == 3 else ""
            items.append('<a href="#%s"%s>%s</a>' % (hid, cls, html.escape(txt)))
        toc_html = '<nav class="toc"><b>目录</b>%s</nav>' % "".join(items)
        k = body.find("</h1>")
        if k >= 0:
            body = body[:k + 5] + "\n" + toc_html + body[k + 5:]
            toc_html = ""

    ok = [x for x in seen if x[1] is not None]
    bad = [x for x in seen if x[1] is None]
    total = sum(x[1] for x in ok)
    files = "<br>".join("· %s &nbsp;%s" % (html.escape(nm), "{:,} B".format(nb))
                        for nm, nb in ok) or "（无内嵌图片）"
    if bad:
        files += "<br>· <span style='color:#cf222e'>缺失 %d 张：%s</span>" % (
            len(bad), "、".join(html.escape(x[0]) for x in bad))

    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    doc = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>%s</title><style>%s</style></head>
<body><div class="wrap"><article>
%s
%s
</article>
<footer>
打包时间 %s ｜ 内嵌图片 %d 张，共 %s<br>
%s
</footer></div></body></html>""" % (
        html.escape(title), CSS, toc_html, body, stamp, len(ok),
        "{:,} B".format(total), files)

    return doc, len(ok), len(bad), total


def main() -> int:
    ap = argparse.ArgumentParser(description="把 REPORT.md + 图片打成单个自包含 HTML")
    ap.add_argument("--md", default=str(REPORT_DIR / "REPORT.md"))
    ap.add_argument("--out", default=str(REPORT_DIR / "REPORT.html"))
    ap.add_argument("--title", default="战术沅沅 TacticalYuanYuan · 评测报告")
    args = ap.parse_args()

    md_path = Path(args.md)
    if not md_path.is_file():
        print("!! 找不到 %s，先跑 bench/report.py" % md_path)
        return 1

    md_text = io.open(md_path, encoding="utf-8").read()
    doc, n_ok, n_bad, total = build_html(md_text, md_path.parent, args.title)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    io.open(out, "w", encoding="utf-8", newline="\n").write(doc)

    size = out.stat().st_size
    print("打包完成 %s" % out)
    print("  内嵌图片 %d 张（%s），缺失 %d 张" % (n_ok, "{:,} B".format(total), n_bad))
    print("  单文件大小 %.2f MB" % (size / 1048576))
    if n_bad:
        print("  !! 有图缺失，HTML 里已标红，检查 out/report/*.png")
    return 0 if n_bad == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
