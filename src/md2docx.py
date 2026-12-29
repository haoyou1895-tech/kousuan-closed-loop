#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
md2docx.py —— 把本项目报告用的 Markdown 转成可直接提交的 Word
=================================================================
不是通用转换器，只覆盖本报告实际用到的语法：
    标题 #/##/###、段落、**加粗**、`行内代码`、
    - 无序列表、> 引用块、| 表格 |、``` 代码块、--- 分隔线

为什么不用 pandoc：本机没装，而报告只需要一次成型；
     本机有 python-docx，改字号/行距/中文字体反而更可控。

用法：
    py src/md2docx.py 报告/大作业报告.md 报告/大作业报告.docx
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_FONT = "宋体"
HEAD_FONT = "黑体"
MONO_FONT = "Consolas"


def set_cn_font(run, name: str) -> None:
    """python-docx 只设 latin 字体时中文会掉回默认宋体，必须同时设 eastAsia。"""
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)


def shade(cell_or_par, hex_color: str) -> None:
    el = cell_or_par._element
    pr = el.find(qn("w:tcPr")) if el.tag.endswith("tc") else el.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    pr.append(shd)


def cn_quotes(s: str) -> str:
    """ASCII 双引号交替转成中文弯引号；半角波浪号换成全角，
    因为宋体下半角 ~ 会飘到字顶，中文报告里读起来像上标。"""
    out, opening = [], True
    for ch in s:
        if ch == '"':
            out.append("\u201c" if opening else "\u201d")
            opening = not opening
        elif ch == "~":
            out.append("\uff5e")
        else:
            out.append(ch)
    return "".join(out)


def add_rich_text(par, text: str, size: float = 10.5, color=None) -> None:
    """处理 **加粗** 与 `行内代码`，其余按普通文字。"""
    text = cn_quotes(text)
    for seg in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**"):
            r = par.add_run(seg[2:-2])
            r.bold = True
            set_cn_font(r, BODY_FONT)
        elif seg.startswith("`") and seg.endswith("`"):
            r = par.add_run(seg[1:-1])
            set_cn_font(r, MONO_FONT)
            r.font.size = Pt(size - 1)
            r.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)
            continue
        else:
            r = par.add_run(seg)
            set_cn_font(r, BODY_FONT)
        r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color


def body_par(doc, text: str, indent: bool = True, size: float = 10.0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    # 篇幅有 20 页上限（考核要求），行距与字号在这里统一收一档，
    # 而不是靠删内容——内容都是考核点，删哪一段都要扣分。
    pf.line_spacing = 1.12
    pf.space_after = Pt(2)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    add_rich_text(p, text, size)
    return p


def heading(doc, text: str, level: int) -> None:
    sizes = {1: 16, 2: 14, 3: 12}
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(6 if level <= 2 else 5)
    pf.space_after = Pt(4 if level <= 2 else 2)
    pf.line_spacing = 1.2
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(cn_quotes(text))
    set_cn_font(r, HEAD_FONT)
    r.font.size = Pt(sizes.get(level, 11))
    r.bold = True
    r.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)


def code_block(doc, lines: list[str]) -> None:
    for i, ln in enumerate(lines):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = 1.06
        pf.space_after = Pt(0 if i < len(lines) - 1 else 8)
        pf.left_indent = Cm(0.6)
        r = p.add_run(ln if ln else " ")
        set_cn_font(r, MONO_FONT)
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
        shade(p, "F4F4F4")


def quote_block(doc, lines: list[str]) -> None:
    """整块引用合成一段。逐行成段会在每行之间留下巨大的段间距，看起来像断句错误。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.20
    pf.left_indent = Cm(0.8)
    pf.space_before = Pt(2)
    pf.space_after = Pt(4)
    # 左侧竖线，模拟引用条
    pPr = p._element.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), "A0A0A0")
    bdr.append(left)
    pPr.append(bdr)
    add_rich_text(p, join_lines([ln for ln in lines if ln]), 9.5, RGBColor(0x33, 0x33, 0x33))


def bullet(doc, text: str, level: int = 0) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.20
    pf.space_after = Pt(2)
    pf.left_indent = Cm(0.75 + level * 0.75)
    pf.first_line_indent = Cm(-0.4)
    r = p.add_run("· ")
    set_cn_font(r, BODY_FONT)
    r.font.size = Pt(10.5)
    add_rich_text(p, text, 10.5)


def table(doc, rows: list[list[str]]) -> None:
    header, body = rows[0], [r for r in rows[1:] if not set("".join(r)) <= set("-: ")]
    ncol = len(header)
    # 列越多字号越小，否则中文表头会被折成三行
    fs = 9.5 if ncol <= 4 else (9.0 if ncol == 5 else (8.5 if ncol == 6 else 8.0))
    t = doc.add_table(rows=1, cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h.strip())
        set_cn_font(r, HEAD_FONT)
        r.font.size = Pt(fs)
        r.bold = True
        shade(cell, "EDEDED")
    for row in body:
        cells = t.add_row().cells
        for i, v in enumerate(row[:ncol]):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_rich_text(p, v.strip(), fs)

    # 表头跨页自动重复，长表被分页时不至于第二页没有列名
    trPr = t.rows[0]._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)

    # 列宽按"实际需要多少厘米"分配：等宽分配会让 "mAP@0.5:0.95" 这种长表头被折成两行。
    # 中文字宽按 1 个字号、ASCII 按 0.58 个字号估算（近似无衬线字体）。
    def need_cm(s, fsz: float) -> float:
        s = re.sub(r"\*\*|`|\$", "", str(s))
        return sum(fsz if ord(c) > 127 else fsz * 0.58 for c in s) / 28.35

    avail = 15.8
    ncol = len(header)
    margin = 0.16
    want, mins = [], []
    for i in range(ncol):
        w = need_cm(header[i], fs)
        first = need_cm(body[0][i], fs) if body and i < len(body[0]) else 0.0
        for row in body:
            if i < len(row):
                w = max(w, min(need_cm(row[i], fs), 4.2))   # 长路径不把列吃光
        want.append(max(w, 0.9) + margin)
        # 保底宽度：至少放得下表头和第一行（不截断），否则 "数据版本" 会被折成两行
        mins.append(min(max(need_cm(header[i], fs), first, 0.9) + margin, 2.8))

    total = sum(want)
    if total <= avail:
        widths = [w * avail / total for w in want]     # 有余量就等比放大填满版心
    else:
        # 不够时先保底，再把剩余宽度按"还想多要多少"分配
        extra = max(0.0, avail - sum(mins))
        flex = [max(0.0, w - mins[i]) for i, w in enumerate(want)]
        base = sum(flex) or 1.0
        widths = [mins[i] + extra * flex[i] / base for i in range(ncol)]

    t.autofit = False
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Cm(widths[i])

    # 只设 cell.width 不够：Word 会按 tblGrid 重新分配。必须同时写死 tblW 与每个 gridCol，
    # 否则固定布局下表格会缩成内容宽度、右侧留一大片空白。
    tblPr = t._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(int(sum(widths) * 567)))
    layout = tblPr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblPr.append(layout)
    layout.set(qn("w:type"), "fixed")
    for i, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
        if i < len(widths):
            gc.set(qn("w:w"), str(int(widths[i] * 567)))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def join_lines(parts: list[str]) -> str:
    """把 Markdown 软换行的多行拼回一段。
    中文行尾直接接上，英文/数字行尾补一个空格，否则单词会粘连。"""
    out = parts[0]
    for seg in parts[1:]:
        if out and seg:
            a, b = out[-1], seg[0]
            if (a.isascii() and a.isalnum()) or (b.isascii() and b.isalnum()):
                out += " "
        out += seg
    return out


def split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c for c in s.split("|")]


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "报告/大作业报告.md")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else src.with_suffix(".docx"))
    lines = src.read_text(encoding="utf-8").splitlines()

    doc = Document()
    for sec in doc.sections:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.top_margin = sec.bottom_margin = Cm(2.0)
        sec.left_margin = sec.right_margin = Cm(2.2)

    style = doc.styles["Normal"]
    style.font.size = Pt(10.0)
    style.font.name = BODY_FONT
    _rpr = style.element.get_or_add_rPr()
    _rf = _rpr.find(qn("w:rFonts"))
    if _rf is None:
        _rf = OxmlElement("w:rFonts")
        _rpr.append(_rf)
    _rf.set(qn("w:eastAsia"), BODY_FONT)

    # 页脚居中页码（正式报告没有页码显得不完整）
    _p = doc.sections[0].footer.paragraphs[0]
    _p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _run = _p.add_run()
    _b = OxmlElement("w:fldChar"); _b.set(qn("w:fldCharType"), "begin")
    _i = OxmlElement("w:instrText"); _i.set(qn("xml:space"), "preserve"); _i.text = "PAGE"
    _e = OxmlElement("w:fldChar"); _e.set(qn("w:fldCharType"), "end")
    for _el in (_b, _i, _e):
        _run._r.append(_el)
    _run.font.size = Pt(9)
    set_cn_font(_run, BODY_FONT)

    i, n = 0, len(lines)
    while i < n:
        raw = lines[i]
        line = raw.strip()

        if not line:
            i += 1
            continue

        if line.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            code_block(doc, buf)
            i += 1
            continue

        if line.startswith("|"):
            buf = []
            while i < n and lines[i].strip().startswith("|"):
                buf.append(split_row(lines[i]))
                i += 1
            if buf:
                table(doc, buf)
            continue

        if line.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            quote_block(doc, [b for b in buf if b])
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            heading(doc, m.group(2), len(m.group(1)))
            i += 1
            continue

        if re.match(r"^-{3,}$", line):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            pPr = p._element.get_or_add_pPr()
            bdr = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:color"), "BFBFBF")
            bdr.append(bottom)
            pPr.append(bdr)
            i += 1
            continue

        m = re.match(r"^!\[[^\]]*\]\(([^)]+)\)\s*$", line)
        if m:
            img = (src.parent / m.group(1)).resolve()
            if img.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(4)
                p.add_run().add_picture(str(img), width=Cm(13.4))
            i += 1
            continue

        m = re.match(r"^(\s*)-\s+(.*)$", line)
        if m:
            level = len(m.group(1)) // 2
            buf = [m.group(2)]
            i += 1
            # 列表项的续行（缩进续写）也要吃进来，否则会被拆成带缩进的独立段落
            while i < n:
                nxt = lines[i]
                s = nxt.strip()
                if not s or s.startswith(("#", "|", ">", "```", "- ", "*")) or re.match(r"^\d+\.\s", s):
                    break
                if not nxt.startswith("  "):
                    break
                buf.append(s)
                i += 1
            bullet(doc, join_lines(buf), level)
            continue

        m = re.match(r"^\d+\.\s+(.*)$", line)
        if m:
            buf = [m.group(1)]
            i += 1
            while i < n:
                nxt = lines[i]
                s = nxt.strip()
                if not s or s.startswith(("#", "|", ">", "```", "- ", "*")) or re.match(r"^\d+\.\s", s):
                    break
                if not nxt.startswith("  "):
                    break
                buf.append(s)
                i += 1
            bullet(doc, join_lines(buf))
            continue

        if line.startswith("*") and line.endswith("*") and len(line) > 2 and not line.startswith("**"):
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.4
            p.paragraph_format.space_after = Pt(4)
            txt = re.sub(r"[`*]", "", line)
            # 以「图 / 表」开头的斜体行是图注，居中；其余是文末说明，保持左对齐
            if txt.startswith(("图 ", "表 ")):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(txt)
            set_cn_font(r, BODY_FONT)
            r.font.size = Pt(9.5)
            r.italic = True
            r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            i += 1
            continue

        # 普通段落：Markdown 里一个自然段可以写成多行，
        # 逐行建段会把同一段拆碎（每行都带首行缩进），所以要向前吃满整段。
        buf = [line]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith(("#", "|", ">", "```", "- ", "*"))
                    or re.match(r"^\d+\.\s", nxt) or re.match(r"^-{3,}$", nxt)):
                break
            buf.append(nxt)
            i += 1
        body_par(doc, join_lines(buf))
        continue

    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst)
    print(f"已生成 {dst}（{dst.stat().st_size/1024:.0f} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
