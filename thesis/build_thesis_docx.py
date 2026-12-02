"""TokenPack lisans tezi Markdown -> DOCX derleyicisi.

Kullanim:
    python thesis/build_thesis_docx.py

Girdi : thesis/TokenPack_Tez_Final.md
Cikti : thesis/TokenPack_Tez_Final.docx
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "TokenPack_Tez_Final.md"
OUT = ROOT / "TokenPack_Tez_Final.docx"

BODY_FONT = "Times New Roman"
BODY_SIZE = Pt(12)
HEAD_COLOR = RGBColor(0x1F, 0x3A, 0x5F)

GREEK = {
    "\\alpha": "α", "\\beta": "β", "\\gamma": "γ", "\\delta": "δ",
    "\\epsilon": "ε", "\\theta": "θ", "\\lambda": "λ", "\\mu": "μ",
    "\\pi": "π", "\\sigma": "σ", "\\tau": "τ", "\\phi": "φ", "\\omega": "ω",
    "\\sum": "Σ", "\\prod": "Π", "\\infty": "∞", "\\in": "∈",
    "\\le": "≤", "\\leq": "≤", "\\ge": "≥", "\\geq": "≥",
    "\\ne": "≠", "\\neq": "≠", "\\approx": "≈", "\\times": "×",
    "\\cdot": "·", "\\pm": "±", "\\rightarrow": "→", "\\to": "→",
    "\\quad": "  ", "\\qquad": "    ", "\\,": " ", "\\;": " ",
    "\\{": "{", "\\}": "}", "\\%": "%", "\\_": "_",
}


SUBSCRIPTS = {
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
    "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
    "i": "ᵢ", "j": "ⱼ", "n": "ₙ", "k": "ₖ", "m": "ₘ", "t": "ₜ",
}


SUPERSCRIPTS = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
    "n": "ⁿ", "i": "ⁱ", "k": "ᵏ", "m": "ᵐ",
}


def latex_to_text(src: str) -> str:
    """Basit LaTeX ifadelerini okunabilir Unicode metne cevirir."""
    s = src.strip()
    for key in sorted(GREEK, key=len, reverse=True):
        s = s.replace(key, GREEK[key])
    s = re.sub(r"\\(text|mathrm|operatorname)\{([^{}]*)\}", r"\2", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(left|right|max|min|log)", r"\1", s)
    s = re.sub(r"\^\{([^{}]*)\}", lambda m: "".join(SUPERSCRIPTS.get(c, c) for c in m.group(1)), s)
    s = re.sub(r"\^([A-Za-z0-9])", lambda m: SUPERSCRIPTS.get(m.group(1), "^" + m.group(1)), s)
    s = re.sub(r"_\{([^{}]*)\}", lambda m: "".join(SUBSCRIPTS.get(c, c) for c in m.group(1)), s)
    s = re.sub(r"_([A-Za-z0-9])", lambda m: SUBSCRIPTS.get(m.group(1), "_" + m.group(1)), s)
    s = s.replace("ᵢ=", "ᵢ₌").replace("ⱼ=", "ⱼ₌").replace("ₙ=", "ₙ₌")
    s = s.replace("\\", "")
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def add_runs(paragraph, text: str, *, size=None, bold=False, italic=False, color=None):
    """**kalin**, *italik* ve `kod` isaretlerini isleyerek run ekler."""
    size = size or BODY_SIZE
    pattern = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\n]+?\*)")
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            _run(paragraph, text[pos:match.start()], size, bold, italic, color)
        token = match.group(0)
        if token.startswith("**"):
            _run(paragraph, token[2:-2], size, True, italic, color)
        elif token.startswith("`"):
            _run(paragraph, token[1:-1], size, bold, italic, color, mono=True)
        else:
            _run(paragraph, token[1:-1], size, bold, True, color)
        pos = match.end()
    if pos < len(text):
        _run(paragraph, text[pos:], size, bold, italic, color)


def _run(paragraph, text, size, bold, italic, color, mono=False):
    if not text:
        return
    run = paragraph.add_run(text)
    run.font.name = "Consolas" if mono else BODY_FONT
    run.font.size = Pt(10) if mono else size
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def shade(cell, hex_fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=40, bottom=40, left=80, right=80):
    tc_pr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, val in (("top", top), ("bottom", bottom), ("start", left), ("end", right)):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tc_pr.append(mar)


def repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def configure_styles(doc: Document):
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = BODY_SIZE
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    pf = normal.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(6)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for level, size in ((1, 16), (2, 14), (3, 12.5)):
        style = doc.styles[f"Heading {level}"]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = HEAD_COLOR
        style.paragraph_format.space_before = Pt(18 if level == 1 else 12)
        style.paragraph_format.space_after = Pt(8)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_page_numbers(doc: Document):
    for section in doc.sections:
        footer = section.footer
        paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run()
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = "PAGE"
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run._r.append(fld_begin)
        run._r.append(instr)
        run._r.append(fld_end)
        run.font.name = BODY_FONT
        run.font.size = Pt(10)


def add_toc(doc: Document):
    paragraph = doc.add_paragraph()
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-3" \\h \\z \\u'
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "İçindekiler tablosu için Word'de F9 tuşuna basın."
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(placeholder)
    run._r.append(fld_end)


def add_table(doc: Document, rows: list[list[str]]):
    header, *body = rows
    cols = len(header)
    table = doc.add_table(rows=1, cols=cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    head_cells = table.rows[0].cells
    for idx, text in enumerate(header):
        head_cells[idx].text = ""
        paragraph = head_cells[idx].paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        add_runs(paragraph, text, size=Pt(9.5), bold=True)
        shade(head_cells[idx], "E8F0FA")
        set_cell_margins(head_cells[idx])
    repeat_header(table.rows[0])

    for row_values in body:
        cells = table.add_row().cells
        for idx in range(cols):
            text = row_values[idx] if idx < len(row_values) else ""
            cells[idx].text = ""
            paragraph = cells[idx].paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT
                if idx == 0 and not re.fullmatch(r"[\d.,%\-+]+", text.strip())
                else WD_ALIGN_PARAGRAPH.CENTER
            )
            add_runs(paragraph, text, size=Pt(9.5))
            set_cell_margins(cells[idx])

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE


def parse_table(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        if re.fullmatch(r"\|[\s:\-|]+\|", line.strip()):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def render_cover(doc: Document, lines: list[str]):
    for _ in range(2):
        doc.add_paragraph()
    for index, raw in enumerate(lines):
        text = raw.lstrip("#").strip()
        if not text:
            continue
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(10)
        paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        upper = text.upper() == text and len(text) > 3
        if index <= 4:
            add_runs(paragraph, text, size=Pt(13), bold=False)
        elif "TOKENPACK" in text.upper():
            add_runs(paragraph, text, size=Pt(18), bold=True, color=HEAD_COLOR)
        elif "LİSANS" in text.upper():
            add_runs(paragraph, text, size=Pt(13), bold=False, italic=True)
        else:
            add_runs(paragraph, text, size=Pt(13), bold=upper)
    for _ in range(3):
        doc.add_paragraph()


def build():
    text = SRC.read_text(encoding="utf-8")
    segments = text.split("[[PAGEBREAK]]")

    doc = Document()
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)
    configure_styles(doc)
    add_page_numbers(doc)

    first = True
    for segment in segments:
        lines = segment.splitlines()
        if not first:
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        first = False

        cover_mode = any(line.startswith("# T.C.") for line in lines)
        if cover_mode:
            render_cover(doc, [l for l in lines if l.strip()])
            continue

        i = 0
        while i < len(lines):
            line = lines[i].rstrip()
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            if stripped == "[[TOC]]":
                add_toc(doc)
                i += 1
                continue

            if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
                block = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    block.append(lines[i])
                    i += 1
                add_table(doc, parse_table(block))
                continue

            if stripped.startswith("$$"):
                formula = stripped.strip("$").strip()
                paragraph = doc.add_paragraph()
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.space_before = Pt(6)
                paragraph.paragraph_format.space_after = Pt(6)
                add_runs(paragraph, latex_to_text(formula), size=Pt(12), italic=True)
                i += 1
                continue

            heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
            if heading:
                level = min(len(heading.group(1)), 3)
                title = heading.group(2).strip()
                paragraph = doc.add_paragraph(style=f"Heading {level}")
                add_runs(paragraph, title, size=Pt({1: 16, 2: 14, 3: 12.5}[level]),
                         bold=True, color=HEAD_COLOR)
                i += 1
                continue

            if stripped.startswith("- "):
                paragraph = doc.add_paragraph(style="List Bullet")
                paragraph.paragraph_format.space_after = Pt(3)
                paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_runs(paragraph, stripped[2:])
                i += 1
                continue

            if re.match(r"^\d+\.\s+", stripped):
                paragraph = doc.add_paragraph(style="List Number")
                paragraph.paragraph_format.space_after = Pt(3)
                paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_runs(paragraph, re.sub(r"^\d+\.\s+", "", stripped))
                i += 1
                continue

            if stripped.startswith("```"):
                i += 1
                block = []
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    block.append(lines[i])
                    i += 1
                i += 1
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(0.8)
                paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                add_runs(paragraph, "\n".join(block), size=Pt(9.5))
                continue

            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            body = stripped
            body = re.sub(r"\$([^$]+)\$", lambda m: latex_to_text(m.group(1)), body)
            add_runs(paragraph, body)
            i += 1

    doc.core_properties.title = "TokenPack: 0/1 Sırt Çantası Problemi ile LLM Bağlam Penceresi Seçimi"
    doc.core_properties.author = "Metehan KIZILCIK"
    doc.core_properties.subject = "Lisans Bitirme Tezi"
    doc.core_properties.keywords = "knapsack, LLM, RAG, context window, token budget"

    doc.save(OUT)
    words = sum(len(p.text.split()) for p in doc.paragraphs)
    tables = len(doc.tables)
    print(f"yazildi: {OUT}")
    print(f"paragraf: {len(doc.paragraphs)}  tablo: {tables}  yaklasik kelime: {words}")


if __name__ == "__main__":
    build()
