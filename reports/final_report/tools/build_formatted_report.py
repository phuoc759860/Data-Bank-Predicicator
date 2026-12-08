"""Build the fillable report in the M01_Intern_Report_SPR academic format.

Format reproduced from the reference:
- US Letter, 1.5" left margin, 1" other margins
- Times New Roman 12 pt, double spacing, 0.5" first-line indent, justified body
- Roman-numeral chapters, bold section headings, centered page numbers
- Cover page, acknowledgments, table of contents, lists of figures/tables

Usage:
    python build_formatted_report.py --pagemap pagination.json
    python build_formatted_report.py --pass1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
SOURCE = BASE / "fillable_report_template.md"
OUTPUT = BASE / "fillable_report_template.docx"
LOGO = BASE / "assets" / "iu_logo.png"

FONT = "Times New Roman"
BLACK = RGBColor(0x00, 0x00, 0x00)
CAPTION_COLOR = RGBColor(0x00, 0x00, 0x00)

USABLE_CM = 15.24
CAPTION_RE = re.compile(r"^(Table|Figure)\s+(\d+)\.(\d+)\s*[-\u2013]\s*(.+)$")
INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`\n]+`|\*[^*\n]+?\*|\[[^\]]+\]\([^)]+\))")

TOC_HEADINGS = [
    ("LIST OF FIGURES", "LIST OF FIGURES"),
    ("LIST OF TABLES", "LIST OF TABLES"),
    ("I. INTRODUCTION", "I. INTRODUCTION"),
    ("II. LITERATURE REVIEW AND THEORETICAL FOUNDATION", "II. LITERATURE REVIEW AND THEORETICAL FOUNDATION"),
    ("III. PLANNING AND SYSTEM ANALYSIS", "III. PLANNING AND SYSTEM ANALYSIS"),
    ("IV. PROJECT ACTIVITIES AND ACHIEVEMENTS", "IV. PROJECT ACTIVITIES AND ACHIEVEMENTS"),
    ("V. PROJECT ASSESSMENT", "V. PROJECT ASSESSMENT"),
    ("APPENDIX", "APPENDIX"),
    ("REFERENCES", "REFERENCES"),
]


# ---------------------------------------------------------------------------
# XML helpers
# ---------------------------------------------------------------------------

def set_run_font(run, name: str = FONT, size: float | None = None, bold=None, italic=None) -> None:
    run.font.name = name
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), name)


def add_field(paragraph, instruction: str, placeholder: str = "1", size: float = 12) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)

    instr_run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    instr_run._r.append(instr)

    sep_run = paragraph.add_run()
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    sep_run._r.append(sep)

    visible = paragraph.add_run(placeholder)

    end_run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    end_run._r.append(end)

    for r in (run, instr_run, sep_run, visible, end_run):
        set_run_font(r, FONT, size)


def set_table_borders(table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "8")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "000000")
        borders.append(element)
    tbl_pr.append(borders)


def mark_header_row(row) -> None:
    trpr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trpr.append(header)
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    trpr.append(cant_split)


# ---------------------------------------------------------------------------
# Inline formatting
# ---------------------------------------------------------------------------

def add_inline(paragraph, text: str, size: float = 12, italic: bool = False) -> None:
    position = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > position:
            run = paragraph.add_run(text[position:match.start()])
            set_run_font(run, FONT, size, italic=italic)
        token = match.group(0)
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, FONT, size, bold=True, italic=italic)
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, "Courier New", size - 0.5, italic=italic)
        elif token.startswith("[") and "](" in token:
            label = token[1:].partition("](")[0]
            run = paragraph.add_run(label)
            set_run_font(run, FONT, size, italic=italic)
            run.underline = True
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, FONT, size, italic=True)
        else:
            run = paragraph.add_run(token)
            set_run_font(run, FONT, size, italic=italic)
        position = match.end()
    if position < len(text):
        run = paragraph.add_run(text[position:])
        set_run_font(run, FONT, size, italic=italic)


# ---------------------------------------------------------------------------
# Cover page
# ---------------------------------------------------------------------------

def add_cover(doc: Document) -> None:
    def centered(text: str, size: float, bold: bool = False, underline: bool = False,
                 space_after: float = 0) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(space_after)
        run = p.add_run(text)
        set_run_font(run, FONT, size, bold=bold)
        run.underline = underline

    centered("VIETNAM NATIONAL UNIVERSITY - HO CHI MINH CITY", 14, bold=True, space_after=6)
    centered("INTERNATIONAL UNIVERSITY", 13, bold=True, underline=True, space_after=18)

    logo_p = doc.add_paragraph()
    logo_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    logo_p.paragraph_format.first_line_indent = Cm(0)
    logo_p.paragraph_format.space_after = Pt(18)
    if LOGO.exists():
        logo_p.add_run().add_picture(str(LOGO), width=Cm(3.2))

    centered("GROUP PROJECT REPORT", 16, bold=True, space_after=12)
    centered("Bank Marketing Success Prediction and Customer Segmentation", 13, bold=True)
    centered("Using Data Mining", 13, bold=True, space_after=18)
    centered("by", 12, space_after=12)
    centered("[MEMBER 1 FULL NAME] – [STUDENT ID]", 12)
    centered("[MEMBER 2 FULL NAME] – [STUDENT ID]", 12)
    centered("[MEMBER 3 FULL NAME] – [STUDENT ID]", 12)
    centered("[MEMBER 4 FULL NAME] – [STUDENT ID]", 12, space_after=18)
    centered("Submitted to: School of Computer Science and Engineering", 12)
    centered("International University, VNU-HCM", 12, space_after=12)
    centered("[MONTH YEAR]", 12, space_after=24)

    details = [
        "Course: [COURSE CODE – COURSE NAME]",
        "Lecturer: [LECTURER NAME]",
        "Group: [GROUP NUMBER]",
        "Submission date: [DATE]",
    ]
    for index, line in enumerate(details):
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(line)
        set_run_font(run, FONT, 12)

    doc.add_page_break()


# ---------------------------------------------------------------------------
# Block builders
# ---------------------------------------------------------------------------

def body_paragraph(doc: Document, text: str, italic: bool = False,
                   indent_cm: float = 1.27) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Cm(indent_cm)
    pf.line_spacing = 2.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_inline(p, text, 12, italic=italic)


def heading(doc: Document, text: str, level: int, first_content: bool) -> None:
    p = doc.add_paragraph(style=f"Heading {min(level, 3)}")
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0)
    pf.space_after = Pt(0)
    pf.keep_with_next = True
    if level == 1:
        if not first_content:
            pf.page_break_before = True
        pf.space_before = Pt(0)
        pf.line_spacing = 1.5
    elif level == 2:
        pf.space_before = Pt(12)
        pf.line_spacing = 1.5
    else:
        pf.space_before = Pt(6)
        pf.line_spacing = 1.5
    run = p.add_run(text)
    set_run_font(run, FONT, 12, bold=True)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def caption_paragraph(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0)
    is_figure = text.startswith("Figure")
    pf.space_before = Pt(6 if is_figure else 12)
    pf.space_after = Pt(12 if is_figure else 6)
    pf.line_spacing = 1.0
    pf.keep_with_next = not is_figure
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, FONT, 12, bold=False)
    run.font.color.rgb = CAPTION_COLOR


def guidance_paragraph(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0.63)
    pf.space_before = Pt(6)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.0
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    label, _, rest = text.partition(":")
    run = p.add_run(label + ":")
    set_run_font(run, FONT, 11, bold=True, italic=True)
    add_inline(p, rest, 11, italic=True)


def placeholder_paragraph(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0.63)
    pf.right_indent = Cm(0.63)
    pf.space_before = Pt(6)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.0
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_inline(p, text, 11, italic=True)


def code_block(doc: Document, lines: list[str]) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0.63)
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.0
    for index, line in enumerate(lines):
        run = p.add_run(line if line else " ")
        set_run_font(run, "Consolas", 9.5)
        if index < len(lines) - 1:
            run.add_break()


def list_item(doc: Document, text: str, level: int, marker: str) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    left = 1.27 + 0.64 * (min(level, 2) + 1)
    pf.left_indent = Cm(left)
    pf.first_line_indent = Cm(-0.64)
    pf.line_spacing = 2.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(f"{marker}\t")
    set_run_font(run, FONT, 12)
    pf.tab_stops.add_tab_stop(Cm(left))
    add_inline(p, text, 12)


def add_table(doc: Document, header: list[str], rows: list[list[str]], aligns: list[str]) -> None:
    columns = max(len(header), max((len(r) for r in rows), default=0))
    if not columns:
        return
    header = header + [""] * (columns - len(header))
    normalised = [row + [""] * (columns - len(row)) for row in rows]

    table = doc.add_table(rows=1 + len(normalised), cols=columns)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_table_borders(table)

    if columns >= 8:
        font_size = 9.0
    elif columns >= 6:
        font_size = 9.5
    elif columns >= 4:
        font_size = 10.5
    else:
        font_size = 11.5

    weights = []
    for index in range(columns):
        lengths = [len(header[index])] + [len(r[index]) for r in normalised]
        weight = max(6.0, min(float(max(lengths)), 46.0))
        if header[index].strip().upper() == "ID":
            weight = max(weight, 12.0)
        weights.append(weight)
    total = sum(weights) or 1.0
    widths = [USABLE_CM * w / total for w in weights]

    def fill(cell, value: str, bold: bool) -> None:
        cell.text = ""
        value = re.sub(r"\b([A-Z]{2,4})-(\d{2})\b", "\\1\u2011\\2", value)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.first_line_indent = Cm(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline(p, value, font_size)
        for run in p.runs:
            run.font.size = Pt(font_size)
            if bold:
                run.bold = True

    head_row = table.rows[0]
    mark_header_row(head_row)
    for index, value in enumerate(header):
        fill(head_row.cells[index], value, True)
        head_row.cells[index].paragraphs[0].paragraph_format.keep_with_next = True

    for r_index, row in enumerate(normalised, start=1):
        for c_index, value in enumerate(row):
            cell = table.rows[r_index].cells[c_index]
            fill(cell, value, False)
            align = aligns[c_index] if c_index < len(aligns) else "center"
            p = cell.paragraphs[0]
            if align == "left":
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            elif align == "right":
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if len(normalised) <= 8:
        for row in table.rows[:-1]:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True

    for row in table.rows:
        trpr = row._tr.get_or_add_trPr()
        if trpr.find(qn("w:cantSplit")) is None:
            cant_split = OxmlElement("w:cantSplit")
            cant_split.set(qn("w:val"), "true")
            trpr.append(cant_split)
        for index, cell in enumerate(row.cells):
            cell.width = Cm(widths[index])

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = 1.0


# ---------------------------------------------------------------------------
# TOC and lists
# ---------------------------------------------------------------------------

def toc_entry(doc: Document, label: str, page: str) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0)
    pf.line_spacing = 2.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.tab_stops.add_tab_stop(Cm(USABLE_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    run = p.add_run(label)
    set_run_font(run, FONT, 12)
    run = p.add_run("\t" + page)
    set_run_font(run, FONT, 12)


def list_entry(doc: Document, label: str, page: str) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0)
    pf.line_spacing = 2.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.tab_stops.add_tab_stop(Cm(USABLE_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    run = p.add_run(label)
    set_run_font(run, FONT, 12)
    run = p.add_run("\t" + page)
    set_run_font(run, FONT, 12)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def collect_captions(lines: list[str]) -> tuple[list[str], list[str]]:
    figures, tables = [], []
    for line in lines:
        stripped = line.strip()
        match = CAPTION_RE.match(stripped)
        if not match:
            continue
        if match.group(1) == "Table":
            tables.append(stripped)
        else:
            figures.append(stripped)
    return figures, tables


def split_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def is_separator(line: str) -> bool:
    stripped = line.strip()
    if "-" not in stripped or not stripped.startswith("|"):
        return False
    cells = split_row(stripped)
    return bool(cells) and all(cell == "" or re.fullmatch(r"[:\-\s]+", cell) for cell in cells)


def parse_aligns(line: str, columns: int) -> list[str]:
    aligns = []
    for cell in split_row(line):
        cell = cell.strip()
        if cell.startswith(":") and cell.endswith(":"):
            aligns.append("center")
        elif cell.endswith(":"):
            aligns.append("right")
        elif cell.startswith(":"):
            aligns.append("left")
        else:
            aligns.append("center")
    while len(aligns) < columns:
        aligns.append("center")
    return aligns


def build(pagemap: dict[str, str], output: Path) -> tuple[int, int, int]:
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    figures, tables = collect_captions(lines)

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.59)
    section.page_height = Cm(27.94)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.81)
    section.right_margin = Cm(2.54)
    section.header_distance = Cm(1.27)
    section.footer_distance = Cm(1.27)

    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(12)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 2.0
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), FONT)

    for style_name in ("Heading 1", "Heading 2", "Heading 3"):
        style = doc.styles[style_name]
        style.font.name = FONT
        style.font.color.rgb = BLACK
        style.font.bold = True
        style.font.size = Pt(12)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.first_line_indent = Cm(0)
    footer.paragraph_format.line_spacing = 1.0
    add_field(footer, "PAGE", "1", 12)

    add_cover(doc)

    index = 0
    first_content = True
    heading_count = 0
    table_count = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading_match:
            level = len(heading_match.group(1))
            text = heading_match.group(2).strip()

            if text.upper() == "TABLE OF CONTENTS":
                heading(doc, text, 1, first_content)
                first_content = False
                for label, key in TOC_HEADINGS:
                    toc_entry(doc, label, pagemap.get(key, "00"))
                index += 1
                continue

            if text.upper() == "LIST OF FIGURES":
                heading(doc, text, 1, first_content)
                first_content = False
                for caption in figures:
                    list_entry(doc, caption, pagemap.get(caption, "00"))
                index += 1
                continue

            if text.upper() == "LIST OF TABLES":
                heading(doc, text, 1, first_content)
                first_content = False
                for caption in tables:
                    list_entry(doc, caption, pagemap.get(caption, "00"))
                index += 1
                continue

            heading(doc, text, level, first_content)
            first_content = False
            heading_count += 1
            index += 1
            continue

        if stripped.startswith("```"):
            index += 1
            block = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index].rstrip())
                index += 1
            index += 1
            code_block(doc, block)
            continue

        caption_match = CAPTION_RE.match(stripped)
        if caption_match:
            caption_paragraph(doc, stripped)
            index += 1
            continue

        if stripped.startswith("|") and index + 1 < len(lines) and is_separator(lines[index + 1]):
            header = split_row(stripped)
            aligns = parse_aligns(lines[index + 1], len(header))
            index += 2
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(split_row(lines[index]))
                index += 1
            add_table(doc, header, rows, aligns)
            table_count += 1
            continue

        if stripped.lower().startswith("guidance:"):
            guidance_paragraph(doc, stripped)
            index += 1
            continue

        if stripped.startswith("[") and stripped.endswith("]"):
            placeholder_paragraph(doc, stripped)
            index += 1
            continue

        bullet = re.match(r"^(\s*)[-*+]\s+(.*)$", line)
        if bullet:
            level = min(len(bullet.group(1)) // 2, 2)
            list_item(doc, bullet.group(2).strip(), level, "\u2022")
            index += 1
            continue

        numbered = re.match(r"^(\s*)(\d+)[.)]\s+(.*)$", line)
        if numbered:
            list_item(doc, numbered.group(3).strip(), 0, f"{numbered.group(2)}.")
            index += 1
            continue

        if stripped.startswith(">"):
            add_inline(doc.add_paragraph(), stripped.lstrip(">").strip(), 12, italic=True)
            index += 1
            continue

        body_paragraph(doc, stripped)
        index += 1

    doc.core_properties.title = "Bank Marketing Success Prediction and Customer Segmentation Using Data Mining"
    doc.core_properties.subject = "Group Project Report"
    doc.core_properties.author = "ISM Project Group"
    doc.save(output)
    return heading_count, table_count, len(figures) + len(tables)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagemap", default="")
    parser.add_argument("--pass1", action="store_true")
    parser.add_argument("--out", default=str(OUTPUT))
    args = parser.parse_args()

    pagemap: dict[str, str] = {}
    if args.pagemap and Path(args.pagemap).exists():
        pagemap = json.loads(Path(args.pagemap).read_text(encoding="utf-8"))

    output = Path(args.out)
    headings, tables, captions = build(pagemap, output)
    print(f"built {output} headings={headings} tables={tables} caption_entries={captions} pagemap={len(pagemap)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
