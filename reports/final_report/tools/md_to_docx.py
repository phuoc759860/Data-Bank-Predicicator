"""Convert the final-report supporting Markdown documents into Word (.docx) files.

The main report (`fillable_report_template.docx`) is built separately by
`build_formatted_report.py` to match the reference internship-report format.

This is report tooling only. It does not touch application source code.

Usage:
    python reports/final_report/tools/md_to_docx.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPORT_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = REPORT_DIR.parent.parent

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x5C, 0x8A)
DARK = RGBColor(0x22, 0x22, 0x22)
GREY = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

BODY_FONT = "Calibri"
CODE_FONT = "Consolas"

DOCUMENTS = [
    {
        "source": "report_outline.md",
        "output": "report_outline.docx",
        "kind": "Report framework",
        "title": "Bank Marketing Intelligence System",
        "subtitle": "Academic Report Outline",
        "note": "Planning document. This is not the final report and contains no invented findings.",
    },
    {
        "source": "member_contribution_matrix.md",
        "output": "member_contribution_matrix.docx",
        "kind": "Responsibility matrix",
        "title": "Four-Member Responsibility Matrix",
        "subtitle": "Ownership, evidence, and deliverables",
        "note": "Every contribution must be traceable to a file, figure, table, test, or written section.",
    },
    {
        "source": "evidence_checklist.md",
        "output": "evidence_checklist.docx",
        "kind": "Evidence register",
        "title": "Evidence Checklist",
        "subtitle": "Report evidence and asset register",
        "note": "If an item is unavailable, mark it Unavailable and state the limitation honestly.",
    },
    {
        "source": "report_writing_guide.md",
        "output": "report_writing_guide.docx",
        "kind": "Writing guide",
        "title": "Report Writing Guide",
        "subtitle": "Academic writing and consistency rules",
        "note": "Follow this guide so four writers produce one coherent, evidence-based report.",
    },
]

HEADING_SIZES = {1: 19, 2: 14, 3: 12, 4: 11, 5: 10.5, 6: 10.5}
HEADING_COLORS = {1: NAVY, 2: BLUE, 3: RGBColor(0x33, 0x33, 0x33), 4: RGBColor(0x33, 0x33, 0x33)}

INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`\n]+`|\*[^*\n]+?\*|\[[^\]]+\]\([^)]+\))")
TABLE_SEP_RE = re.compile(r"^[:\-\s]+$")

BULLETS = ["\u2022", "\u25e6", "\u25aa"]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def set_run_font(run, name: str) -> None:
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), name)


def shade_paragraph(paragraph, fill: str) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def paragraph_border(paragraph, edge: str = "bottom", color: str = "BFBFBF", size: int = 6) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    borders = ppr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        ppr.append(borders)
    element = OxmlElement(f"w:{edge}")
    element.set(qn("w:val"), "single")
    element.set(qn("w:sz"), str(size))
    element.set(qn("w:space"), "4")
    element.set(qn("w:color"), color)
    borders.append(element)


def shade_cell(cell, fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def mark_header_row(row) -> None:
    trpr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trpr.append(header)
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    trpr.append(cant_split)


def add_field(paragraph, instruction: str, placeholder: str = "1") -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)

    instr_run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    instr_run._r.append(instr)

    separate_run = paragraph.add_run()
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    separate_run._r.append(separate)

    paragraph.add_run(placeholder)

    end_run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    end_run._r.append(end)


# ---------------------------------------------------------------------------
# Inline Markdown
# ---------------------------------------------------------------------------

def add_inline(paragraph, text: str) -> None:
    position = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > position:
            paragraph.add_run(text[position:match.start()])
        token = match.group(0)
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, CODE_FONT)
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0x9C, 0x27, 0x35)
        elif token.startswith("[") and "](" in token:
            label, _, url = token[1:].partition("](")
            run = paragraph.add_run(label)
            run.font.color.rgb = BLUE
            run.underline = True
            if url and not url.startswith("#"):
                tail = paragraph.add_run(f" ({url.rstrip(')')})")
                tail.font.size = Pt(9)
                tail.font.color.rgb = GREY
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            paragraph.add_run(token)
        position = match.end()
    if position < len(text):
        paragraph.add_run(text[position:])


# ---------------------------------------------------------------------------
# Block builders
# ---------------------------------------------------------------------------

def add_heading(doc: Document, text: str, level: int, first_content: bool) -> None:
    paragraph = doc.add_paragraph(style=f"Heading {min(level, 4)}")
    if level == 1 and not first_content:
        paragraph.paragraph_format.page_break_before = True
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt({1: 0, 2: 14, 3: 10, 4: 8}.get(level, 6))
    fmt.space_after = Pt({1: 10, 2: 6, 3: 4, 4: 3}.get(level, 2))
    fmt.keep_with_next = True
    run = paragraph.add_run(text)
    run.bold = True
    run.font.size = Pt(HEADING_SIZES.get(level, 10.5))
    run.font.color.rgb = HEADING_COLORS.get(level, DARK)
    set_run_font(run, BODY_FONT)
    if level == 1:
        paragraph_border(paragraph, "bottom", "1F3864", 8)


def add_code_block(doc: Document, lines: list[str]) -> None:
    paragraph = doc.add_paragraph()
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(2)
    fmt.space_after = Pt(8)
    fmt.left_indent = Cm(0.35)
    fmt.line_spacing = 1.0
    fmt.keep_together = True
    shade_paragraph(paragraph, "F3F4F6")
    paragraph_border(paragraph, "left", "8A9BB5", 12)
    for index, line in enumerate(lines):
        run = paragraph.add_run(line if line else " ")
        set_run_font(run, CODE_FONT)
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0x24, 0x29, 0x2E)
        if index < len(lines) - 1:
            run.add_break()


def add_quote(doc: Document, text: str, first: bool = True, last: bool = True) -> None:
    paragraph = doc.add_paragraph()
    fmt = paragraph.paragraph_format
    fmt.left_indent = Cm(0.5)
    fmt.space_before = Pt(4) if first else Pt(0)
    fmt.space_after = Pt(6) if last else Pt(0)
    fmt.line_spacing = 1.12
    shade_paragraph(paragraph, "F7F9FC")
    paragraph_border(paragraph, "left", "2E5C8A", 14)
    if text.startswith("- "):
        text = "\u2022  " + text[2:]
    add_inline(paragraph, text)
    for run in paragraph.runs:
        run.font.color.rgb = RGBColor(0x3A, 0x3A, 0x3A)


def add_rule(doc: Document) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(10)
    paragraph_border(paragraph, "bottom", "D0D7E2", 6)


def add_list_item(doc: Document, text: str, level: int, marker: str) -> None:
    paragraph = doc.add_paragraph()
    fmt = paragraph.paragraph_format
    fmt.left_indent = Cm(0.55 + 0.55 * min(level, 3))
    fmt.first_line_indent = Cm(-0.45)
    fmt.space_after = Pt(2)
    fmt.line_spacing = 1.12
    marker_run = paragraph.add_run(f"{marker}\t")
    marker_run.font.color.rgb = BLUE
    marker_run.bold = marker in BULLETS
    fmt.tab_stops.add_tab_stop(Cm(0.55 + 0.55 * min(level, 3)))

    if text.startswith("[ ] "):
        text = "\u2610 " + text[4:]
    elif text.lower().startswith("[x] "):
        text = "\u2611 " + text[4:]
    add_inline(paragraph, text)


def add_table(doc: Document, header: list[str], rows: list[list[str]], aligns: list[str]) -> None:
    columns = max(len(header), max((len(r) for r in rows), default=0))
    if columns == 0:
        return
    header = header + [""] * (columns - len(header))
    normalized = [row + [""] * (columns - len(row)) for row in rows]

    table = doc.add_table(rows=1 + len(normalized), cols=columns)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    usable_cm = 17.0
    weights = []
    for index in range(columns):
        lengths = [len(header[index])] + [len(row[index]) for row in normalized]
        longest = max(lengths) if lengths else 0
        weights.append(max(6.0, min(float(longest), 44.0)))
    total = sum(weights) or 1.0
    widths = [max(1.4, usable_cm * weight / total) for weight in weights]
    scale = usable_cm / sum(widths)
    widths = [width * scale for width in widths]

    if columns >= 10:
        font_size = 7.2
    elif columns >= 8:
        font_size = 7.8
    elif columns >= 6:
        font_size = 8.3
    else:
        font_size = 9.0

    def fill_cell(cell, value: str, bold: bool, color: RGBColor) -> None:
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_before = Pt(1)
        paragraph.paragraph_format.space_after = Pt(1)
        paragraph.paragraph_format.line_spacing = 1.0
        add_inline(paragraph, value)
        for run in paragraph.runs:
            run.font.size = Pt(font_size)
            if bold:
                run.bold = True
            run.font.color.rgb = color

    header_row = table.rows[0]
    mark_header_row(header_row)
    for index, value in enumerate(header):
        cell = header_row.cells[index]
        shade_cell(cell, "1F3864")
        fill_cell(cell, value, True, WHITE)
        cell.vertical_alignment = 1

    for row_index, row in enumerate(normalized, start=1):
        for col_index, value in enumerate(row):
            cell = table.rows[row_index].cells[col_index]
            if row_index % 2 == 0:
                shade_cell(cell, "F2F5FA")
            fill_cell(cell, value, False, DARK)
            cell.vertical_alignment = 1
            align = aligns[col_index] if col_index < len(aligns) else "left"
            paragraph = cell.paragraphs[0]
            if align == "right":
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            elif align == "center":
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for row in table.rows:
        for index, cell in enumerate(row.cells):
            cell.width = Cm(widths[index])

    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ---------------------------------------------------------------------------
# Markdown parsing
# ---------------------------------------------------------------------------

def split_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def is_separator(line: str) -> bool:
    if "-" not in line:
        return False
    cells = split_row(line)
    if not cells:
        return False
    return all(cell == "" or bool(TABLE_SEP_RE.fullmatch(cell)) for cell in cells)


def parse_aligns(line: str, columns: int) -> list[str]:
    aligns = []
    for cell in split_row(line):
        cell = cell.strip()
        if cell.startswith(":") and cell.endswith(":"):
            aligns.append("center")
        elif cell.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    while len(aligns) < columns:
        aligns.append("left")
    return aligns


def heading_level(line: str) -> tuple[int, str] | None:
    match = re.match(r"^(#{1,6})\s+(.*)$", line)
    if not match:
        return None
    return len(match.group(1)), match.group(2).strip()


def add_cover(doc: Document, meta: dict) -> None:
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(60)

    label = doc.add_paragraph()
    label.paragraph_format.space_after = Pt(18)
    run = label.add_run("INFORMATION SYSTEMS MANAGEMENT  \u00b7  PROJECT REPORT")
    run.font.size = Pt(10)
    run.bold = True
    run.font.color.rgb = BLUE
    set_run_font(run, BODY_FONT)

    title = doc.add_paragraph()
    title.paragraph_format.space_after = Pt(10)
    title.paragraph_format.line_spacing = 1.05
    run = title.add_run(meta["title"])
    run.font.size = Pt(27)
    run.bold = True
    run.font.color.rgb = NAVY
    set_run_font(run, BODY_FONT)

    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(14)
    run = subtitle.add_run(meta["subtitle"])
    run.font.size = Pt(15)
    run.font.color.rgb = GREY
    set_run_font(run, BODY_FONT)

    rule = doc.add_paragraph()
    rule.paragraph_format.space_after = Pt(22)
    paragraph_border(rule, "bottom", "1F3864", 12)

    details = [
        ("Document type", meta["kind"]),
        ("Project", "Bank Marketing Success Prediction and Customer Segmentation Using Data Mining"),
        ("Source of truth", "Project repository and phase reports"),
        ("Status", "Working document \u2014 verify all evidence before submission"),
    ]
    for key, value in details:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(7)
        key_run = paragraph.add_run(f"{key}:  ")
        key_run.bold = True
        key_run.font.size = Pt(10.5)
        key_run.font.color.rgb = NAVY
        value_run = paragraph.add_run(value)
        value_run.font.size = Pt(10.5)
        value_run.font.color.rgb = DARK

    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(26)
    note.paragraph_format.left_indent = Cm(0.3)
    shade_paragraph(note, "F7F9FC")
    paragraph_border(note, "left", "C9A227", 18)
    run = note.add_run(meta["note"])
    run.italic = True
    run.font.size = Pt(10)
    run.font.color.rgb = GREY

    doc.add_page_break()


def configure_document(doc: Document, meta: dict) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10.8)
    normal.font.color.rgb = DARK
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)

    # Suppress the header and footer on the cover page.
    section.different_first_page_header_footer = True

    # Number the cover as page 0 so the first content page is page 1.
    sect_pr = section._sectPr
    pg_num_type = OxmlElement("w:pgNumType")
    pg_num_type.set(qn("w:start"), "0")
    sect_pr.append(pg_num_type)

    # Header
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.text = ""
    run = header.add_run(meta["subtitle"])
    run.font.size = Pt(8.5)
    run.font.color.rgb = GREY
    set_run_font(run, BODY_FONT)
    paragraph_border(header, "bottom", "D0D7E2", 4)

    # Footer with page numbering. Use Normal style so the default Footer
    # tab stops do not pull the page number towards the centre.
    footer = section.footer.paragraphs[0]
    footer.text = ""
    footer.style = doc.styles["Normal"]
    footer.alignment = WD_ALIGN_PARAGRAPH.LEFT
    footer.paragraph_format.space_after = Pt(0)
    footer.paragraph_format.tab_stops.add_tab_stop(
        Cm(17.0), WD_TAB_ALIGNMENT.RIGHT
    )
    run = footer.add_run("Bank Marketing ISM Project\t")
    run.font.size = Pt(8.5)
    run.font.color.rgb = GREY
    set_run_font(run, BODY_FONT)
    page_run = footer.add_run("Page ")
    page_run.font.size = Pt(8.5)
    page_run.font.color.rgb = GREY
    add_field(footer, "PAGE", "1")
    of_run = footer.add_run(" of ")
    of_run.font.size = Pt(8.5)
    of_run.font.color.rgb = GREY
    add_field(footer, "NUMPAGES", "1")
    for run in footer.runs:
        run.font.size = Pt(8.5)
        run.font.color.rgb = GREY


def build_document(meta: dict) -> tuple[Path, int, int]:
    source = REPORT_DIR / meta["source"]
    output = REPORT_DIR / meta["output"]
    lines = source.read_text(encoding="utf-8").splitlines()

    doc = Document()
    configure_document(doc, meta)
    add_cover(doc, meta)

    index = 0
    first_content = True
    skipped_title = False
    heading_count = 0
    table_count = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        heading = heading_level(stripped)
        if heading:
            level, text = heading
            if level == 1 and not skipped_title:
                skipped_title = True
                index += 1
                continue
            if level == 2 and text == meta["subtitle"]:
                index += 1
                continue
            add_heading(doc, text, level, first_content)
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
            add_code_block(doc, block)
            continue

        if (
            stripped.startswith("|")
            and index + 1 < len(lines)
            and is_separator(lines[index + 1])
        ):
            header = split_row(lines[index])
            columns = len(header)
            aligns = parse_aligns(lines[index + 1], columns)
            index += 2
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(split_row(lines[index]))
                index += 1
            add_table(doc, header, rows, aligns)
            table_count += 1
            continue

        if re.fullmatch(r"-{3,}", stripped) or re.fullmatch(r"\*{3,}", stripped):
            add_rule(doc)
            index += 1
            continue

        if stripped.startswith(">"):
            block = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                block.append(lines[index].strip().lstrip(">").strip())
                index += 1
            for position, quote_line in enumerate(block):
                add_quote(
                    doc,
                    quote_line,
                    first=position == 0,
                    last=position == len(block) - 1,
                )
            continue

        bullet = re.match(r"^(\s*)[-*+]\s+(.*)$", line)
        if bullet:
            indent = len(bullet.group(1))
            level = min(indent // 2, 2)
            add_list_item(doc, bullet.group(2).strip(), level, BULLETS[level])
            index += 1
            continue

        numbered = re.match(r"^(\s*)(\d+)[.)]\s+(.*)$", line)
        if numbered:
            indent = len(numbered.group(1))
            level = min(indent // 2, 2)
            add_list_item(
                doc, numbered.group(3).strip(), level, f"{numbered.group(2)}."
            )
            index += 1
            continue

        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(6)
        add_inline(paragraph, stripped)
        index += 1

    doc.core_properties.title = meta["title"]
    doc.core_properties.subject = meta["subtitle"]
    doc.core_properties.author = "ISM Project Group"
    doc.core_properties.comments = "Generated from the Markdown working document."
    doc.save(output)
    return output, heading_count, table_count


def main() -> int:
    for meta in DOCUMENTS:
        output, headings, tables = build_document(meta)
        size_kb = output.stat().st_size / 1024
        print(f"OK  {output.name:36s} {size_kb:8.1f} KB  headings={headings:3d}  tables={tables:3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
