"""Build the Word report from scripts/report_source.md with python-docx (no Node dependency)."""

from pathlib import Path
from datetime import datetime, timezone
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "scripts" / "report_source.md"
OUTPUT = ROOT / "reports" / "Credit_Risk_Case_Study_Report_Black_Text.docx"
TOKENS = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def inline(paragraph, text):
    """Render the report's small Markdown inline subset, including real links."""
    for part in TOKENS.split(text):
        if not part:
            continue
        link = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part)
        if link:
            element = OxmlElement("w:hyperlink")
            rel = paragraph.part.relate_to(link[2], RT.HYPERLINK, is_external=True)
            element.set(qn("r:id"), rel)
            run = OxmlElement("w:r")
            props = OxmlElement("w:rPr")
            style = OxmlElement("w:rStyle")
            style.set(qn("w:val"), "Hyperlink")
            props.append(style)
            run.append(props)
            value = OxmlElement("w:t")
            value.text = link[1]
            run.append(value)
            element.append(run)
            paragraph._p.append(element)
        elif part.startswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("*"):
            paragraph.add_run(part[1:-1]).italic = True
        elif part.startswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        else:
            paragraph.add_run(part)


def field(paragraph, instruction):
    run = paragraph.add_run()
    begin, code, end = (OxmlElement(f"w:{name}") for name in ("fldChar", "instrText", "fldChar"))
    begin.set(qn("w:fldCharType"), "begin")
    code.text = instruction
    end.set(qn("w:fldCharType"), "end")
    for child in (begin, code, end):
        run._r.append(child)


def set_black_text(doc):
    """Use explicit black text, overriding theme colours and hyperlink styles."""
    for part in doc.part.package.parts:
        root = getattr(part, "_element", None)
        if root is None or not str(part.partname).startswith("/word/"):
            continue
        for run in root.iter(qn("w:r")):
            if run.find(qn("w:rPr")) is None:
                run.insert(0, OxmlElement("w:rPr"))
        for props in root.iter(qn("w:rPr")):
            color = props.find(qn("w:color"))
            if color is None:
                color = OxmlElement("w:color")
                props.append(color)
            color.attrib.clear()
            color.set(qn("w:val"), "000000")


def build(output=OUTPUT):
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(10.5)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.space_after = Pt(7)
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        doc.styles[name].font.color.rgb = RGBColor(0, 0, 0)
    lines = REPORT.read_text(encoding="utf-8").splitlines()
    author_block = re.search(
        r"\*\*([^*\n]+)\*\*\n\n(PhD[^\n]+)\n\n(University[^\n]+)",
        "\n".join(lines[:20]),
    )
    if author_block is None:
        raise ValueError("Report author and affiliation are missing")
    author, programme, university = author_block.groups()
    doc.core_properties.title = lines[0][2:]
    doc.core_properties.subject = "Case Study Part 1: Model Performance & Error Analysis"
    doc.core_properties.author = author
    doc.core_properties.comments = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.created = datetime.now(timezone.utc)
    doc.core_properties.modified = datetime.now(timezone.utc)
    title = doc.add_paragraph(style="Title")
    title.paragraph_format.space_before = Pt(100)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run(lines[0][2:])
    doc.add_paragraph("Case Study Part 1: Model Performance & Error Analysis", style="Subtitle")
    doc.add_paragraph("Research Project Report")
    for text in (author, programme, university):
        paragraph = doc.add_paragraph(text)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Lending Club loans 2007–2015 | Kaggle: ranadeep/credit-risk-dataset")
    doc.add_page_break()
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.add_run("Credit Risk Assessment | Model Performance & Error Analysis").font.size = Pt(8)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Page ")
    field(footer, "PAGE")
    section.different_first_page_header_footer = True
    buffer = []

    def flush():
        if buffer:
            inline(doc.add_paragraph(), " ".join(buffer))
            buffer.clear()

    i = 1
    while i < len(lines):
        line = lines[i].strip()
        if i < 15 and (line.startswith("### Case Study") or line in (f"**{author}**", programme, university)):
            i += 1
            continue
        if not line:
            flush()
        elif line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            inline(doc.add_heading(level=max(1, level - 1)), line[level:].strip())
        elif line.startswith("!["):
            flush()
            match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(REPORT.parent / match[2]), width=Inches(6.3))
            caption = doc.add_paragraph()
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = caption.add_run(match[1])
            run.italic, run.font.size = True, Pt(9)
        elif line.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [v.strip() for v in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", v) for v in row):
                    rows.append(row)
                i += 1
            table = doc.add_table(rows=0, cols=len(rows[0]))
            table.style = "Light Shading Accent 1"
            for r, row in enumerate(rows):
                cells = table.add_row().cells
                for cell, text in zip(cells, row):
                    inline(cell.paragraphs[0], text)
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(8 if len(row) >= 7 else 9)
                        if r == 0:
                            run.bold = True
                if r == 0:
                    repeat = OxmlElement("w:tblHeader")
                    table.rows[0]._tr.get_or_add_trPr().append(repeat)
            doc.add_paragraph()
            continue
        elif re.match(r"^(\* |\d+\. )", line):
            flush()
            numbered = bool(re.match(r"^\d+\.", line))
            p = doc.add_paragraph(style="List Number" if numbered else "List Bullet")
            inline(p, re.sub(r"^(\* |\d+\. )", "", line))
        elif line.startswith("<!--"):
            raise ValueError("Unfilled placeholder in report")
        else:
            buffer.append(line)
        i += 1
    flush()
    set_black_text(doc)
    doc.save(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    build(parser.parse_args().output)
