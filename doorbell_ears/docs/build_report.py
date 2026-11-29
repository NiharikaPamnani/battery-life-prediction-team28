"""Build team_28_module2_report.pdf from docs/MISSION_RECORDS.md and the saved figures.

    python docs/build_report.py

Adapted from our Module 1 report builder (reportlab). Also writes docs/data_card.md (the data card
section on its own, as the hand-in table allows).
Markdown supported: ## / ### / #### headings, paragraphs, - and 1. lists (with indented continuation
lines), | tables | (\\| for a literal bar), ``` code ```, ![caption](image), **bold**, *italic*, `code`.
"""
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_PATH = ROOT / "docs" / "MISSION_RECORDS.md"
PDF_PATH = ROOT / "docs" / "team_28_module2_report.pdf"
DATA_CARD_PATH = ROOT / "docs" / "data_card.md"
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 18 * mm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN

# Helvetica cannot draw → ≈ Δ − ⊇ ⁻¹⁰ ...; Arial Unicode (ships with macOS) can.
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "Arial Unicode.ttf")))
pdfmetrics.registerFont(TTFont("BodyBold", str(FONT_DIR / "Arial Bold.ttf")))
pdfmetrics.registerFont(TTFont("BodyItalic", str(FONT_DIR / "Arial Italic.ttf")))
addMapping("Body", 0, 0, "Body"); addMapping("Body", 1, 0, "BodyBold")
addMapping("Body", 0, 1, "BodyItalic"); addMapping("Body", 1, 1, "BodyBold")


def styles():
    base = getSampleStyleSheet()
    ink = colors.HexColor("#1c2633")
    add = base.add
    add(ParagraphStyle(name="ReportBody", fontName="Body", fontSize=9, leading=12.6, spaceAfter=6, textColor=ink))
    add(ParagraphStyle(name="ReportH1", fontName="BodyBold", fontSize=16, leading=20, textColor=colors.HexColor("#12304a"),
                       spaceBefore=12, spaceAfter=7, keepWithNext=True))
    add(ParagraphStyle(name="ReportH2", fontName="BodyBold", fontSize=11.5, leading=15, textColor=colors.HexColor("#176b68"),
                       spaceBefore=9, spaceAfter=4, keepWithNext=True))
    add(ParagraphStyle(name="ReportH3", fontName="BodyBold", fontSize=10, leading=13, textColor=colors.HexColor("#253b59"),
                       spaceBefore=7, spaceAfter=4, keepWithNext=True))
    add(ParagraphStyle(name="ReportCode", fontName="Courier", fontSize=7.2, leading=9.4, leftIndent=6, rightIndent=6,
                       borderColor=colors.HexColor("#dbe3ec"), borderWidth=0.5, borderPadding=6,
                       backColor=colors.HexColor("#f4f7fa"), spaceBefore=3, spaceAfter=8))
    add(ParagraphStyle(name="ReportCaption", fontName="Body", fontSize=7.8, leading=10, alignment=TA_CENTER,
                       textColor=colors.HexColor("#596a7c"), spaceAfter=9))
    add(ParagraphStyle(name="ReportTable", fontName="Body", fontSize=7, leading=8.8, textColor=ink))
    add(ParagraphStyle(name="ReportCoverTitle", fontName="BodyBold", fontSize=26, leading=32, alignment=TA_CENTER,
                       textColor=colors.HexColor("#102c47")))
    add(ParagraphStyle(name="ReportCoverSub", fontName="Body", fontSize=13, leading=19, alignment=TA_CENTER,
                       textColor=colors.HexColor("#28746f")))
    add(ParagraphStyle(name="TOCHeading1", fontName="BodyBold", fontSize=9.5, leading=13, spaceBefore=3))
    add(ParagraphStyle(name="TOCHeading2", fontName="Body", fontSize=8.5, leading=11, leftIndent=14))
    return base


def inline_markup(value: str) -> str:
    text = html.escape(value.strip().replace("\\|", "|"))
    code_spans = []

    def keep(m):
        code_spans.append(m.group(1))
        return f"\x00{len(code_spans) - 1}\x00"

    text = re.sub(r"`([^`]+)`", keep, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<link href="\2" color="#176b68">\1</link>', text)
    for i, code in enumerate(code_spans):
        text = text.replace(f"\x00{i}\x00", f'<font name="Courier" size="8">{code}</font>')
    return text


def table_cells(line: str) -> list:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", line)]


class ReportDocument(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        level = {"ReportH1": 0, "ReportH2": 1}.get(flowable.style.name)
        if level is None:
            return
        title = flowable.getPlainText()
        key = f"toc-{self.page}-{abs(hash((title, self.page)))}"
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(title, key, level=level, closed=level > 0)
        self.notify("TOCEntry", (level, title, self.page, key))


def draw_page(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#d6e0e9"))
    canvas.line(MARGIN, 13 * mm, PAGE_WIDTH - MARGIN, 13 * mm)
    canvas.setFont("Body", 8)
    canvas.setFillColor(colors.HexColor("#617184"))
    canvas.drawString(MARGIN, 8.5 * mm, "The Doorbell's Ears · Team 28 · AI255TBD Module 2")
    canvas.drawRightString(PAGE_WIDTH - MARGIN, 8.5 * mm, f"Page {document.page}")
    canvas.restoreState()


def col_widths(rows):
    """Share the width by how much text each column holds (but never squeeze a column below 9%)."""
    n = max(map(len, rows))
    weight = [0.0] * n
    for row in rows:
        for j, cell in enumerate(row):
            weight[j] = max(weight[j], min(len(cell), 60))
    weight = [max(w, 6) for w in weight]
    total = sum(weight)
    w = [max(x / total, 0.09) for x in weight]
    s = sum(w)
    return [CONTENT_WIDTH * x / s for x in w]


def parse_markdown(text: str, st) -> list:
    lines = text.splitlines()
    story, para = [], []
    i, in_code, code = 0, False, []
    seen = False

    def flush():
        if para:
            story.append(Paragraph(inline_markup(" ".join(para)), st["ReportBody"]))
            para.clear()

    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            flush()
            if in_code:
                story.append(Preformatted("\n".join(code), st["ReportCode"])); code.clear(); in_code = False
            else:
                in_code = True
            i += 1; continue
        if in_code:
            code.append(line); i += 1; continue
        if line.startswith("## "):
            seen = True
        if not seen:
            i += 1; continue

        img = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip())
        if img:
            flush()
            alt, ref = img.groups()
            p = (MARKDOWN_PATH.parent / ref).resolve()
            if p.is_file():
                im = Image(str(p))
                sc = min(CONTENT_WIDTH / im.imageWidth, 175 * mm / im.imageHeight)
                im.drawWidth, im.drawHeight = im.imageWidth * sc, im.imageHeight * sc
                story.append(KeepTogether([im, Paragraph(inline_markup(alt), st["ReportCaption"])]))
            else:
                story.append(Paragraph(f"Figure unavailable: {inline_markup(alt)}", st["ReportCaption"]))
            i += 1; continue

        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[i + 1]):
            flush()
            rows = [table_cells(line)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(table_cells(lines[i])); i += 1
            n = max(map(len, rows))
            rows = [r + [""] * (n - len(r)) for r in rows]
            data = [[Paragraph(inline_markup(c), st["ReportTable"]) for c in r] for r in rows]
            t = Table(data, colWidths=col_widths(rows), repeatRows=1, hAlign="LEFT", splitByRow=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dcebe9")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b8c5d2")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.extend([t, Spacer(1, 7)])
            continue

        h = re.match(r"^(#{2,4})\s+(.+)$", line)
        if h:
            flush()
            lvl = len(h.group(1))
            # each mission and each major section starts on a new page
            if lvl == 2 and story and re.match(r"(Mission \d|Commitment memo|Data card|LLM log|Team reflection|Set-up)",
                                                h.group(2)):
                story.append(PageBreak())
            story.append(Paragraph(inline_markup(h.group(2)),
                                   st["ReportH1" if lvl == 2 else "ReportH2" if lvl == 3 else "ReportH3"]))
            i += 1; continue

        if re.match(r"^\s*[-*]\s+", line) or re.match(r"^\s*\d+[.)]\s+", line):
            flush()
            ordered = bool(re.match(r"^\s*\d+[.)]\s+", line))
            pat = r"^\s*\d+[.)]\s+" if ordered else r"^\s*[-*]\s+"
            items = []
            while i < len(lines) and re.match(pat, lines[i]):
                txt = re.sub(pat, "", lines[i]).strip()
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() \
                        and not re.match(pat, lines[i]):
                    txt += " " + lines[i].strip(); i += 1           # wrapped continuation line
                items.append(ListItem(Paragraph(inline_markup(txt), st["ReportBody"])))
            story.append(ListFlowable(items, bulletType="1" if ordered else "bullet", start="1" if ordered else "•", leftIndent=16,
                                      bulletFontName="Body", bulletFontSize=8))
            story.append(Spacer(1, 3))
            continue

        if line.strip() == "---":
            flush(); story.append(Spacer(1, 6)); i += 1; continue
        if not line.strip():
            flush()
        else:
            para.append(line.strip())
        i += 1
    flush()
    return story


def write_data_card(text: str):
    m = re.search(r"^## Data card\n(.*?)(?=^## )", text, flags=re.S | re.M)
    if m:
        DATA_CARD_PATH.write_text("# Data card — Team 28, Module 2\n" + m.group(1).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    text = MARKDOWN_PATH.read_text(encoding="utf-8")
    write_data_card(text)
    st = styles()
    story = [
        Spacer(1, 44 * mm),
        Paragraph("The Doorbell's Ears", st["ReportCoverTitle"]),
        Spacer(1, 6 * mm),
        Paragraph("Sensor data acquisition on the ESP32-S3", st["ReportCoverSub"]),
        Spacer(1, 10 * mm),
        Paragraph("AI255TBD Edge AI · Module 2", st["ReportCoverSub"]),
        Spacer(1, 4 * mm),
        Paragraph("Team 28 · November 2026", st["ReportCoverSub"]),
        Spacer(1, 50 * mm),
        Paragraph("Mission records 1–5 (Aim · Background · Prediction · Method · Observations · Analysis · "
                  "What we learnt · LLM log), commitment memo, data card, LLM log and team reflection.",
                  st["ReportBody"]),
        PageBreak(),
        Paragraph("Contents", st["ReportCoverTitle"]),
        Spacer(1, 6 * mm),
    ]
    toc = TableOfContents()
    toc.levelStyles = [st["TOCHeading1"], st["TOCHeading2"]]
    story.extend([toc, PageBreak()])
    story.extend(parse_markdown(text, st))
    doc = ReportDocument(str(PDF_PATH), pagesize=A4, rightMargin=MARGIN, leftMargin=MARGIN, topMargin=17 * mm,
                         bottomMargin=19 * mm, title="The Doorbell's Ears — Team 28", author="Team 28")
    doc.multiBuild(story, onFirstPage=draw_page, onLaterPages=draw_page)
    print(f"Generated {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes); data card -> {DATA_CARD_PATH}")


if __name__ == "__main__":
    main()
