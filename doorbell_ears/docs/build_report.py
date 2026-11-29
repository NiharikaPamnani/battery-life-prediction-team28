"""Build the concise Module 2 submission from SUBMISSION_REPORT.md."""

from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "SUBMISSION_REPORT.md"
OUTPUT_DIR = HERE.parent if HERE.name == "code" else HERE
PDF = OUTPUT_DIR / "team_28_module2_report.pdf"
TITLE = "The Doorbell's Ears"
COURSE = "AI255TBD EDGE AI  /  MODULE 2  /  TEAM 28"
INK = colors.HexColor("#242A31")
MUTED = colors.HexColor("#53616C")
ACCENT = colors.HexColor("#204D57")
RULE = colors.HexColor("#D9E0E3")
MARGIN = 44
WIDTH, HEIGHT = A4
LABEL_WIDTH = 112
HEADINGS = (
    "Aim", "Background", "Prediction", "Method", "Observations", "Analysis",
    "What we learnt", "LLM log",
)

STYLES = {
    "course": ParagraphStyle("course", fontName="Helvetica-Bold", fontSize=9,
                             leading=13, spaceAfter=7, textColor=ACCENT),
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=30,
                            leading=33, spaceAfter=10, textColor=INK),
    "section": ParagraphStyle("section", fontName="Helvetica-Bold", fontSize=15,
                              leading=18, spaceBefore=13, spaceAfter=5,
                              textColor=ACCENT, keepWithNext=True),
    "subhead": ParagraphStyle("subhead", fontName="Helvetica-Bold", fontSize=10,
                              leading=14, spaceBefore=4, spaceAfter=4,
                              textColor=INK, keepWithNext=True),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10.5,
                           leading=14.5, spaceAfter=7, textColor=INK),
    "row": ParagraphStyle("row", fontName="Helvetica", fontSize=10,
                          leading=13.2, textColor=INK),
    "label": ParagraphStyle("label", fontName="Helvetica-Bold", fontSize=9.5,
                            leading=13.2, textColor=MUTED),
}


def paragraph(text, style):
    return Paragraph(escape(text), STYLES[style])


def records(lines):
    """Read each level-three heading and the paragraph below it."""
    rows = []
    for block in lines.strip().split("\n### "):
        heading, text = block.removeprefix("### ").split("\n", 1)
        rows.append((heading, " ".join(text.split())))
    return rows


def record_table(rows, width):
    table = Table(
        [(paragraph(label, "label"), paragraph(body, "row")) for label, body in rows],
        colWidths=[LABEL_WIDTH, width - LABEL_WIDTH],
        hAlign="LEFT",
    )
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, -1), 12),
        ("RIGHTPADDING", (1, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEABOVE", (0, 0), (-1, -1), 0.35, RULE),
    ]))
    return table


def prose(text):
    story = []
    for block in text.strip().split("\n\n"):
        if block.startswith("### "):
            heading, _, block = block[4:].partition("\n")
            story.append(paragraph(heading, "subhead"))
        if block:
            story.append(paragraph(block, "body"))
    return story


def build_story(source, width):
    story = []
    missions = 0
    for page in source.strip().split("\n---\n"):
        if story:
            story.append(PageBreak())
        for block in page.strip().split("\n## "):
            heading, _, text = block.strip().partition("\n")
            if heading.startswith("# "):
                story.extend([paragraph(COURSE, "course"),
                              paragraph(heading[2:], "title"), *prose(text)])
                continue
            heading = heading.removeprefix("## ")
            story.append(paragraph(heading, "section"))
            if heading.startswith("Mission "):
                rows = records(text)
                if tuple(label for label, _ in rows) != HEADINGS:
                    raise ValueError(f"Incorrect headings in {heading}")
                missions += 1
                story.append(record_table(rows, width))
            elif heading == "LLM log":
                introduction, detail = text.strip().split("\n### ", 1)
                story.extend(prose(introduction))
                story.append(record_table(records(detail), width))
            else:
                story.extend(prose(text))
    if missions != 5:
        raise ValueError("Expected five mission records")
    return story


def draw_page(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(MARGIN, 38, WIDTH - MARGIN, 38)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(MARGIN, 25, "The Doorbell's Ears  /  Team 28")
    canvas.drawRightString(WIDTH - MARGIN, 25, str(document.page))
    canvas.restoreState()


def main():
    document = SimpleDocTemplate(
        str(PDF), pagesize=A4, leftMargin=MARGIN - 6, rightMargin=MARGIN - 6,
        topMargin=41, bottomMargin=52, title=TITLE, author="Team 28",
        subject="AI255TBD Edge AI, Module 2 submission", invariant=True,
    )
    story = build_story(SOURCE.read_text(encoding="utf-8"), WIDTH - 2 * MARGIN)
    document.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    print(f"Built {PDF}")


if __name__ == "__main__":
    main()
