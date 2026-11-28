"""Convert the Markdown report to the single consolidated PDF the assignment asks for.

The Markdown file is the single source of truth; regenerate the PDF after every edit and never edit the PDF by hand.
Supports headings, paragraphs, bold, italic, inline code, links (clickable), bullet and numbered lists, tables,
fenced code blocks and local images with the alt text as the caption.

Usage: `uv run python -m tools.pyscripts.md_to_pdf reports/report.md reports/report.pdf`
"""

from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from markdown_it import MarkdownIt
from markdown_it.token import Token
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

FONT = "DejaVuSans"
FONT_BOLD = "DejaVuSans-Bold"
FONT_ITALIC = "DejaVuSans-Oblique"
FONT_BOLD_ITALIC = "DejaVuSans-BoldOblique"
FONT_MONO = "DejaVuSansMono"
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 2.0 * cm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN


def _register_fonts() -> None:
    """DejaVu ships with matplotlib, so the PDF can show characters such as the arrow and the greater-or-equal sign."""
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, filename in (
        (FONT, "DejaVuSans.ttf"),
        (FONT_BOLD, "DejaVuSans-Bold.ttf"),
        (FONT_ITALIC, "DejaVuSans-Oblique.ttf"),
        (FONT_BOLD_ITALIC, "DejaVuSans-BoldOblique.ttf"),
        (FONT_MONO, "DejaVuSansMono.ttf"),
    ):
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(folder / filename)))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=FONT_BOLD, italic=FONT_ITALIC, boldItalic=FONT_BOLD_ITALIC)


def _styles() -> dict[str, ParagraphStyle]:
    body = ParagraphStyle("body", fontName=FONT, fontSize=9.5, leading=13.5, spaceAfter=6)
    return {
        "body": body,
        # keepWithNext stops a heading being left alone at the bottom of a page.
        "h1": ParagraphStyle("h1", parent=body, fontName=FONT_BOLD, fontSize=20, leading=25, spaceAfter=10, keepWithNext=1),
        "h2": ParagraphStyle(
            "h2", parent=body, fontName=FONT_BOLD, fontSize=13.5, leading=18, spaceBefore=12, spaceAfter=6, keepWithNext=1
        ),
        "h3": ParagraphStyle(
            "h3", parent=body, fontName=FONT_BOLD, fontSize=11, leading=15, spaceBefore=8, spaceAfter=4, keepWithNext=1
        ),
        "cell": ParagraphStyle("cell", parent=body, fontSize=8, leading=10.5, spaceAfter=0),
        "cell_right": ParagraphStyle("cell_right", parent=body, fontSize=8, leading=10.5, spaceAfter=0, alignment=TA_RIGHT),
        "caption": ParagraphStyle("caption", parent=body, fontName=FONT_ITALIC, fontSize=8.5, leading=11, spaceAfter=10),
        "code": ParagraphStyle(
            "code", fontName=FONT_MONO, fontSize=8, leading=10.5, backColor=colors.whitesmoke, leftIndent=6
        ),
    }


def _inline(children: list[Token] | None) -> str:
    """Inline tokens to reportlab's mini-markup, escaping text so characters such as < and & stay literal."""
    parts: list[str] = []
    for token in children or []:
        kind = token.type
        if kind == "text":
            parts.append(escape(token.content))
        elif kind in ("softbreak",):
            parts.append(" ")
        elif kind == "hardbreak":
            parts.append("<br/>")
        elif kind == "code_inline":
            parts.append(f'<font name="{FONT_MONO}">{escape(token.content)}</font>')
        elif kind == "strong_open":
            parts.append("<b>")
        elif kind == "strong_close":
            parts.append("</b>")
        elif kind == "em_open":
            parts.append("<i>")
        elif kind == "em_close":
            parts.append("</i>")
        elif kind == "link_open":
            parts.append(f'<link href="{escape(token.attrGet("href") or "", {chr(34): "&quot;"})}" color="#1a4f9c">')
        elif kind == "link_close":
            parts.append("</link>")
    return "".join(parts)


def _find_close(tokens: list[Token], start: int) -> int:
    """Index of the token that closes the block opened at `start`."""
    depth = 0
    for index in range(start, len(tokens)):
        depth += tokens[index].nesting
        if depth == 0:
            return index
    raise ValueError("unbalanced Markdown tokens")


def _image(token: Token, base: Path, styles: dict[str, ParagraphStyle]) -> list:
    path = (base / (token.attrGet("src") or "")).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {token.attrGet('src')}")
    picture = Image(str(path))
    # Cap the height near 30% of the page so two figures can share a page instead of leaving large blank gaps.
    scale = min(1.0, (CONTENT_WIDTH * 0.92) / picture.imageWidth, (PAGE_HEIGHT * 0.30) / picture.imageHeight)
    picture.drawWidth, picture.drawHeight = picture.imageWidth * scale, picture.imageHeight * scale
    caption = Paragraph(escape(token.content), styles["caption"])
    return [KeepTogether([picture, Spacer(1, 3), caption])]


def _table(tokens: list[Token], styles: dict[str, ParagraphStyle]) -> Table:
    rows: list[list[Paragraph]] = []
    lengths: list[list[int]] = []
    in_header, cell_style = False, styles["cell"]
    for token in tokens:
        if token.type == "thead_open":
            in_header = True
        elif token.type == "thead_close":
            in_header = False
        elif token.type == "tr_open":
            rows.append([])
            lengths.append([])
        elif token.type in ("th_open", "td_open"):
            right = "right" in (token.attrGet("style") or "")
            cell_style = styles["cell_right"] if right else styles["cell"]
        elif token.type == "inline":
            text = _inline(token.children)
            rows[-1].append(Paragraph(f"<b>{text}</b>" if in_header else text, cell_style))
            lengths[-1].append(len(token.content))
    table = Table(rows, colWidths=_column_widths(lengths), repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ecf5")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa7b8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _column_widths(lengths: list[list[int]]) -> list[float]:
    """Share the page width by how much text each column holds, with limits so no column collapses or dominates."""
    sizes = [max(row[index] for row in lengths) for index in range(len(lengths[0]))]
    weights = [min(max(size, 10), 60) for size in sizes]  # floor of 10 characters keeps headers such as "WATCH" whole
    total = sum(weights)
    return [CONTENT_WIDTH * weight / total for weight in weights]


def _blocks(tokens: list[Token], base: Path, styles: dict[str, ParagraphStyle]) -> list:
    flowables: list = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.type == "heading_open":
            style = styles.get(token.tag, styles["h3"])
            flowables.append(Paragraph(_inline(tokens[index + 1].children), style))
            index += 3
        elif token.type == "paragraph_open":
            inline = tokens[index + 1]
            images = [child for child in inline.children or [] if child.type == "image"]
            if images and len(inline.children) == 1:
                flowables.extend(_image(images[0], base, styles))
            else:
                flowables.append(Paragraph(_inline(inline.children), styles["body"]))
            index += 3
        elif token.type in ("bullet_list_open", "ordered_list_open"):
            end = _find_close(tokens, index)
            items = []
            cursor = index + 1
            while cursor < end:
                close = _find_close(tokens, cursor)
                items.append(ListItem(_blocks(tokens[cursor + 1 : close], base, styles), leftIndent=14))
                cursor = close + 1
            kind = "1" if token.type == "ordered_list_open" else "bullet"
            flowables.append(ListFlowable(items, bulletType=kind, bulletFontName=FONT, bulletFontSize=9, leftIndent=16))
            index = end + 1
        elif token.type == "table_open":
            end = _find_close(tokens, index)
            flowables.extend([_table(tokens[index:end], styles), Spacer(1, 8)])
            index = end + 1
        elif token.type == "fence":
            block = Preformatted(token.content.rstrip("\n"), styles["code"])
            # A short command block stays on one page; a very long one may flow across pages.
            flowables.extend([KeepTogether([block]) if token.content.count("\n") <= 25 else block, Spacer(1, 6)])
            index += 1
        elif token.type == "hr":
            flowables.append(Spacer(1, 8))
            index += 1
        else:
            index += 1
    return _keep_headings_with_figures(flowables)


def _keep_headings_with_figures(flowables: list) -> list:
    """Glue a heading to the figure right after it, so the heading is never left alone at the foot of a page.

    `keepWithNext` is not enough: a figure is a KeepTogether block, which it does not look inside.
    """
    merged: list = []
    for item in flowables:
        previous = merged[-1] if merged else None
        if isinstance(item, KeepTogether) and isinstance(previous, Paragraph) and previous.style.name in ("h1", "h2", "h3"):
            merged[-1] = KeepTogether([previous, *item._content])
        else:
            merged.append(item)
    return merged


def _footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont(FONT, 8)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(PAGE_WIDTH - MARGIN, 1.1 * cm, f"Page {document.page}")
    canvas.restoreState()


def convert(source: str | Path, target: str | Path, author: str = "") -> Path:
    """Write `target` (PDF) from the Markdown file `source`; returns the target path. `author` fills the PDF metadata."""
    source_path = Path(source)
    _register_fonts()
    tokens = MarkdownIt("commonmark").enable("table").parse(source_path.read_text(encoding="utf-8"))
    title = next((tokens[i + 1].content for i, t in enumerate(tokens) if t.type == "heading_open" and t.tag == "h1"), "")
    story = _blocks(tokens, source_path.parent, _styles())
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(target_path),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=2 * cm,
        title=title,
        author=author,
    )
    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return target_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert the Markdown report to PDF.")
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--author", default="", help="author name for the PDF metadata")
    args = parser.parse_args(argv)
    print(f"wrote {convert(args.source, args.target, author=args.author)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
