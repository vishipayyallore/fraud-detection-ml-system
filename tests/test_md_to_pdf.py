"""Tests for the Markdown-to-PDF tool that builds the single consolidated report."""

from pathlib import Path

import pytest
from pypdf import PdfReader

from tools.pyscripts.md_to_pdf import convert


def make_png(path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(3, 2))
    axis.plot([0, 1], [0, 1])
    figure.savefig(path)
    plt.close(figure)
    return path


def build(tmp_path: Path, markdown: str) -> PdfReader:
    source = tmp_path / "report.md"
    source.write_text(markdown, encoding="utf-8")
    target = tmp_path / "report.pdf"
    convert(source, target)
    return PdfReader(str(target))


def text_of(reader: PdfReader) -> str:
    return "\n".join(page.extract_text() for page in reader.pages)


def test_headings_and_paragraphs_appear_in_the_pdf(tmp_path: Path):
    reader = build(tmp_path, "# Title\n\nIntro paragraph.\n\n## Section one\n\nBody text here.\n")
    text = text_of(reader)
    assert "Title" in text and "Section one" in text and "Body text here." in text


def test_a_link_becomes_a_clickable_annotation(tmp_path: Path):
    reader = build(tmp_path, "# T\n\nSee [the repository](https://example.com/repo) now.\n")
    uris = [
        annotation.get_object().get("/A", {}).get("/URI")
        for page in reader.pages
        for annotation in (page.get("/Annots") or [])
    ]
    assert "https://example.com/repo" in uris


def test_a_table_is_rendered_with_header_and_cells(tmp_path: Path):
    reader = build(tmp_path, "# T\n\n| Model | PR-AUC |\n| --- | ---: |\n| LightGBM | 0.72 |\n| Logistic | 0.76 |\n")
    text = text_of(reader)
    assert "Model" in text and "PR-AUC" in text and "LightGBM" in text and "0.76" in text


def test_a_local_image_is_embedded(tmp_path: Path):
    make_png(tmp_path / "figure.png")
    reader = build(tmp_path, "# T\n\n![Figure 1. A line](figure.png)\n")
    assert sum(len(page.images) for page in reader.pages) == 1
    assert "Figure 1. A line" in text_of(reader)


def test_a_missing_image_is_an_error(tmp_path: Path):
    source = tmp_path / "report.md"
    source.write_text("# T\n\n![x](nowhere.png)\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="nowhere.png"):
        convert(source, tmp_path / "out.pdf")


def test_a_heading_is_never_left_alone_at_the_bottom_of_a_page_before_a_figure(tmp_path: Path):
    # Found in the generated report: a heading at the foot of a page with its figure on the next page.
    figure = make_png(tmp_path / "figure.png")
    assert figure.is_file()
    for filler in range(14, 44, 2):  # slides the heading through every position near the foot of a page
        body = "\n\n".join(f"Paragraph {number}. " + "word " * 60 for number in range(filler))
        reader = build(tmp_path, f"# Title\n\n{body}\n\n## Section with a figure\n\n![Figure 1. A line](figure.png)\n")
        heading_page = next(i for i, page in enumerate(reader.pages) if "Section with a figure" in page.extract_text())
        assert len(reader.pages[heading_page].images) == 1, f"heading and figure are on different pages (filler {filler})"


def test_a_short_code_block_is_never_split_across_two_pages(tmp_path: Path):
    code = "\n".join(f"command-line-{number} --option" for number in range(1, 9))
    for filler in range(14, 44, 2):
        body = "\n\n".join(f"Paragraph {number}. " + "word " * 60 for number in range(filler))
        reader = build(tmp_path, f"# Title\n\n{body}\n\n```bash\n{code}\n```\n")
        pages = [i for i, page in enumerate(reader.pages) for line in (1, 8) if f"command-line-{line} " in page.extract_text()]
        assert len(set(pages)) == 1, f"the code block is split (filler {filler})"


def test_the_pdf_author_is_set_when_given(tmp_path: Path):
    source = tmp_path / "report.md"
    source.write_text("# T\n\nBody.\n", encoding="utf-8")
    convert(source, tmp_path / "out.pdf", author="Swamy P K")
    assert PdfReader(str(tmp_path / "out.pdf")).metadata.author == "Swamy P K"


def test_a_long_document_paginates_and_numbers_its_pages(tmp_path: Path):
    body = "\n\n".join(f"Paragraph {number}. " + "word " * 120 for number in range(60))
    reader = build(tmp_path, f"# Long\n\n{body}\n")
    assert len(reader.pages) > 2
    assert "Page 2" in reader.pages[1].extract_text()


def test_special_and_unicode_characters_survive(tmp_path: Path):
    reader = build(tmp_path, "# T\n\nRecall ≥ 0.75 and a < b & c, then → next. Use `x < y` inline.\n")
    text = text_of(reader)
    assert "≥" in text and "a < b & c" in text and "x < y" in text


def test_lists_and_code_blocks_are_rendered(tmp_path: Path):
    reader = build(tmp_path, "# T\n\n- first item\n- second item\n\n1. step one\n2. step two\n\n```bash\nuv run pytest\n```\n")
    text = text_of(reader)
    assert "first item" in text and "step two" in text and "uv run pytest" in text


def test_bold_and_italic_text_keep_their_words(tmp_path: Path):
    reader = build(tmp_path, "# T\n\nA **bold claim** and an *italic aside*.\n")
    text = text_of(reader)
    assert "bold claim" in text and "italic aside" in text
