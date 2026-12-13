"""Tests for mixed-source PDF page extraction and rendering."""

from pathlib import Path

import pymupdf as fitz
import pytest
from PIL import Image

from childhandwritingai.services.documents.pdf_processor import (
    PDFPageFailure,
    PDFProcessingError,
    RenderedPDFPage,
    iter_pdf_pages,
    process_pdf,
)


def _create_pdf(path: Path, pages: list[tuple[str, bool, int]]) -> None:
    """Create pages with embedded text or an image-only scan."""
    document = fitz.open()
    for text, scanned, rotation in pages:
        page = document.new_page(width=420, height=300)
        if scanned:
            page.insert_image(
                page.rect,
                stream=_text_image_bytes("Scanned page pixels"),
            )
        elif text:
            page.insert_text((48, 72), text)
        if rotation:
            page.set_rotation(rotation)
    document.save(path)
    document.close()


def _text_image_bytes(text: str) -> bytes:
    """Make a small raster page for scanned-PDF tests."""
    from io import BytesIO

    from PIL import ImageDraw

    image = Image.new("RGB", (840, 600), "white")
    ImageDraw.Draw(image).text((60, 80), text, fill="black")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_extracts_embedded_text_and_renders_pdf_page(tmp_path) -> None:
    """Digitally generated text is extracted without invoking OCR."""
    pdf_path = tmp_path / "digital.pdf"
    _create_pdf(pdf_path, [("Reference sentence.", False, 0)])

    result = process_pdf(pdf_path, tmp_path / "rendered")

    assert result.page_count == 1
    assert result.has_mixed_content is False
    assert result.pages[0].page_number == 1
    assert result.pages[0].text_source == "embedded"
    assert result.pages[0].extracted_text == "Reference sentence."
    assert result.pages[0].page_image_path.is_file()
    assert result.pages[0].width > 0
    assert result.pages[0].height > 0


def test_scanned_page_uses_injected_ocr_fallback(tmp_path) -> None:
    """A raster-only page is OCRed and records the source of extracted text."""
    pdf_path = tmp_path / "scan.pdf"
    _create_pdf(pdf_path, [("", True, 0)])
    received_images: list[Image.Image] = []

    def recognize(image: Image.Image) -> str:
        received_images.append(image)
        return "Printed prompt from scan"

    result = process_pdf(pdf_path, tmp_path / "rendered", ocr_page=recognize)

    assert len(received_images) == 1
    assert result.pages[0].is_scanned is True
    assert result.pages[0].text_source == "ocr"
    assert result.pages[0].extracted_text == "Printed prompt from scan"


def test_mixed_pdf_preserves_page_order_and_rotation(tmp_path) -> None:
    """Embedded and scanned pages stay ordered, including rotated pages."""
    pdf_path = tmp_path / "mixed.pdf"
    _create_pdf(
        pdf_path,
        [
            ("First digital page", False, 0),
            ("", True, 0),
            ("Last rotated page", False, 90),
        ],
    )

    result = process_pdf(
        pdf_path,
        tmp_path / "rendered",
        ocr_page=lambda image: "Middle scanned page",
    )

    assert result.page_count == 3
    assert result.has_mixed_content is True
    assert [page.page_number for page in result.pages] == [1, 2, 3]
    assert [page.extracted_text for page in result.pages] == [
        "First digital page",
        "Middle scanned page",
        "Last rotated page",
    ]
    assert result.pages[2].rotation == 90
    assert result.pages[2].height > result.pages[2].width


def test_ocr_page_filter_skips_non_task_pages(tmp_path) -> None:
    """The assessment pipeline can leave consent and researcher pages un-OCRed."""
    pdf_path = tmp_path / "booklet.pdf"
    _create_pdf(pdf_path, [("", True, 0) for _ in range(9)])
    recognized_pages: list[int] = []

    def recognize(image: Image.Image, page_number: int) -> str:
        recognized_pages.append(page_number)
        return f"Task page {page_number}"

    result = process_pdf(
        pdf_path,
        tmp_path / "rendered",
        ocr_page_with_number=recognize,
        ocr_page_numbers=range(1, 7),
    )

    assert recognized_pages == [1, 2, 3, 4, 5, 6]
    assert [page.text_source for page in result.pages[6:]] == [
        "skipped",
        "skipped",
        "skipped",
    ]
    assert [page.extracted_text for page in result.pages[6:]] == ["", "", ""]


def test_assessment_filter_ocr_processes_image_content_on_text_pages(
    tmp_path,
) -> None:
    """Task pages with printed text plus image answers still reach OCR."""
    pdf_path = tmp_path / "mixed-assessment.pdf"
    document = fitz.open()
    for page_number in range(1, 10):
        page = document.new_page(width=420, height=300)
        page.insert_text((48, 48), f"Part {page_number} task heading")
        if page_number <= 6:
            page.insert_image(
                fitz.Rect(48, 80, 320, 220),
                stream=_text_image_bytes(f"Image answer {page_number}"),
            )
    document.save(pdf_path)
    document.close()
    recognized_pages: list[int] = []

    def recognize(image: Image.Image, page_number: int) -> str:
        recognized_pages.append(page_number)
        return f"Raw OCR page {page_number}"

    result = process_pdf(
        pdf_path,
        tmp_path / "rendered",
        ocr_page_with_number=recognize,
        ocr_page_numbers=range(1, 7),
    )

    assert recognized_pages == [1, 2, 3, 4, 5, 6]
    assert [page.extracted_text for page in result.pages[:6]] == [
        f"Part {page_number} task heading"
        for page_number in range(1, 7)
    ]
    assert all(page.text_source == "embedded" for page in result.pages[:6])
    assert [page.text_source for page in result.pages[6:]] == [
        "embedded",
        "embedded",
        "embedded",
    ]


def test_invalid_pdf_and_missing_scanned_ocr_are_explicit(tmp_path) -> None:
    """Invalid PDFs and unavailable OCR fallbacks fail instead of guessing."""
    invalid_path = tmp_path / "invalid.pdf"
    invalid_path.write_bytes(b"not a PDF")
    with pytest.raises(PDFProcessingError, match="valid PDF"):
        process_pdf(invalid_path, tmp_path / "invalid-render")

    scanned_path = tmp_path / "scan.pdf"
    _create_pdf(scanned_path, [("", True, 0)])
    with pytest.raises(PDFProcessingError, match="OCR fallback"):
        process_pdf(scanned_path, tmp_path / "scan-render")


def test_page_limit_is_enforced(tmp_path) -> None:
    """Excessively long PDFs are rejected before rendering all pages."""
    pdf_path = tmp_path / "long.pdf"
    _create_pdf(pdf_path, [("One", False, 0), ("Two", False, 0)])

    with pytest.raises(PDFProcessingError, match="page limit"):
        process_pdf(pdf_path, tmp_path / "rendered", max_pages=1)


def test_page_iterator_renders_only_selected_pages_and_releases_previous_image(
    tmp_path,
) -> None:
    """The assessment iterator does not render excluded pages or retain old images."""
    pdf_path = tmp_path / "nine-pages.pdf"
    _create_pdf(pdf_path, [(f"Page {page}", False, 0) for page in range(1, 10)])
    observed_page_counts: list[int] = []
    iterator = iter_pdf_pages(
        pdf_path,
        tmp_path / "rendered",
        max_rendered_pages=6,
        render_dpi=120,
        on_document_open=observed_page_counts.append,
    )

    first = next(iterator)
    assert isinstance(first, RenderedPDFPage)
    assert first.page.page_number == 1
    assert first.page.width == 700

    second = next(iterator)
    assert isinstance(second, RenderedPDFPage)
    with pytest.raises(ValueError, match="closed"):
        first.image.getpixel((0, 0))
    assert first._pixmap is None
    assert second.page.page_number == 2

    pages = [second.page.page_number]
    for item in iterator:
        assert isinstance(item, RenderedPDFPage)
        pages.append(item.page.page_number)

    assert observed_page_counts == [9]
    assert pages == [2, 3, 4, 5, 6]
    assert sorted(path.name for path in (tmp_path / "rendered").glob("*.png")) == [
        f"page_{page:03}.png" for page in range(1, 7)
    ]


def test_page_iterator_reports_render_failure_and_continues(tmp_path, monkeypatch) -> None:
    """One bad page yields a page-local error and later pages still render."""
    pdf_path = tmp_path / "three-pages.pdf"
    _create_pdf(pdf_path, [(f"Page {page}", False, 0) for page in range(1, 4)])
    original_get_pixmap = fitz.Page.get_pixmap

    def fail_second_page(page, *args, **kwargs):
        if page.number == 1:
            raise RuntimeError("simulated render failure")
        return original_get_pixmap(page, *args, **kwargs)

    monkeypatch.setattr(fitz.Page, "get_pixmap", fail_second_page)
    results = list(
        iter_pdf_pages(
            pdf_path,
            tmp_path / "rendered",
            max_rendered_pages=3,
            render_dpi=120,
        )
    )

    assert isinstance(results[0], RenderedPDFPage)
    assert isinstance(results[1], PDFPageFailure)
    assert results[1].page_number == 2
    assert isinstance(results[2], RenderedPDFPage)
    assert results[2].page.page_number == 3
