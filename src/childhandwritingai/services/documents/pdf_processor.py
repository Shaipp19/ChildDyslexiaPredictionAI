"""PDF page extraction and rendering with explicit scanned-page OCR fallback."""

import logging
from collections.abc import Callable, Collection
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pymupdf as fitz
from PIL import Image, UnidentifiedImageError

from childhandwritingai.core.config import settings
from childhandwritingai.core.exceptions import ApplicationError

logger = logging.getLogger(__name__)
PageOCR = Callable[[Image.Image], str]
PageNumberOCR = Callable[[Image.Image, int], str]


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be safely opened, rendered, or OCRed."""


@dataclass(frozen=True)
class PDFPage:
    """Ordered text and rendered-image data for one source PDF page."""

    page_number: int
    embedded_text: str
    extracted_text: str
    text_blocks: tuple[str, ...]
    text_source: str
    page_image_path: Path
    width: int
    height: int
    rotation: int
    is_scanned: bool


@dataclass(frozen=True)
class PDFProcessingResult:
    """Page-ordered result from processing a complete PDF document."""

    page_count: int
    pages: tuple[PDFPage, ...]
    has_mixed_content: bool


def process_pdf(
    pdf_path: Path,
    output_dir: Path,
    *,
    ocr_page: PageOCR | None = None,
    ocr_page_with_number: PageNumberOCR | None = None,
    ocr_page_numbers: Collection[int] | None = None,
    render_dpi: int | None = None,
    max_pages: int | None = None,
) -> PDFProcessingResult:
    """Extract embedded text and render pages, OCRing only pages without text."""
    pdf_path = Path(pdf_path)
    dpi = render_dpi or settings.pdf_render_dpi
    page_limit = max_pages or settings.max_pdf_pages
    try:
        document = fitz.open(pdf_path)
    except (fitz.FileDataError, fitz.EmptyFileError, OSError, RuntimeError, ValueError) as error:
        raise PDFProcessingError("The uploaded file is not a valid PDF.") from error

    with document:
        if document.is_encrypted:
            if not document.authenticate(""):
                raise PDFProcessingError("Password-protected PDFs are not supported.")
        if document.page_count == 0:
            raise PDFProcessingError("The PDF contains no pages.")
        if document.page_count > page_limit:
            raise PDFProcessingError(
                f"The PDF exceeds the configured page limit of {page_limit}."
            )

        pages_dir = Path(output_dir)
        try:
            pages_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            logger.exception("Could not create PDF page output directory %s", pages_dir)
            raise PDFProcessingError("PDF page images could not be saved.") from error

        pages: list[PDFPage] = []
        for index, page in enumerate(document):
            page_number = index + 1
            embedded_text = page.get_text("text", sort=True).strip()
            text_blocks = _extract_text_blocks(page, embedded_text)
            is_scanned = not bool(embedded_text)
            ocr_allowed = (
                ocr_page_numbers is None or page_number in ocr_page_numbers
            )
            has_embedded_images = bool(page.get_images())
            should_ocr = ocr_allowed and (
                is_scanned
                or (
                    ocr_page_numbers is not None
                    and page_number in ocr_page_numbers
                    and has_embedded_images
                )
            )
            rendered = page.get_pixmap(
                matrix=fitz.Matrix(dpi / 72, dpi / 72),
                alpha=False,
                annots=True,
            )
            try:
                page_image = Image.open(BytesIO(rendered.tobytes("png"))).convert("RGB")
            except (OSError, UnidentifiedImageError) as error:
                raise PDFProcessingError(
                    f"PDF page {page_number} could not be rendered."
                ) from error

            image_path = pages_dir / f"page_{page_number:03}.png"
            try:
                page_image.save(image_path, format="PNG")
            except OSError as error:
                logger.exception("Could not save rendered PDF page %s", page_number)
                raise PDFProcessingError(
                    f"PDF page {page_number} could not be saved."
                ) from error

            if should_ocr:
                try:
                    if ocr_page_with_number is not None:
                        extracted_text = ocr_page_with_number(
                            page_image, page_number
                        )
                    elif ocr_page is not None:
                        extracted_text = ocr_page(page_image)
                    else:
                        raise PDFProcessingError(
                            f"PDF page {page_number} is scanned, but no OCR fallback is configured."
                        )
                except ApplicationError:
                    raise
                except PDFProcessingError:
                    raise
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    logger.exception("OCR fallback failed for PDF page %s", page_number)
                    raise PDFProcessingError(
                        f"OCR fallback failed for scanned PDF page {page_number}."
                    ) from error
                if not isinstance(extracted_text, str):
                    raise PDFProcessingError(
                        f"OCR fallback returned invalid text for PDF page {page_number}."
                    )
                extracted_text = extracted_text.strip()
                if is_scanned:
                    text_blocks = tuple(
                        block.strip()
                        for block in extracted_text.splitlines()
                        if block.strip()
                    )
                    text_source = "ocr" if extracted_text else "none"
                else:
                    extracted_text = embedded_text
                    text_source = "embedded"
            elif is_scanned:
                extracted_text = ""
                text_blocks = ()
                text_source = "skipped"
            else:
                extracted_text = embedded_text
                text_source = "embedded"

            pages.append(
                PDFPage(
                    page_number=page_number,
                    embedded_text=embedded_text,
                    extracted_text=extracted_text,
                    text_blocks=text_blocks,
                    text_source=text_source,
                    page_image_path=image_path,
                    width=page_image.width,
                    height=page_image.height,
                    rotation=page.rotation,
                    is_scanned=is_scanned,
                )
            )

    sources = {page.text_source for page in pages}
    return PDFProcessingResult(
        page_count=len(pages),
        pages=tuple(pages),
        has_mixed_content="embedded" in sources and "ocr" in sources,
    )


def _extract_text_blocks(page: fitz.Page, embedded_text: str) -> tuple[str, ...]:
    """Return non-empty embedded text blocks in reading order."""
    blocks = tuple(
        block[4].strip()
        for block in page.get_text("blocks", sort=True)
        if len(block) > 6 and block[6] == 0 and block[4].strip()
    )
    return blocks or ((embedded_text,) if embedded_text else ())
