from collections.abc import Iterator
import hashlib
from pathlib import Path, PurePosixPath
from typing import Any
import warnings
from zipfile import BadZipFile, ZipFile

import fitz
from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".pptx", *IMAGE_EXTENSIONS}
UNSUPPORTED_OFFICE_EXTENSIONS = {".doc", ".ppt", ".docm", ".pptm"}

_DOCX_MAIN_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument."
    "wordprocessingml.document.main+xml"
)
_PPTX_MAIN_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument."
    "presentationml.presentation.main+xml"
)
_MACRO_MARKERS = ("macroEnabled", "vbaProject.bin")
_MAX_OFFICE_UNCOMPRESSED_BYTES = 200 * 1024 * 1024


class UnsupportedDocumentTypeError(ValueError):
    """Raised when a known but unsupported document type is supplied."""


class InvalidDocumentError(ValueError):
    """Raised when the bytes do not match the selected native document type."""


class NoExtractableNativeTextError(ValueError):
    """Raised when a native-only document contains no useful searchable text."""


def validate_image_mime(extension: str, content_type: str | None) -> None:
    """Require the declared image MIME to agree with its selected extension."""
    expected = IMAGE_MIME_TYPES.get(extension.casefold())
    if expected is None:
        return
    if (content_type or "").casefold() != expected:
        raise InvalidDocumentError(
            f"{extension.upper()} uploads require Content-Type {expected}"
        )


def _image_signature_matches(path: Path, extension: str) -> bool:
    with path.open("rb") as source:
        header = source.read(8)
    if extension == ".png":
        return header == b"\x89PNG\r\n\x1a\n"
    return header.startswith(b"\xff\xd8\xff")


def extract_image(
    image_path: Path,
    document_id: str,
    filename: str,
    course: str | None,
    max_image_pixels: int,
    max_image_dimension: int,
) -> dict[str, Any]:
    """Validate a standalone image and describe its single logical unit."""
    extension = image_path.suffix.casefold()
    if extension not in IMAGE_EXTENSIONS:
        raise UnsupportedDocumentTypeError("Unsupported standalone image type")
    if not _image_signature_matches(image_path, extension):
        raise InvalidDocumentError(
            "The image signature does not match its filename extension"
        )

    expected_format = "PNG" if extension == ".png" else "JPEG"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(image_path) as image:
                decoded_format = image.format
                width, height = image.size
                if decoded_format != expected_format:
                    raise InvalidDocumentError(
                        "The decoded image format does not match its extension"
                    )
                if width <= 0 or height <= 0:
                    raise InvalidDocumentError(
                        "The image dimensions must be positive"
                    )
                if (
                    width > max_image_dimension
                    or height > max_image_dimension
                    or width * height > max_image_pixels
                ):
                    raise InvalidDocumentError(
                        "The image exceeds the safe dimension or pixel limit"
                    )
                image.verify()
            # verify() deliberately invalidates the decoder. Reopen and fully
            # load to detect truncated data that has a valid-looking header.
            with Image.open(image_path) as decoded:
                if decoded.format != expected_format:
                    raise InvalidDocumentError(
                        "The decoded image format does not match its extension"
                    )
                decoded.load()
    except InvalidDocumentError:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as error:
        raise InvalidDocumentError(
            "The image is corrupt, truncated, or unsafe to decode"
        ) from error

    file_type = "png" if extension == ".png" else "jpeg"
    content_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    unit = {
        "unit_number": 1,
        "citation_unit": "image",
        "page_number": None,
        "text": "",
        "character_count": 0,
        "extraction_status": "needs_vision",
    }
    extraction = _base_extraction(
        document_id=document_id,
        filename=filename,
        course=course,
        file_type=file_type,
        citation_unit="image",
        units=[unit],
        warning="Standalone image requires Vision before it is searchable.",
        visual_object_count=1,
    )
    extraction.update(
        {
            "status": "needs_vision",
            "original_extension": extension,
            "image_mime_type": IMAGE_MIME_TYPES[extension],
            "image_width": width,
            "image_height": height,
            "image_pixel_count": width * height,
            "content_hash": content_hash,
            "native_text_character_count": 0,
        }
    )
    return extraction


def _normalized_text(value: str) -> str:
    return "\n".join(
        line.rstrip()
        for line in value.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    ).strip()


def _base_extraction(
    *,
    document_id: str,
    filename: str,
    course: str | None,
    file_type: str,
    citation_unit: str,
    units: list[dict[str, Any]],
    warning: str | None = None,
    visual_object_count: int = 0,
) -> dict[str, Any]:
    total_characters = sum(len(unit["text"]) for unit in units)
    return {
        "document_id": document_id,
        "filename": filename,
        "course": course,
        "file_type": file_type,
        "status": "extracted_with_warnings" if warning else "extracted",
        "citation_unit": citation_unit,
        "total_units": len(units),
        "total_characters": total_characters,
        "warning": warning,
        "visual_object_count": visual_object_count,
        "office_visual_processing": False,
        "units": units,
    }


def extract_pdf(
    pdf_path: Path,
    document_id: str,
    filename: str,
    course: str | None,
    low_text_threshold: int,
) -> dict[str, Any]:
    if b"%PDF-" not in pdf_path.read_bytes()[:1024]:
        raise InvalidDocumentError("The upload is not a valid PDF")

    pages = []
    low_text_pages = []
    empty_pages = []
    text_pages = 0
    total_characters = 0

    with fitz.open(pdf_path) as document:
        if document.needs_pass:
            raise InvalidDocumentError("Encrypted PDFs are not supported")
        if document.page_count == 0:
            raise InvalidDocumentError("The PDF contains no pages")

        for page_index, page in enumerate(document, start=1):
            text = page.get_text("text", sort=True)
            character_count = len(text)
            non_whitespace_count = len("".join(text.split()))

            if non_whitespace_count == 0:
                extraction_status = "empty"
                empty_pages.append(page_index)
            elif character_count < low_text_threshold:
                extraction_status = "low_text"
                low_text_pages.append(page_index)
            else:
                extraction_status = "text"
                text_pages += 1

            total_characters += character_count
            pages.append(
                {
                    "page_number": page_index,
                    "unit_number": page_index,
                    "citation_unit": "page",
                    "text": text,
                    "character_count": character_count,
                    "extraction_status": extraction_status,
                }
            )

    if empty_pages:
        status = "needs_ocr"
        warning = "One or more pages contain no extractable text."
    elif low_text_pages:
        status = "extracted_with_warnings"
        warning = "One or more pages contain little extractable text."
    else:
        status = "extracted"
        warning = None

    return {
        "document_id": document_id,
        "filename": filename,
        "course": course,
        "file_type": "pdf",
        "citation_unit": "page",
        "status": status,
        "total_pages": len(pages),
        "total_units": len(pages),
        "text_pages": text_pages,
        "low_text_pages": low_text_pages,
        "empty_pages": empty_pages,
        "total_characters": total_characters,
        "warning": warning,
        "visual_object_count": 0,
        "office_visual_processing": False,
        "pages": pages,
    }


def extract_text(
    text_path: Path,
    document_id: str,
    filename: str,
    course: str | None,
) -> dict[str, Any]:
    try:
        raw = text_path.read_bytes()
        if b"\x00" in raw:
            raise UnicodeDecodeError("utf-8", raw, 0, 1, "NUL byte")
        text = _normalized_text(raw.decode("utf-8"))
    except UnicodeDecodeError as error:
        raise InvalidDocumentError("Text uploads must be valid UTF-8") from error
    if not text:
        raise NoExtractableNativeTextError(
            "The text document contains no extractable native text"
        )
    unit = {
        "unit_number": 1,
        "citation_unit": "section",
        "section_heading": None,
        "page_number": None,
        "text": text,
        "character_count": len(text),
        "extraction_status": "text",
    }
    return _base_extraction(
        document_id=document_id,
        filename=filename,
        course=course,
        file_type="txt",
        citation_unit="section",
        units=[unit],
    )


def _validate_office_package(path: Path, file_type: str) -> None:
    expected_part = (
        "word/document.xml" if file_type == "docx" else "ppt/presentation.xml"
    )
    expected_content_type = (
        _DOCX_MAIN_CONTENT_TYPE
        if file_type == "docx"
        else _PPTX_MAIN_CONTENT_TYPE
    )
    try:
        with ZipFile(path) as package:
            names = set(package.namelist())
            for member in package.infolist():
                pure_path = PurePosixPath(member.filename)
                if (
                    pure_path.is_absolute()
                    or ".." in pure_path.parts
                    or "\\" in member.filename
                ):
                    raise InvalidDocumentError(
                        "The Office package contains unsafe entries"
                    )
            uncompressed_size = sum(member.file_size for member in package.infolist())
            if uncompressed_size > _MAX_OFFICE_UNCOMPRESSED_BYTES:
                raise InvalidDocumentError(
                    "The Office package expands beyond the safe processing limit"
                )
            if (
                "[Content_Types].xml" not in names
                or "_rels/.rels" not in names
                or expected_part not in names
            ):
                raise InvalidDocumentError(
                    f"The upload is not a valid {file_type.upper()} package"
                )
            content_types = package.read("[Content_Types].xml").decode(
                "utf-8",
                errors="strict",
            )
            if any(marker in content_types for marker in _MACRO_MARKERS) or any(
                name.casefold().endswith("vbaproject.bin") for name in names
            ):
                raise UnsupportedDocumentTypeError(
                    "Macro-enabled Office documents are not supported"
                )
            if expected_content_type not in content_types:
                raise InvalidDocumentError(
                    f"The upload does not match the .{file_type} extension"
                )
    except UnsupportedDocumentTypeError:
        raise
    except InvalidDocumentError:
        raise
    except (BadZipFile, KeyError, UnicodeDecodeError, OSError) as error:
        raise InvalidDocumentError(
            f"The upload is not a readable {file_type.upper()} package"
        ) from error


def _iter_docx_blocks(document: DocxDocument) -> Iterator[Paragraph | Table]:
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _docx_table_text(table: Table) -> str:
    rows = []
    for row_number, row in enumerate(table.rows, start=1):
        cells = [
            " ".join(_normalized_text(cell.text).split())
            for cell in row.cells
        ]
        rows.append(f"Table row {row_number}: " + " | ".join(cells))
    return "\n".join(rows)


def _is_heading(paragraph: Paragraph) -> bool:
    style_name = getattr(paragraph.style, "name", "") or ""
    return style_name.casefold().startswith("heading")


def extract_docx(
    docx_path: Path,
    document_id: str,
    filename: str,
    course: str | None,
) -> dict[str, Any]:
    _validate_office_package(docx_path, "docx")
    try:
        document = Document(docx_path)
    except Exception as error:
        raise InvalidDocumentError("The DOCX document is unreadable") from error

    sections: list[dict[str, Any]] = []
    current_heading: str | None = None
    current_parts: list[str] = []

    def emit_section() -> None:
        nonlocal current_heading, current_parts
        text = "\n\n".join(part for part in current_parts if part).strip()
        if not text:
            return
        section_number = len(sections) + 1
        sections.append(
            {
                "unit_number": section_number,
                "citation_unit": "section",
                "section_heading": current_heading,
                "page_number": None,
                "text": text,
                "character_count": len(text),
                "extraction_status": "text",
            }
        )
        current_parts = []

    for block in _iter_docx_blocks(document):
        if isinstance(block, Paragraph):
            text = _normalized_text(block.text)
            if not text:
                continue
            if _is_heading(block):
                emit_section()
                current_heading = text
                current_parts = [text]
            else:
                current_parts.append(text)
        else:
            table_text = _docx_table_text(block)
            if table_text:
                current_parts.append(table_text)
    emit_section()

    visual_object_count = len(
        document.element.body.xpath(".//w:drawing | .//w:pict")
    )
    if not sections:
        raise NoExtractableNativeTextError(
            "The Office document contains no extractable native text; "
            "Office-image Vision is not currently enabled"
        )
    warning = None
    if visual_object_count:
        warning = (
            f"{visual_object_count} Office visual object(s) were not processed; "
            "Office-image Vision is not currently enabled."
        )
    return _base_extraction(
        document_id=document_id,
        filename=filename,
        course=course,
        file_type="docx",
        citation_unit="section",
        units=sections,
        warning=warning,
        visual_object_count=visual_object_count,
    )


def _clean_pptx_paragraph_text(paragraph: Any) -> str:
    text = " ".join(str(paragraph.text).split())
    if not text:
        return ""
    indentation = "  " * int(getattr(paragraph, "level", 0))
    return f"{indentation}- {text}"


def _pptx_table_text(table: Any) -> str:
    rows = []
    for row_number, row in enumerate(table.rows, start=1):
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        rows.append(f"Table row {row_number}: " + " | ".join(cells))
    return "\n".join(rows)


def _chart_text(chart: Any) -> list[str]:
    lines: list[str] = []
    try:
        if chart.has_title:
            title = _normalized_text(chart.chart_title.text_frame.text)
            if title:
                lines.append(f"Chart title: {title}")
    except (AttributeError, ValueError):
        pass
    try:
        plots = list(chart.plots)
        categories = list(plots[0].categories) if plots else []
        labels = [
            " ".join(str(getattr(category, "label", category)).split())
            for category in categories
        ]
        if labels:
            lines.append("Chart categories: " + " | ".join(labels))
    except (AttributeError, TypeError, ValueError):
        pass
    try:
        for series in chart.series:
            name = " ".join(str(series.name or "Unnamed series").split())
            values = " | ".join(str(value) for value in series.values)
            lines.append(f"Chart series {name}: {values}")
    except (AttributeError, TypeError, ValueError):
        pass
    return lines


def _shape_native_text(shape: Any) -> list[str]:
    if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.GROUP:
        return [
            text
            for child in shape.shapes
            for text in _shape_native_text(child)
        ]
    if getattr(shape, "has_table", False):
        table_text = _pptx_table_text(shape.table)
        return [table_text] if table_text else []
    if getattr(shape, "has_chart", False):
        return _chart_text(shape.chart)
    if getattr(shape, "has_text_frame", False):
        return [
            text
            for paragraph in shape.text_frame.paragraphs
            if (text := _clean_pptx_paragraph_text(paragraph))
        ]
    return []


def _unsupported_pptx_visual_count(shape: Any) -> int:
    if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.GROUP:
        return sum(_unsupported_pptx_visual_count(child) for child in shape.shapes)
    unsupported_names = {
        "CANVAS",
        "DIAGRAM",
        "EMBEDDED_OLE_OBJECT",
        "IGX_GRAPHIC",
        "INK",
        "LINKED_OLE_OBJECT",
        "LINKED_PICTURE",
        "MEDIA",
        "OLE_CONTROL_OBJECT",
        "PICTURE",
        "WEB_VIDEO",
    }
    unsupported_types = {
        member
        for name, member in MSO_SHAPE_TYPE.__members__.items()
        if name in unsupported_names
    }
    if getattr(shape, "shape_type", None) in unsupported_types:
        return 1
    return 0


def extract_pptx(
    pptx_path: Path,
    document_id: str,
    filename: str,
    course: str | None,
) -> dict[str, Any]:
    _validate_office_package(pptx_path, "pptx")
    try:
        presentation = Presentation(pptx_path)
    except Exception as error:
        raise InvalidDocumentError("The PPTX presentation is unreadable") from error

    slides: list[dict[str, Any]] = []
    visual_object_count = 0
    for slide_number, slide in enumerate(presentation.slides, start=1):
        title_shape = slide.shapes.title
        title = (
            _normalized_text(title_shape.text)
            if title_shape is not None and getattr(title_shape, "has_text_frame", False)
            else ""
        )
        parts = [title] if title else []
        for shape in slide.shapes:
            visual_object_count += _unsupported_pptx_visual_count(shape)
            if title_shape is not None and shape._element is title_shape._element:
                continue
            parts.extend(_shape_native_text(shape))
        text = "\n\n".join(part for part in parts if part).strip()
        slides.append(
            {
                "unit_number": slide_number,
                "slide_number": slide_number,
                "citation_unit": "slide",
                "slide_title": title or None,
                "page_number": None,
                "text": text,
                "character_count": len(text),
                "extraction_status": "text" if text else "empty",
            }
        )

    if not any(slide["text"].strip() for slide in slides):
        raise NoExtractableNativeTextError(
            "The Office document contains no extractable native text; "
            "Office-image Vision is not currently enabled"
        )
    warning = None
    if visual_object_count:
        warning = (
            f"{visual_object_count} Office visual object(s) were not processed; "
            "Office-image Vision is not currently enabled."
        )
    return _base_extraction(
        document_id=document_id,
        filename=filename,
        course=course,
        file_type="pptx",
        citation_unit="slide",
        units=slides,
        warning=warning,
        visual_object_count=visual_object_count,
    )


def extract_native_document(
    *,
    path: Path,
    document_id: str,
    filename: str,
    course: str | None,
    low_text_threshold: int,
    max_image_pixels: int = 25_000_000,
    max_image_dimension: int = 10_000,
) -> dict[str, Any]:
    extension = path.suffix.casefold()
    if extension == ".pdf":
        return extract_pdf(
            pdf_path=path,
            document_id=document_id,
            filename=filename,
            course=course,
            low_text_threshold=low_text_threshold,
        )
    if extension == ".txt":
        return extract_text(path, document_id, filename, course)
    if extension == ".docx":
        return extract_docx(path, document_id, filename, course)
    if extension == ".pptx":
        return extract_pptx(path, document_id, filename, course)
    if extension in IMAGE_EXTENSIONS:
        return extract_image(
            image_path=path,
            document_id=document_id,
            filename=filename,
            course=course,
            max_image_pixels=max_image_pixels,
            max_image_dimension=max_image_dimension,
        )
    if extension in UNSUPPORTED_OFFICE_EXTENSIONS:
        raise UnsupportedDocumentTypeError(
            "Legacy and macro-enabled Office formats are not supported"
        )
    raise UnsupportedDocumentTypeError(
        "Supported upload formats are PDF, UTF-8 TXT, DOCX, PPTX, PNG, and JPEG"
    )
