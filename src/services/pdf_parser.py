import logging
from importlib.metadata import version
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DocItemLabel, DoclingDocument, TableItem, TextItem
from pydantic import BaseModel
from src.config import PdfSettings

logger = logging.getLogger(__name__)

HEADING_LABELS = {DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER}
SKIPPED_LABELS = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}  # running headers and page numbers


class Section(BaseModel):
    title: str
    text: str


class ParsedPdf(BaseModel):
    sections: list[Section]
    pages_parsed: int
    parser_version: str


class PdfParseError(Exception):
    """Docling could not convert the PDF."""


class DoclingParser:
    """Wraps one Docling converter. Create it once per run: building it loads the models."""

    def __init__(self, settings: PdfSettings):
        options = PdfPipelineOptions(
            do_ocr=settings.do_ocr,
            do_table_structure=settings.do_table_structure,
            artifacts_path=settings.artifacts_path,
        )
        self._converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
        self._max_pages = settings.max_pages
        self.version = f"docling {version('docling')}"

    def parse(self, path: Path) -> ParsedPdf:
        result = self._converter.convert(path, page_range=(1, self._max_pages), raises_on_error=False)
        if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
            messages = "; ".join(error.error_message for error in result.errors) or "no details"
            raise PdfParseError(f"Docling could not parse {path.name} ({result.status.value}): {messages}")
        document = result.document
        return ParsedPdf(sections=_sections(document), pages_parsed=len(document.pages), parser_version=self.version)


def _sections(document: DoclingDocument) -> list[Section]:
    """Group text in reading order under each heading. Text before the first heading goes in an untitled section."""
    sections: list[Section] = []
    title = ""
    parts: list[str] = []

    def close_section() -> None:
        text = "\n\n".join(part for part in parts if part.strip())
        if text:
            sections.append(Section(title=title, text=text))

    for item, _level in document.iterate_items():
        if isinstance(item, TableItem):
            parts.append(item.export_to_markdown(doc=document))
        elif not isinstance(item, TextItem) or item.label in SKIPPED_LABELS:
            continue
        elif item.label in HEADING_LABELS:
            close_section()
            title, parts = item.text.strip(), []
        else:
            parts.append(item.text)
    close_section()
    return sections
