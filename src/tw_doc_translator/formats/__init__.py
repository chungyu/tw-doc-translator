"""文件格式轉接器工廠模組。"""

from __future__ import annotations

from pathlib import Path

from tw_doc_translator.formats.base import DocumentAdapter
from tw_doc_translator.formats.docx_adapter import DocxAdapter
from tw_doc_translator.formats.epub_adapter import EpubAdapter
from tw_doc_translator.formats.html_md_adapter import HtmlAdapter, MarkdownAdapter
from tw_doc_translator.formats.odt_adapter import OdtAdapter
from tw_doc_translator.formats.pdf_adapter import PdfAdapter
from tw_doc_translator.models import DocumentFormat


def create_adapter(path: Path | str) -> DocumentAdapter:
    """依據檔案副檔名建立對應的無損翻譯轉接器實例。"""
    fmt = DocumentFormat.from_path(path)
    mapping: dict[DocumentFormat, type[DocumentAdapter]] = {
        DocumentFormat.EPUB: EpubAdapter,
        DocumentFormat.DOCX: DocxAdapter,
        DocumentFormat.ODT: OdtAdapter,
        DocumentFormat.PDF: PdfAdapter,
        DocumentFormat.HTML: HtmlAdapter,
        DocumentFormat.MARKDOWN: MarkdownAdapter,
    }
    return mapping[fmt]()


__all__ = [
    "DocumentAdapter",
    "EpubAdapter",
    "DocxAdapter",
    "OdtAdapter",
    "PdfAdapter",
    "HtmlAdapter",
    "MarkdownAdapter",
    "create_adapter",
]
