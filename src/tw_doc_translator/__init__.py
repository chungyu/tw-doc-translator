"""臺灣正體中文無損文件翻譯套件（基於 Google GenAI SDK >= 3.5.0 與 Interactions API）。"""

from tw_doc_translator.models import (
    DocumentFormat,
    DocumentInfo,
    Glossary,
    GlossaryEntry,
    LocalizationOptions,
    ProgressEvent,
    TranslationConfig,
    TranslationMode,
    TranslationResult,
)
from tw_doc_translator.pipeline import translate_document, extract_document_glossary, inspect_document

__all__ = [
    "DocumentFormat",
    "DocumentInfo",
    "Glossary",
    "GlossaryEntry",
    "LocalizationOptions",
    "ProgressEvent",
    "TranslationConfig",
    "TranslationMode",
    "TranslationResult",
    "translate_document",
    "extract_document_glossary",
    "inspect_document",
]

__version__ = "1.0.0"
