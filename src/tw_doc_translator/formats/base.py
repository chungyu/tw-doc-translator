"""多格式文件無損轉接器基礎介面。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from tw_doc_translator.models import (
    DocumentFormat,
    DocumentInfo,
    TranslationConfig,
    TranslationMode,
    TranslationUnit,
)


def is_translatable_text(text: str) -> bool:
    """判斷文字是否包含有意義的待譯內容（略過純空白、純數字、純符號或純佔位符）。"""
    from tw_doc_translator.markup import strip_placeholders

    plain = strip_placeholders(text).strip()
    if not plain:
        return False
    # 必須至少包含一個字母或表意文字
    return any(ch.isalpha() for ch in plain)


class DocumentAdapter(ABC):
    """所有文件格式轉接器共用的抽象介面。"""

    format: DocumentFormat

    @abstractmethod
    def load(self, path: Path) -> None:
        """載入原始文件並解析結構。"""

    @abstractmethod
    def inspect(self) -> DocumentInfo:
        """回傳文件結構資訊（文字段落數、圖片、字型、目錄與連結數量）。"""

    @abstractmethod
    def extract_units(self) -> list[TranslationUnit]:
        """萃取出所有待翻譯文字單元。"""

    @abstractmethod
    def apply_translations(
        self,
        translations: dict[str, str],
        mode: TranslationMode,
        config: TranslationConfig,
    ) -> None:
        """將譯文套用回文件內部結構，同時保留排版、圖片、字型、目錄與內部連結。"""

    @abstractmethod
    def save(self, output_path: Path) -> None:
        """輸出翻譯後的完整文件。"""
