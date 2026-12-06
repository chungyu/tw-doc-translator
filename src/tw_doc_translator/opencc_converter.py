"""離線極速簡體中文轉臺灣正體中文引擎（基於 OpenCC `s2twp`）。

特色：
- 完全免 Gemini API Key、零費用、純本機 CPU 毫秒級轉換。
- 嚴格保護 `<g id="N">`、`</g>`、`<x id="N"/>`、行內程式碼與 URL 不受轉換污染。
- 支援套用使用者自訂術語表（優先覆蓋特定專有名詞）與臺灣標點／中英空格在地化後處理。
"""

from __future__ import annotations

import re

from opencc import OpenCC

from tw_doc_translator.localizer import localize_taiwan_text
from tw_doc_translator.models import Glossary, LocalizationOptions, TranslationUnit

# 受保護區段：佔位符標籤、行內程式碼、URL 與 Email
_PROTECTED_RE = re.compile(
    r'(<g\s+id="\d+">|</g>|<x\s+id="\d+"\s*/>|`[^`]+`|https?://[^\s<>」』）】、，。；：！？]+|[\w.+-]+@[\w-]+\.[\w.-]+)'
)


class OpenCCLocalConverter:
    """免 API Key 的離線 OpenCC 簡體轉臺灣正體轉換器。"""

    def __init__(
        self,
        profile: str = "s2twp",
        localization: LocalizationOptions | None = None,
        custom_glossary: Glossary | None = None,
    ) -> None:
        self.profile = profile or "s2twp"
        self.localization = localization or LocalizationOptions()
        self._cc = OpenCC(self.profile)
        # 依原文長度降冪排序，避免短詞誤覆蓋長詞
        self._glossary_pairs: list[tuple[str, str]] = []
        if custom_glossary and custom_glossary.entries:
            self._glossary_pairs = sorted(
                [
                    (e.source.strip(), e.target.strip())
                    for e in custom_glossary.entries
                    if e.source.strip() and e.target.strip()
                ],
                key=lambda pair: len(pair[0]),
                reverse=True,
            )

    def convert_text(self, text: str) -> str:
        """對單段含行內標籤的文字執行無損簡轉臺與在地化潤飾。"""
        if not text:
            return text

        segments = _PROTECTED_RE.split(text)
        converted: list[str] = []
        for idx, seg in enumerate(segments):
            if idx % 2 == 1:
                converted.append(seg)
                continue
            chunk = self._cc.convert(seg)
            for src, tgt in self._glossary_pairs:
                if src in chunk:
                    chunk = chunk.replace(src, tgt)
            converted.append(chunk)

        merged = "".join(converted)
        return localize_taiwan_text(merged, self.localization)

    def convert_units(self, units: list[TranslationUnit]) -> dict[str, str]:
        """批次轉換所有文字單元，回傳 `uid -> 臺灣正體中文` 對照表。"""
        return {u.uid: self.convert_text(u.text) for u in units}
