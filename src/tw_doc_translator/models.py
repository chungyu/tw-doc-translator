"""資料模型與設定定義。"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentFormat(str, Enum):
    """支援的文件格式列舉。"""

    EPUB = "epub"
    DOCX = "docx"
    ODT = "odt"
    PDF = "pdf"
    HTML = "html"
    MARKDOWN = "markdown"

    @classmethod
    def from_path(cls, path: Path | str) -> "DocumentFormat":
        """依據副檔名判斷文件格式。"""
        suffix = Path(path).suffix.lower()
        mapping = {
            ".epub": cls.EPUB,
            ".docx": cls.DOCX,
            ".odt": cls.ODT,
            ".pdf": cls.PDF,
            ".html": cls.HTML,
            ".htm": cls.HTML,
            ".xhtml": cls.HTML,
            ".md": cls.MARKDOWN,
            ".markdown": cls.MARKDOWN,
            ".mdx": cls.MARKDOWN,
        }
        if suffix not in mapping:
            supported = ", ".join(sorted(mapping.keys()))
            raise ValueError(f"不支援的檔案格式「{suffix}」，目前支援：{supported}")
        return mapping[suffix]


class TranslationMode(str, Enum):
    """翻譯輸出模式。"""

    ZH_TW = "zh-tw"
    BILINGUAL = "bilingual"


RECOMMENDED_MODELS: list[dict[str, str]] = [
    {
        "id": "gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen（推薦：速度、品質與成本均衡）",
    },
    {
        "id": "gemini-4-neon",
        "label": "Gemini 4 Neon（前沿語意理解與流暢文筆，適合精譯書籍）",
    },
    {
        "id": "gemini-4-argon",
        "label": "Gemini 4 Argon（高效率推理，適合技術手冊與學術著作）",
    },
    {
        "id": "gemini-4-carbon",
        "label": "Gemini 4 Carbon（最強深度推理，適合極複雜專業文獻）",
    },
    {
        "id": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash-Lite（極速低成本，適合大量初譯）",
    },
]

# 健檢不通過時的預設模型升級階梯（由快／省逐階升級至高階語意模型）
DEFAULT_ESCALATION_LADDER: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-4-neon",
]


class LocalizationOptions(BaseModel):
    """臺灣正體中文在地化後處理選項。"""

    taiwan_quotes: bool = Field(
        default=True,
        description="將中文語境中的雙引號與單引號統一轉為臺灣全形「」與『』。",
    )
    cjk_latin_spacing: bool = Field(
        default=True,
        description="在中文字與英文字母／阿拉伯數字之間自動加入半形空格。",
    )
    terminology_safeguard: bool = Field(
        default=True,
        description="套用臺灣常用詞彙安全轉換表，修正殘留的中國大陸慣用語。",
    )
    normalize_punctuation: bool = Field(
        default=True,
        description="規範中文全形標點、刪節號（……）與破折號（——）。",
    )


class GlossaryEntry(BaseModel):
    """單筆專有名詞術語對照條目。"""

    source: str = Field(description="原文專有名詞或術語")
    target: str = Field(description="臺灣正體中文統一譯名")
    category: str = Field(
        default="term",
        description="詞彙類別：person、place、organization、term、title",
    )
    notes: str = Field(default="", description="翻譯備註或語境說明")


class Glossary(BaseModel):
    """全書統一術語表與風格指南。"""

    book_title: str = Field(default="", description="書名或文件標題的臺灣正體中文譯名")
    style_guide: str = Field(default="", description="本文語氣、人稱與文體翻譯建議")
    entries: list[GlossaryEntry] = Field(default_factory=list, description="術語對照列表")

    def to_prompt_text(self) -> str:
        """轉為注入提示詞的精簡術語對照文字。"""
        lines: list[str] = []
        if self.book_title:
            lines.append(f"- 書名／文件標題譯名：{self.book_title}")
        if self.style_guide:
            lines.append(f"- 文體與語氣風格：{self.style_guide}")
        if self.entries:
            lines.append("- 專有名詞與術語對照（全書務必一致）：")
            for entry in self.entries:
                note_part = f"（{entry.notes}）" if entry.notes else ""
                lines.append(f"  * {entry.source} => {entry.target} [{entry.category}]{note_part}")
        return "\n".join(lines)

    def merge(self, override: "Glossary") -> "Glossary":
        """合併兩份術語表，override 中的同名詞條優先覆蓋。"""
        by_key: dict[str, GlossaryEntry] = {
            e.source.strip().lower(): e for e in self.entries if e.source.strip()
        }
        for e in override.entries:
            key = e.source.strip().lower()
            if key:
                by_key[key] = e
        return Glossary(
            book_title=override.book_title or self.book_title,
            style_guide=override.style_guide or self.style_guide,
            entries=list(by_key.values()),
        )

    def fingerprint(self) -> str:
        """產生術語表雜湊指紋，供翻譯快取鍵使用。"""
        payload = json.dumps(
            {
                "book_title": self.book_title,
                "style_guide": self.style_guide,
                "entries": sorted(
                    [(e.source, e.target) for e in self.entries],
                    key=lambda item: item[0].lower(),
                ),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def save_json(self, path: Path | str) -> None:
        """將術語表輸出為 JSON 檔。"""
        Path(path).write_text(
            self.model_dump_json(indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: Path | str) -> "Glossary":
        """從 JSON 檔載入術語表（同時支援標準格式與簡易 key-value 字典）。"""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "entries" in raw:
            return cls.model_validate(raw)
        if isinstance(raw, dict):
            entries = [
                GlossaryEntry(source=str(k), target=str(v))
                for k, v in raw.items()
                if str(k).strip() and str(v).strip()
            ]
            return cls(entries=entries)
        raise ValueError("術語表 JSON 格式不正確，應為 Glossary 物件或 {\"原文\": \"譯文\"} 對照表。")


class TranslationUnit(BaseModel):
    """文件內單一可翻譯文字單元（保留行內標記佔位符）。"""

    uid: str = Field(description="單元於文件內的唯一識別碼")
    text: str = Field(description="含行內標籤 <g id=\"N\"> / <x id=\"N\"/> 的待譯文字")
    section: str = Field(default="", description="所屬章節、頁面或子檔案路徑")
    kind: str = Field(
        default="body",
        description="單元類型：title、heading、toc、body、caption、footnote、alt、table_cell、metadata",
    )
    skip_bilingual: bool = Field(
        default=False,
        description="於雙語對照模式下是否僅替換為譯文而不重複插入雙段（如目錄、alt、HTML title）",
    )


class TokenUsage(BaseModel):
    """API Token 用量累計統計。"""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0

    def add(self, other: "TokenUsage") -> None:
        """累加另一筆用量統計。"""
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens
        self.cached_tokens += other.cached_tokens


class TranslationConfig(BaseModel):
    """文件翻譯完整設定參數。"""

    engine: Literal["gemini", "opencc"] = Field(
        default="gemini",
        description="翻譯引擎：gemini（Google GenAI Interactions API 深度翻譯）或 opencc（離線極速簡體轉臺灣正體，免 API Key）",
    )
    opencc_profile: Literal["s2twp", "s2tw", "s2t"] = Field(
        default="s2twp",
        description="OpenCC 離線轉換設定：s2twp（簡體→臺灣正體含慣用語，推薦）、s2tw（僅轉臺灣標準字形）、s2t（簡轉繁）",
    )
    model: str = Field(default="gemini-4-hydrogen", description="使用的 Gemini 模型名稱（engine=gemini 時生效）")
    mode: TranslationMode = Field(
        default=TranslationMode.ZH_TW,
        description="輸出模式：zh-tw（純臺灣正體中文）或 bilingual（雙語對照）",
    )
    source_lang: str = Field(default="auto", description="來源語言（auto 表示自動偵測）")
    api_key: str | None = Field(default=None, description="Gemini API 金鑰（省略時讀取 GEMINI_API_KEY）")
    auto_glossary: bool = Field(default=True, description="是否自動抽取全書專有名詞術語表")
    custom_glossary: Glossary | None = Field(default=None, description="使用者自訂術語表（優先覆蓋）")
    localization: LocalizationOptions = Field(
        default_factory=LocalizationOptions,
        description="臺灣正體中文在地化後處理規則",
    )
    cache_path: str | None = Field(
        default=".tw_translator_cache.sqlite3",
        description="SQLite 翻譯快取與斷點續傳資料庫路徑",
    )
    use_cache: bool = Field(default=True, description="是否啟用翻譯快取與斷點續傳")
    batch_max_chars: int = Field(default=2200, ge=400, le=24000, description="單次 API 請求最大字元數")
    batch_max_units: int = Field(default=16, ge=1, le=80, description="單次 API 請求最大段落數")
    concurrency: int = Field(default=4, ge=1, le=16, description="並行翻譯請求數量（非串接上下文模式生效）")
    chain_context: bool = Field(
        default=False,
        description="是否啟用 Interactions API 同章節 previous_interaction_id 串接（維持長段落連貫與伺服器端快取）",
    )
    thinking_level: Literal["minimal", "low", "medium", "high"] | None = Field(
        default="low",
        description="Gemini 4 推理強度（預設 low 兼顧翻譯品質與速度；可設 minimal 極速或 medium/high 精譯）",
    )
    request_timeout: float = Field(
        default=120.0,
        ge=15.0,
        le=600.0,
        description="單次 API 請求硬逾時秒數（避免網路半斷線 CLOSE-WAIT 永久卡死）",
    )
    temperature: float = Field(default=0.2, ge=0.0, le=2.0, description="生成溫度（翻譯建議 0.1~0.3）")
    pdf_bilingual_layout: Literal["interleaved", "side_by_side"] = Field(
        default="interleaved",
        description="PDF 雙語模式排版：interleaved（原頁與譯頁交錯）或 side_by_side（左右併頁）",
    )
    bilingual_css_class: str = Field(
        default="tw-trans-bilingual",
        description="EPUB / HTML 雙語對照譯文區塊的 CSS 類別名稱",
    )
    max_retries: int = Field(default=6, ge=1, le=12, description="API 發生暫時性錯誤或網路中斷時的最大重試次數")
    escalation_ladder: list[str] = Field(
        default_factory=lambda: list(DEFAULT_ESCALATION_LADDER),
        description="健檢不通過時的模型升級階梯（預設 gemini-3.5-flash-lite -> gemini-4-hydrogen -> gemini-4-neon）",
    )
    max_unit_escalations: int = Field(
        default=2,
        ge=1,
        le=2,
        description="單一段落最多允許升級模型局部重譯的次數上限（1~2 次，防止無窮迴圈浪費 Token）",
    )
    audit_quality_threshold: float = Field(
        default=98.0,
        ge=0.0,
        le=100.0,
        description="品質健檢通過分數門檻（預設 98.0 分且零嚴重問題）",
    )


class DocumentInfo(BaseModel):
    """文件結構檢視摘要資訊。"""

    path: str
    format: DocumentFormat
    unit_count: int
    char_count: int
    image_count: int = 0
    font_count: int = 0
    toc_count: int = 0
    link_count: int = 0
    sections: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProgressEvent(BaseModel):
    """即時進度回報事件（供 CLI 進度條與 Web UI SSE 串流使用）。"""

    stage: Literal[
        "inspecting",
        "extracting_glossary",
        "translating",
        "rebuilding",
        "completed",
        "failed",
    ]
    current: int = 0
    total: int = 0
    message: str = ""
    cache_hits: int = 0
    glossary_count: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)


class TranslationResult(BaseModel):
    """單份文件翻譯完成結果摘要。"""

    input_path: str
    output_path: str
    format: DocumentFormat
    mode: TranslationMode
    model: str
    total_units: int
    translated_units: int
    cached_units: int
    glossary: Glossary
    usage: TokenUsage
    elapsed_seconds: float
    document_info: DocumentInfo
