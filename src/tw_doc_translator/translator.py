"""基於最新官方 Google GenAI SDK（google-genai >= 3.5.0）與 Interactions API 的翻譯引擎。

特色：
- 全面採用 GA 的 `client.interactions.create` / `client.aio.interactions.create` 介面。
- 使用 `response_format` 嚴格 JSON Schema 結構化輸出，同時支援「自動術語表抽取」與「批次高精準翻譯」。
- 支援章節級 `previous_interaction_id`（`store=True`）上下文串接模式與高吞吐並行模式（`store=False`）。
- 內建行內標籤 `<g id="N">` / `<x id="N"/>` 完整性驗證、單段自動修復與指數退避重試機制。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
from collections.abc import Callable
from typing import Any

from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from tw_doc_translator.localizer import localize_taiwan_text
from tw_doc_translator.markup import strip_placeholders, validate_inline_tags
from tw_doc_translator.models import (
    Glossary,
    GlossaryEntry,
    TokenUsage,
    TranslationConfig,
    TranslationUnit,
)

logger = logging.getLogger(__name__)


# ==================== 結構化輸出 Pydantic Schema ====================


class _GlossaryExtractionItem(BaseModel):
    source: str = Field(description="原文專有名詞、人名、地名、機構名或核心專業術語")
    target: str = Field(description="道地臺灣正體中文統一譯名")
    category: str = Field(
        description="類別：person、place、organization、term 或 title"
    )
    notes: str = Field(default="", description="簡短語境或翻譯注意事項")


class _GlossaryExtractionSchema(BaseModel):
    book_title: str = Field(default="", description="書名或文件主標題的臺灣正體中文譯名")
    style_guide: str = Field(
        default="",
        description="全書文體風格與語氣建議（例如：輕鬆敘事、嚴謹技術手冊、學術論述）",
    )
    entries: list[_GlossaryExtractionItem] = Field(
        default_factory=list,
        description="建議全書統一譯名的專有名詞與關鍵術語清單（至多 60 筆最重要的詞條）",
    )


class _BatchItemOut(BaseModel):
    id: str = Field(description="對應輸入清單的編號（如 '0', '1'）")
    translation: str = Field(
        description="道地臺灣正體中文譯文，必須完整保留所有 <g id=\"N\">...</g> 與 <x id=\"N\"/> 標籤"
    )


class _BatchTranslationSchema(BaseModel):
    items: list[_BatchItemOut] = Field(
        description="逐一對應輸入項目的翻譯結果清單，數量與 id 必須完全吻合"
    )


class _SingleRepairSchema(BaseModel):
    translation: str = Field(
        description="修正行內標籤後的完整臺灣正體中文譯文"
    )


# ==================== 臺灣正體中文專業系統提示詞 ====================

_GLOSSARY_SYSTEM_INSTRUCTION = """你是一位資深的臺灣出版界主編與正體中文專業譯者。
請仔細閱讀以下文件摘錄（包含標題、目錄與代表性章節內容），並歸納出一份「全書統一術語表與翻譯風格指南」：
1. 所有譯名必須符合**臺灣正體中文**與中華民國國家教育研究院、臺灣主流出版界的慣用譯法，嚴格禁止中國大陸用語。
2. 優先挑選反覆出現的人名、地名、組織機構、作品名、核心專業術語與容易產生譯名分歧的關鍵詞（最多 60 筆）。
3. 程式碼識別字、API 名稱、常見品牌名（如 Google、Python、GitHub）若臺灣出版習慣保留原文，請維持原文或在 notes 註明。
4. 嚴格以指定的 JSON Schema 回覆。"""

_SC_TO_TW_GLOSSARY_INSTRUCTION = """你是一位資深的臺灣出版界主編，專精於將中國大陸簡體中文著作在地化校訂為道地的臺灣正體中文出版品。
請閱讀以下簡體中文文件摘錄，抽取需要全書統一轉換的「大陸用語／專有名詞 → 臺灣標準譯名」對照表（最多 60 筆）：
1. 優先挑選兩岸譯法或用語明顯不同的人名、地名、作品名、科技／專業詞彙與常用生活用語（例如：軟件→軟體、內存→記憶體、特朗普→川普、新西蘭→紐西蘭等）。
2. 所有目標詞彙必須符合中華民國教育部與國家教育研究院之臺灣標準用法。
3. 嚴格以指定的 JSON Schema 回覆。"""


def is_simplified_chinese_source(source_lang: str) -> bool:
    """判斷來源語言設定是否指定為簡體中文。"""
    norm = (source_lang or "").strip().lower()
    return norm in {
        "zh-cn",
        "zh-hans",
        "zh_cn",
        "zh_hans",
        "simplified chinese",
        "simplified",
        "sc",
        "簡體中文",
        "简体中文",
        "簡體",
        "简体",
    }


def _build_sc_to_tw_system_instruction(glossary: Glossary | None) -> str:
    """建構「簡體中文 → 臺灣正體中文深度在地化轉寫」專屬系統提示詞。"""
    parts = [
        "你是一位資深的臺灣出版界主編與正體中文校訂專家。",
        "任務：將輸入的**簡體中文**段落精準轉換並在地化為道地的**臺灣正體中文**。",
        "",
        "【簡轉臺深度在地化規範】",
        "1. 忠實保留原作者的行文結構、語氣與完整資訊，**切勿擅自刪減內容或大幅改寫原本已通順的句子**。",
        "2. 精準轉換正體字形，特別留意「一簡對多繁」的語境辨析（例如：頭髮／發現、皇后／後面、乾杯／幹部／干預、複習／重複／回覆、裡外／公里、麵條／面對、標準／批准、臺灣／講台）。",
        "3. 將中國大陸用語自然轉為臺灣慣用詞彙（中華民國教育部／國家教育研究院標準）：",
        "   - 例如：軟體、硬體、記憶體、資料庫、資料結構、演算法、網路、伺服器、用戶端、預設、影片、音訊、",
        "     資訊、滑鼠、游標、雷射、印表機、資料夾、檔案／文件、專案、品質、水準、互動、回應式、相容、",
        "     外掛、元件、模組、變數、常數、函式、陣列、字串、位元組、執行緒、程序、除錯、連結、快取、",
        "     最佳化、正規表示式、物件導向、布林、堆疊、佇列、雜湊、紐西蘭、矽谷、雪梨、川普、歐巴馬。",
        "4. 標點統一為臺灣全形規範：引號用「」與巢狀『』，書名用《》，篇名用〈〉，刪節號用……，破折號用——。",
        "5. 原文中的程式碼、指令、網址、英文專有名詞與數學符號請原樣保留。",
        "",
        "【行內標記絕對保留規則（極重要）】",
        "1. 完整保留所有成對的 `<g id=\"N\">` 與 `</g>` 並維持相同 `id`，僅轉換標籤內的文字。",
        "2. 原封不動保留每一個 `<x id=\"N\"/>`（圖片、註腳、換行、程式碼或錨點），絕不可刪除或修改 `id`。",
        "3. 嚴格依照指定的 JSON Schema 回傳所有輸入 `id` 的對應轉換結果，不得遺漏任何一筆。",
    ]
    if glossary and (glossary.book_title or glossary.style_guide or glossary.entries):
        parts.append("")
        parts.append("【全書統一臺灣譯名對照表（務必嚴格遵守）】")
        parts.append(glossary.to_prompt_text())
    return "\n".join(parts)


def _build_translation_system_instruction(
    source_lang: str,
    glossary: Glossary | None,
) -> str:
    if is_simplified_chinese_source(source_lang):
        return _build_sc_to_tw_system_instruction(glossary)
    lang_hint = (
        "自動偵測來源外文（英文、日文或其他外文）"
        if source_lang == "auto"
        else f"來源語言為「{source_lang}」"
    )
    parts = [
        "你是一位資深的臺灣正體中文（繁體中文）書籍與技術文件專業譯者。",
        f"任務：將輸入的段落（{lang_hint}）翻譯成自然流暢、道地且忠實原意的**臺灣正體中文**。",
        "",
        "【臺灣正體中文語言與排版規範】",
        "1. 詞彙必須道地符合臺灣習慣（中華民國教育部／國家教育研究院標準），嚴格避免中國大陸用語：",
        "   - 例如使用：軟體、硬體、記憶體、資料庫、資料結構、演算法、網路、伺服器、用戶端、預設、影片、音訊、",
        "     資訊、滑鼠、游標、雷射、印表機、資料夾、檔案／文件、專案、品質、水準、互動、回應式、相容、",
        "     外掛、元件、模組、變數、常數、函式、陣列、字串、位元組、執行緒、程序、除錯、連結、快取、",
        "     最佳化、正規表示式、物件導向、布林、堆疊、佇列、雜湊、紐西蘭、矽谷、雪梨、川普、歐巴馬。",
        "2. 譯文須通順自然，避免直譯造成的生硬翻譯腔；必要時依中文邏輯重組長句。",
        "3. 標點規範：中文引號一律使用全形「」與巢狀『』，書名用《》，篇名用〈〉，頓號用、，刪節號用……，破折號用——。",
        "4. 若原文為專有程式碼變數、CLI 指令、網址或數學公式，請保留原文不翻譯。",
        "",
        "【行內標記絕對保留規則（極重要）】",
        "1. 原文中的 `<g id=\"N\">...</g>` 代表行內樣式（粗體、斜體、超連結、上下標等）。",
        "   你必須完整保留成對的 `<g id=\"N\">` 與 `</g>` 及完全相同的 `id` 編號，僅翻譯標籤之間的文字。",
        "2. 原文中的 `<x id=\"N\"/>` 代表圖片、註腳記號、換行、書籤錨點或行內程式碼。",
        "   你必須原封不動保留每一個 `<x id=\"N\"/>` 在語意最自然的位置，絕不可刪除、複製或修改 `id`。",
        "3. 嚴格依照指定的 JSON Schema 回傳所有輸入 `id` 的對應譯文，不得遺漏任何一筆。",
    ]

    if glossary and (glossary.book_title or glossary.style_guide or glossary.entries):
        parts.append("")
        parts.append("【全書統一術語表與風格指南（務必嚴格遵守）】")
        parts.append(glossary.to_prompt_text())

    return "\n".join(parts)


def _extract_usage(interaction: Any) -> TokenUsage:
    """從 Interactions API 回應物件安全提取 Token 用量。"""
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=int(getattr(usage, "total_input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "total_output_tokens", 0) or 0),
        total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
        cached_tokens=int(getattr(usage, "total_cached_tokens", 0) or 0),
    )


def _format_error_detail(exc: Exception) -> str:
    """組合例外類型、訊息與因果鏈，避免如 TimeoutError() 印出空白原因。"""
    parts: list[str] = []
    cur: BaseException | None = exc
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited and len(parts) < 3:
        visited.add(id(cur))
        cls_name = type(cur).__name__
        msg = str(cur).strip()
        parts.append(f"{cls_name}: {msg}" if msg else cls_name)
        cur = cur.__cause__ or cur.__context__
    return " <- ".join(parts)


def _is_rate_limit_error(exc: Exception) -> bool:
    """判斷例外（含因果鏈）是否屬於 HTTP 429 / RESOURCE_EXHAUSTED 速率限制。"""
    cur: BaseException | None = exc
    visited: set[int] = set()
    signals = ("429", "too many requests", "resource_exhausted", "rate limit", "quota")
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        status_code = getattr(cur, "status_code", None) or getattr(cur, "code", None)
        if status_code == 429:
            return True
        cls_name = type(cur).__name__.lower()
        msg = str(cur).lower()
        if any(sig in cls_name or sig in msg for sig in signals):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


_RETRY_AFTER_TEXT_RE = re.compile(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    """嘗試從回應標頭（Retry-After）或錯誤訊息擷取伺服器建議的等待秒數。"""
    cur: BaseException | None = exc
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        resp = getattr(cur, "response", None) or getattr(cur, "raw_response", None)
        headers = getattr(resp, "headers", None)
        if headers:
            ra = headers.get("retry-after") or headers.get("Retry-After")
            if ra:
                try:
                    val = float(ra)
                    if val > 0:
                        return min(val, 120.0)
                except ValueError:
                    pass
        m = _RETRY_AFTER_TEXT_RE.search(str(cur))
        if m:
            try:
                val = float(m.group(1))
                if val > 0:
                    return min(val, 120.0)
            except ValueError:
                pass
        cur = cur.__cause__ or cur.__context__
    return None


class GlobalRateLimitGate:
    """429 全域冷卻鎖：只要任一並行線程觸發 429，立即同步暫停所有線程冷卻，避免互相踩踏。"""

    def __init__(
        self,
        *,
        base_cooldown: float = 15.0,
        max_cooldown: float = 90.0,
        status_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._lock = asyncio.Lock()
        self._cooldown_until: float = 0.0
        self._consecutive_429: int = 0
        self._last_trigger_ts: float = 0.0
        self._base_cooldown = base_cooldown
        self._max_cooldown = max_cooldown
        self._status_callback = status_callback

    async def wait_if_cooling_down(self) -> None:
        """發送任何 API 請求前檢查是否處於全域冷卻期；若是則等待冷卻結束並微幅錯開。"""
        while True:
            remaining = self._cooldown_until - time.monotonic()
            if remaining <= 0:
                return
            # 結束後加上 0.1~0.8 秒隨機錯峰，避免所有並行線程在同一毫秒齊發再度撞 429
            stagger = random.uniform(0.1, 0.8) if self._base_cooldown >= 1.0 else 0.01
            await asyncio.sleep(remaining + stagger)

    async def trigger_429(self, exc: Exception) -> float:
        """觸發全域 429 冷卻，回傳本次需冷卻秒數。短時間內多線程同時撞 429 會自動合併為同一次冷卻。"""
        async with self._lock:
            now = time.monotonic()
            # 若 2 秒內已有其他線程剛啟動冷卻，直接沿用同一次冷卻視窗，不重複累加次數與洗版
            if self._cooldown_until > now and (now - self._last_trigger_ts) < 2.0:
                return max(0.0, self._cooldown_until - now)

            self._consecutive_429 += 1
            self._last_trigger_ts = now
            suggested = _extract_retry_after_seconds(exc)
            if suggested is not None:
                delay = max(0.05, suggested)
            else:
                delay = min(
                    self._max_cooldown,
                    self._base_cooldown * (1.6 ** (self._consecutive_429 - 1)),
                )
            jitter_cap = min(2.0, delay * 0.15)
            delay = round(delay + random.uniform(0.0, jitter_cap), 2)
            self._cooldown_until = max(self._cooldown_until, now + delay)

            detail = _format_error_detail(exc)
            msg = (
                f"觸發 Gemini API 速率限制（429），已啟動全域冷卻鎖："
                f"所有並行線程暫停 {delay:.1f} 秒後再續傳（累計第 {self._consecutive_429} 次限流｜{detail}）"
            )
            logger.warning(msg)
            if self._status_callback is not None:
                self._status_callback(msg)
            return delay

    def record_success(self) -> None:
        """成功取得 API 回應後重置連續 429 計數。"""
        self._consecutive_429 = 0


def _is_retryable_error(exc: Exception) -> bool:
    """判斷 API 例外是否屬於可重試的暫時性錯誤（限流 429、伺服器 5xx、網路斷線、逾時等）。"""
    if _is_rate_limit_error(exc):
        return True
    # 沿著例外因果鏈檢查常見網路與連線例外類別
    cur: BaseException | None = exc
    visited: set[int] = set()
    retry_signals = (
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "overloaded",
        "internal",
        "timeout",
        "timed out",
        "connection",
        "disconnect",
        "remoteprotocol",
        "readerror",
        "writeerror",
        "connecterror",
        "broken pipe",
        "eof",
        "ssl",
        "reset by peer",
        "temporarily",
    )
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if isinstance(cur, (ConnectionError, TimeoutError, asyncio.TimeoutError)):
            return True
        cls_name = type(cur).__name__.lower()
        msg = str(cur).lower()
        if any(sig in cls_name or sig in msg for sig in retry_signals):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class GeminiInteractionsTranslator:
    """使用官方 `google-genai >= 3.5.0` Interactions API 的文件翻譯器。"""

    def __init__(
        self,
        config: TranslationConfig,
        client: genai.Client | None = None,
        status_callback: Callable[[str], None] | None = None,
        rate_limit_gate: GlobalRateLimitGate | None = None,
    ) -> None:
        self.config = config
        self._status_callback = status_callback
        self.rate_limit_gate = rate_limit_gate or GlobalRateLimitGate(
            status_callback=status_callback,
        )
        if client is not None:
            self.client = client
        else:
            api_key = config.api_key or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise ValueError(
                    "找不到 Gemini API 金鑰。請設定環境變數 GEMINI_API_KEY，"
                    "或在設定／指令參數中提供 api_key。"
                )
            # 關閉 SDK 內部靜默重試（attempts=1），改由本引擎的 429 全域冷卻鎖統一掌控與回報進度
            self.client = genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(
                    retry_options=genai_types.HttpRetryOptions(attempts=1)
                ),
            )

    def _build_generation_config(self) -> dict[str, Any]:
        gen_cfg: dict[str, Any] = {"temperature": self.config.temperature}
        model_l = self.config.model.lower()
        tl = self.config.thinking_level
        if tl and not model_l.startswith("gemma-"):
            # Gemini 4 系列最低支援 low，不支援 minimal，自動降級為 low 避免 400 錯誤
            if tl == "minimal" and model_l.startswith("gemini-4-"):
                tl = "low"
            gen_cfg["thinking_level"] = tl
        return gen_cfg

    async def _create_interaction_with_retry(self, **kwargs: Any) -> Any:
        """透過 `client.aio.interactions.create` 呼叫 Interactions API，整合 429 全域冷卻鎖與硬逾時重試。"""
        last_exc: Exception | None = None
        req_timeout = float(self.config.request_timeout)
        for attempt in range(self.config.max_retries):
            # 若目前處於 429 全域冷卻期，所有並行線程一律等待冷卻完畢再發送
            await self.rate_limit_gate.wait_if_cooling_down()
            try:
                # 雙重防護：同時交由 SDK timeout 與 asyncio.wait_for 防止 CLOSE-WAIT 永久卡死
                res = await asyncio.wait_for(
                    self.client.aio.interactions.create(timeout=req_timeout, **kwargs),
                    timeout=req_timeout + 15.0,
                )
                self.rate_limit_gate.record_success()
                return res
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= self.config.max_retries or not _is_retryable_error(exc):
                    raise

                if _is_rate_limit_error(exc):
                    # 啟動全域 429 冷卻鎖，暫停所有並行線程一起冷卻
                    await self.rate_limit_gate.trigger_429(exc)
                    continue

                backoff = min(30.0, (1.8 ** attempt) + random.uniform(0.2, 0.8))
                detail = _format_error_detail(exc)
                msg = (
                    f"Interactions API 發生暫時性錯誤或逾時（第 {attempt + 1}/{self.config.max_retries} 次），"
                    f"{backoff:.1f} 秒後重試：{detail}"
                )
                logger.warning(msg)
                if self._status_callback is not None:
                    self._status_callback(msg)
                await asyncio.sleep(backoff)
        assert last_exc is not None
        raise last_exc

    async def extract_glossary(
        self,
        units: list[TranslationUnit],
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Glossary, TokenUsage]:
        """第一階段：利用 Gemini 長上下文自動抽取全書專有名詞與風格指南。"""
        sample_parts: list[str] = []
        if metadata:
            meta_str = ", ".join(f"{k}: {v}" for k, v in metadata.items() if v)
            if meta_str:
                sample_parts.append(f"[文件基本資訊]\n{meta_str}")

        # 優先納入標題、目錄與中繼資料
        priority = [u for u in units if u.kind in {"metadata", "title", "toc", "heading"}]
        body = [u for u in units if u.kind not in {"metadata", "title", "toc", "heading"}]

        # 均勻抽樣內文（前、中、後段落），上限約 28,000 字元以兼顧全面性與速度
        max_sample_chars = 28000
        collected: list[str] = []
        used_chars = 0

        for u in priority[:150]:
            plain = strip_placeholders(u.text).strip()
            if plain and used_chars + len(plain) < max_sample_chars * 0.4:
                collected.append(f"[{u.kind}] {plain}")
                used_chars += len(plain)

        if body:
            step = max(1, len(body) // 120)
            for u in body[::step]:
                plain = strip_placeholders(u.text).strip()
                if plain and used_chars + len(plain) < max_sample_chars:
                    collected.append(plain)
                    used_chars += len(plain)
                if used_chars >= max_sample_chars:
                    break

        if not collected:
            return Glossary(), TokenUsage()

        sample_parts.append("[文件內容摘錄]\n" + "\n".join(collected))
        prompt = "\n\n".join(sample_parts)

        glossary_sys = (
            _SC_TO_TW_GLOSSARY_INSTRUCTION
            if is_simplified_chinese_source(self.config.source_lang)
            else _GLOSSARY_SYSTEM_INSTRUCTION
        )
        interaction = await self._create_interaction_with_retry(
            model=self.config.model,
            system_instruction=glossary_sys,
            input=prompt,
            generation_config=self._build_generation_config(),
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": _GlossaryExtractionSchema.model_json_schema(),
            },
            store=False,
        )

        usage = _extract_usage(interaction)
        raw_text = (interaction.output_text or "").strip()
        if not raw_text:
            return Glossary(), usage

        parsed = _GlossaryExtractionSchema.model_validate_json(raw_text)
        glossary = Glossary(
            book_title=parsed.book_title,
            style_guide=parsed.style_guide,
            entries=[
                GlossaryEntry(
                    source=item.source.strip(),
                    target=item.target.strip(),
                    category=item.category.strip() or "term",
                    notes=item.notes.strip(),
                )
                for item in parsed.entries
                if item.source.strip() and item.target.strip()
            ],
        )
        return glossary, usage

    async def _repair_inline_tags(
        self,
        source_text: str,
        broken_translation: str,
        error_reason: str,
        system_instruction: str,
    ) -> tuple[str, TokenUsage]:
        """當譯文行內標籤 `<g>` / `<x/>` 驗證失敗時，執行單段自動修復。"""
        repair_prompt = (
            "以下譯文的行內標記（`<g id=\"N\">...</g>` 或 `<x id=\"N\"/>`）與原文不一致。\n"
            f"錯誤原因：{error_reason}\n\n"
            f"【原文】\n{source_text}\n\n"
            f"【待修正譯文】\n{broken_translation}\n\n"
            "請修正行內標籤，確保與原文包含完全相同的 `<g id=\"N\">...</g>` 與 `<x id=\"N\"/>` 編號且成對平衡，"
            "同時保持譯文為自然道地的臺灣正體中文。"
        )
        interaction = await self._create_interaction_with_retry(
            model=self.config.model,
            system_instruction=system_instruction,
            input=repair_prompt,
            generation_config={"temperature": 0.1},
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": _SingleRepairSchema.model_json_schema(),
            },
            store=False,
        )
        usage = _extract_usage(interaction)
        raw = (interaction.output_text or "").strip()
        if not raw:
            return broken_translation, usage
        try:
            repaired = _SingleRepairSchema.model_validate_json(raw).translation
            return repaired, usage
        except Exception:
            return broken_translation, usage

    async def translate_batch(
        self,
        units: list[TranslationUnit],
        glossary: Glossary | None = None,
        previous_interaction_id: str | None = None,
        context_notes: str | None = None,
    ) -> tuple[dict[str, str], TokenUsage, str | None]:
        """翻譯單一批次段落，回傳 `(uid -> 譯文, TokenUsage, interaction_id)`。"""
        if not units:
            return {}, TokenUsage(), previous_interaction_id

        system_instruction = _build_translation_system_instruction(
            self.config.source_lang,
            glossary,
        )

        payload_items = [
            {
                "id": str(idx),
                "kind": unit.kind,
                "text": unit.text,
            }
            for idx, unit in enumerate(units)
        ]
        context_block = (
            f"【所屬章節上下文與本次重譯重點提醒（僅供語境參考，請勿把上下文納入輸出）】\n{context_notes.strip()}\n\n"
            if context_notes and context_notes.strip()
            else ""
        )
        user_prompt = (
            context_block
            + "請將以下 JSON 陣列中每一筆項目的 `text` 翻譯成道地臺灣正體中文，"
            + "嚴格保留所有 `<g id=\"N\">...</g>` 與 `<x id=\"N\"/>` 標籤，並依照 JSON Schema 回傳：\n\n"
            + json.dumps(payload_items, ensure_ascii=False, indent=2)
        )

        req_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "system_instruction": system_instruction,
            "input": user_prompt,
            "generation_config": self._build_generation_config(),
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": _BatchTranslationSchema.model_json_schema(),
            },
            "store": self.config.chain_context,
        }
        if self.config.chain_context and previous_interaction_id:
            req_kwargs["previous_interaction_id"] = previous_interaction_id

        total_usage = TokenUsage()
        parsed: _BatchTranslationSchema | None = None
        next_interaction_id: str | None = None

        # 若模型偶發輸出不完整 JSON，最多自動重試 2 次，避免整本書中斷
        for json_attempt in range(3):
            interaction = await self._create_interaction_with_retry(**req_kwargs)
            total_usage.add(_extract_usage(interaction))
            next_interaction_id = getattr(interaction, "id", None) if self.config.chain_context else None
            raw_text = (interaction.output_text or "").strip()
            try:
                parsed = _BatchTranslationSchema.model_validate_json(raw_text)
                break
            except Exception as exc:
                if json_attempt >= 2:
                    raise
                logger.warning("批次結構化 JSON 解析失敗（第 %d/3 次），自動重試：%s", json_attempt + 1, exc)
                await asyncio.sleep(1.0)

        assert parsed is not None
        by_local_id = {item.id: item.translation for item in parsed.items}

        results: dict[str, str] = {}
        missing_units: list[TranslationUnit] = []

        for idx, unit in enumerate(units):
            tr = by_local_id.get(str(idx))
            if tr is None:
                missing_units.append(unit)
                continue

            # 驗證行內標籤完整性，若異常則自動修復
            ok, err = validate_inline_tags(unit.text, tr)
            if not ok:
                logger.warning("段落 %s 行內標籤驗證失敗（%s），啟動自動修復。", unit.uid, err)
                repaired, repair_usage = await self._repair_inline_tags(
                    unit.text, tr, err, system_instruction
                )
                total_usage.add(repair_usage)
                ok2, _ = validate_inline_tags(unit.text, repaired)
                tr = repaired if ok2 else tr

            # 套用臺灣正體中文確定性在地化潤飾
            results[unit.uid] = localize_taiwan_text(tr, self.config.localization)

        # 若模型漏回少數段落，單獨補譯（僅當批次大於 1 筆時避免無窮遞迴）
        if missing_units and len(units) > 1:
            logger.warning("批次漏回 %d 筆段落，自動進行補譯。", len(missing_units))
            sub_res, sub_usage, _ = await self.translate_batch(
                missing_units,
                glossary=glossary,
                previous_interaction_id=None,
            )
            total_usage.add(sub_usage)
            results.update(sub_res)

        return results, total_usage, next_interaction_id


def build_translation_batches(
    units: list[TranslationUnit],
    max_chars: int = 3200,
    max_units: int = 24,
) -> list[list[TranslationUnit]]:
    """依章節與字數上限將待譯單元切分為最佳批次清單。"""
    batches: list[list[TranslationUnit]] = []
    current_batch: list[TranslationUnit] = []
    current_chars = 0
    current_section: str | None = None

    for unit in units:
        ulen = len(unit.text)
        section_changed = current_section is not None and unit.section != current_section
        exceeds_limit = (
            len(current_batch) >= max_units
            or (current_batch and current_chars + ulen > max_chars)
        )
        if current_batch and (section_changed or exceeds_limit):
            batches.append(current_batch)
            current_batch = []
            current_chars = 0

        current_batch.append(unit)
        current_chars += ulen
        current_section = unit.section

    if current_batch:
        batches.append(current_batch)

    return batches
