"""基於官方 Google GenAI SDK（Interactions API Function Calling）的自主翻譯出版總編 Agent。

能力：
- 以自然語言接收使用者的翻譯、簡轉臺、批次整理、術語訂正與品質審稿目標。
- 透過 Interactions API 的 `tools` + `function_call` / `function_result` + `previous_interaction_id`
  執行多輪「規劃 → 掃描檢視 → 決策選引擎 → 翻譯／轉寫 → 品質健檢 → 模型升級閉環修復 → 彙報」流程。
- 內建「健檢驅動模型升級閉環（Audit-Driven Model Escalation Loop）」與單段重試上限安全防護（1~2 次），
  輕微格式／簡體問題走零成本 OpenCC 修復，嚴重漏譯／術語違規則自動依階梯升級高階模型局部重譯並覆寫快取。
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from tw_doc_translator.auditor import (
    audit_document,
    detect_document_language,
    next_escalation_model,
    repair_document_async,
    run_audit_escalation_loop_async,
)
from tw_doc_translator.models import (
    DEFAULT_ESCALATION_LADDER,
    DocumentFormat,
    Glossary,
    GlossaryEntry,
    TokenUsage,
    TranslationConfig,
    TranslationMode,
)
from tw_doc_translator.pipeline import (
    default_output_path,
    extract_document_glossary_async,
    translate_document_async,
)
from tw_doc_translator.translator import (
    GlobalRateLimitGate,
    _extract_usage,
    _format_error_detail,
    _is_rate_limit_error,
    _is_retryable_error,
)


class AgentEvent(BaseModel):
    """Agent 執行過程中的即時事件（供 CLI 與 Web UI 串流顯示）。"""

    type: Literal["status", "tool_call", "tool_result", "reply", "error"]
    step: int = 0
    tool_name: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_preview: str = ""
    message: str = ""


class AgentRunResult(BaseModel):
    """單輪 Agent 對話／自主任務執行結果。"""

    reply: str
    model_used: str = ""
    interaction_id: str | None = None
    steps_taken: int = 0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)


def _build_agent_system_instruction(
    escalation_ladder: list[str],
    max_unit_escalations: int,
    quality_threshold: float,
) -> str:
    ladder_str = " -> ".join(escalation_ladder)
    return f"""你是「臺灣正體中文無損文件翻譯出版總編 Agent」。
你擁有掃描資料夾、檢視文件與語系、抽取／編輯全書術語表、執行無損翻譯（Gemini AI 或免金鑰離線 OpenCC 簡轉臺）、全書品質健檢（`audit_file`）、指定段落局部修復（`repair_file`）與健檢驅動模型升級閉環（`audit_and_escalate`）的完整工具。

【核心工作準則】
1. 全面使用**臺灣正體中文**回應，精簡扼要、條理分明。
2. 收到翻譯或整理請求時，先用 `inspect_and_detect`（或 `scan_folder`）了解檔案格式、字數與語言，再決定最佳策略：
   - 若檔案是**簡體中文**：依使用者需求選擇「離線極速 OpenCC（`engine="opencc"`，免額外 Token、1 秒完成）」或「Gemini AI 簡轉臺精校（`source_lang="Simplified Chinese"`）」。
   - 若檔案是**英文或其他外文**：使用 `engine="gemini"`（長書優先搭配階梯初階模型並設定 `concurrency=2`～`3` 以減少 429）。
   - 若使用者有特定專有名詞要求，先透過 `save_glossary` 寫入 `glossary.json` 再翻譯。
3. **健檢不通過自動升級模型局部重譯（Audit-Driven Model Escalation Loop）**：
   - 初次翻譯完成後，務必進行品質把關（可直接呼叫 `audit_and_escalate` 一次完成閉環，或先呼叫 `audit_file` 檢視結果再分流修復）。
   - 品質門檻：品質分數須達 `{quality_threshold:.1f}` 分以上且 `severe_uids` 為空。
   - 異常分流策略：
     * **輕微問題（`minor_uids`：殘留簡體字、大陸慣用語、標點）**：一律優先呼叫 `repair_file(..., engine="opencc", target_uids=minor_uids)` 進行零成本修復。
     * **嚴重問題（`severe_uids`：外文段落漏譯、嚴重違反 `glossary.json`）**：依模型升級階梯 **`{ladder_str}`** 升級至下一階高階模型（可參考 `audit_file` 回傳的 `suggested_next_model`），呼叫 `repair_file(..., engine="gemini", model=<下一階模型>, target_uids=severe_uids, glossary_path=...)` 帶入章節上下文與術語表局部重譯，覆寫快取並無損回寫。
   - **安全防護（Guardrails）**：單一段落最多只允許升級重譯 **`{max_unit_escalations}`** 次（系統會自動攔截並回報 `skipped_max_retry_uids`）。若已達上限或已達最高階模型仍有異常，請停止重試並於報告中標註建議人工覆核，切勿陷入無窮迴圈。
4. **最終執行摘要回報（必須包含）**：
   任務結束回覆使用者時，請以清晰條列彙報：
   - 初次翻譯使用模型（與輸出檔案路徑）
   - 健檢發現的問題總數（區分輕微／嚴重）
   - 自動透過 OpenCC 零成本修復的段落數
   - 升級高階模型重譯的段落數與升級模型階梯軌跡（若有達上限跳過者一併列出）
   - 最終品質分數與通過狀態（通過／帶警告通過／建議人工覆核）
5. 若工具執行失敗，請誠實說明原因與解法，絕不編造不存在的輸出檔案。"""


_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "scan_folder",
        "description": "掃描指定資料夾內所有支援的文件（EPUB、DOCX、ODT、PDF、HTML、Markdown），回傳檔案清單與大小。",
        "parameters": {
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "欲掃描的資料夾路徑（可為相對或絕對路徑）。"},
                "recursive": {"type": "boolean", "description": "是否遞迴掃描子資料夾，預設 false。"},
            },
            "required": ["directory"],
        },
    },
    {
        "type": "function",
        "name": "inspect_and_detect",
        "description": "免消耗 API Token，解析單份文件結構（段落數、字元數、圖片、字型、目錄、超連結）並自動偵測主要語言與推薦引擎。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "來源文件路徑。"},
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "extract_glossary",
        "description": "利用 Gemini 自動抽取整份文件的專有名詞術語表與風格指南，並可存為 JSON 檔供後續翻譯或審稿使用。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "來源文件路徑。"},
                "output_glossary_path": {"type": "string", "description": "術語表輸出 JSON 路徑（省略則自動命名）。"},
                "source_lang": {"type": "string", "description": "來源語言，預設 auto。"},
                "model": {"type": "string", "description": "選填模型名稱，預設跟隨翻譯模型。"},
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "save_glossary",
        "description": "建立或覆寫一份自訂術語表 JSON 檔，供翻譯或離線簡轉臺強制套用統一譯名。",
        "parameters": {
            "type": "object",
            "properties": {
                "glossary_path": {"type": "string", "description": "術語表 JSON 檔案路徑。"},
                "terms": {
                    "type": "object",
                    "description": "原文 -> 臺灣正體中文譯名 的鍵值對應表。",
                    "additionalProperties": {"type": "string"},
                },
                "book_title": {"type": "string", "description": "選填書名譯名。"},
                "style_guide": {"type": "string", "description": "選填文體風格說明。"},
            },
            "required": ["glossary_path", "terms"],
        },
    },
    {
        "type": "function",
        "name": "translate_file",
        "description": "將單份文件（EPUB/DOCX/ODT/PDF/HTML/Markdown）無損翻譯或簡轉臺為臺灣正體中文，完整保留排版、圖片、字型、目錄與內部連結；自動記錄來源檔、初次模型與術語表路徑供後續健檢升級使用。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "來源文件路徑。"},
                "output_path": {"type": "string", "description": "輸出檔案路徑（省略則自動加 _zh-TW 或 _bilingual）。"},
                "engine": {
                    "type": "string",
                    "enum": ["auto", "gemini", "opencc"],
                    "description": "auto（自動依語系選擇）、gemini（AI 深度翻譯）或 opencc（免金鑰離線極速簡轉臺）。",
                },
                "mode": {
                    "type": "string",
                    "enum": ["zh-tw", "bilingual"],
                    "description": "zh-tw（純臺灣正體中文）或 bilingual（雙語對照）。",
                },
                "model": {"type": "string", "description": "Gemini 模型（如 gemini-3.5-flash-lite、gemini-4-hydrogen、gemini-4-neon）。"},
                "source_lang": {"type": "string", "description": "來源語言（auto、Simplified Chinese、English、Japanese 等）。"},
                "thinking_level": {
                    "type": "string",
                    "enum": ["minimal", "low", "medium", "high"],
                    "description": "推理強度，預設 low（搭配 flash-lite 可用 minimal）。",
                },
                "concurrency": {"type": "integer", "description": "並行請求數（1~8，預設 2 以減少 429）。"},
                "glossary_path": {"type": "string", "description": "選填自訂術語表 JSON 路徑。"},
                "opencc_profile": {
                    "type": "string",
                    "enum": ["s2twp", "s2tw", "s2t"],
                    "description": "engine=opencc 時的轉換規則，預設 s2twp。",
                },
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "audit_file",
        "description": "對譯檔執行全面臺灣正體中文品質健檢，回傳結構化嚴重度分類（minor_uids 與 severe_uids）、章節位置、門檻判定與建議下一階升級模型。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "待檢譯檔路徑。"},
                "glossary_path": {"type": "string", "description": "選填術語表 JSON 路徑（省略時自動沿用該檔翻譯時生成的術語表）。"},
                "mode": {
                    "type": "string",
                    "enum": ["zh-tw", "bilingual"],
                    "description": "文件模式（雙語對照會略過原文漏譯警示）。",
                },
                "quality_threshold": {"type": "number", "description": "通過門檻分數（0~100，預設 98.0）。"},
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "repair_file",
        "description": "對特定異常段落（target_uids）或全部健檢異常段進行局部修復；支援 engine=opencc 零成本修輕微問題，或 engine=gemini 指定升級模型帶入上下文與術語表重譯並覆寫快取（內建單段最大升級次數安全防護）。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "待修復的譯檔路徑。"},
                "output_path": {"type": "string", "description": "修復後輸出路徑（省略時就地覆寫 file_path）。"},
                "engine": {
                    "type": "string",
                    "enum": ["opencc", "gemini"],
                    "description": "opencc（零成本修正簡體／大陸用語／標點）或 gemini（升級高階模型帶上下文局部重譯）。",
                },
                "model": {"type": "string", "description": "engine=gemini 時指定使用的升級模型名稱（例如 gemini-4-hydrogen 或 gemini-4-neon）。"},
                "target_uids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "選填：僅修復指定的段落 UID 清單（如 audit_file 回傳的 minor_uids 或 severe_uids）。",
                },
                "source_file_path": {"type": "string", "description": "選填：原始外文檔案路徑，供 AI 以原句重譯並覆寫原快取（省略時自動由紀錄推斷）。"},
                "glossary_path": {"type": "string", "description": "選填術語表 JSON 路徑。"},
                "include_context": {"type": "boolean", "description": "升級重譯時是否注入同章節前後文脈絡，預設 true。"},
                "max_units": {"type": "integer", "description": "單次最多修復段落數，預設 80。"},
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "audit_and_escalate",
        "description": "一鍵執行完整的「健檢不通過自動升級模型局部重譯」閉環：先以 OpenCC 零成本清理輕微問題，再依模型升級階梯逐階以高階模型局部重譯嚴重問題並覆寫快取，嚴格遵守單段最大重試上限並回傳完整執行摘要。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "待健檢與升級修復的譯檔路徑。"},
                "output_path": {"type": "string", "description": "輸出路徑（省略時就地更新 file_path）。"},
                "initial_model": {"type": "string", "description": "初次翻譯使用的模型（省略時自動從本輪紀錄推斷）。"},
                "source_file_path": {"type": "string", "description": "原始來源檔路徑（省略時自動推斷）。"},
                "glossary_path": {"type": "string", "description": "術語表 JSON 路徑（省略時自動推斷）。"},
                "ladder": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "選填覆寫模型升級階梯（預設 gemini-3.5-flash-lite -> gemini-4-hydrogen -> gemini-4-neon）。",
                },
                "max_unit_escalations": {
                    "type": "integer",
                    "description": "單一段落最多升級重譯次數上限（1~2 次，預設跟隨 Agent 設定）。",
                },
            },
            "required": ["file_path"],
        },
    },
]


_DEFAULT_AGENT_FALLBACKS = [
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-4-neon",
]


def _is_service_overloaded_error(exc: Exception) -> bool:
    """判斷是否屬於 503 高負載／暫時不可用錯誤，適合自動切換備援模型。"""
    msg = _format_error_detail(exc).lower()
    return any(
        sig in msg
        for sig in ("503", "service_unavailable", "high demand", "overloaded", "unavailable")
    )


class TranslationAgent:
    """基於 Interactions API Function Calling 的多輪自主翻譯出版 Agent。"""

    def __init__(
        self,
        *,
        model: str = "gemini-4-hydrogen",
        translation_model: str = "gemini-3.5-flash-lite",
        fallback_models: list[str] | None = None,
        escalation_ladder: list[str] | None = None,
        max_unit_escalations: int = 2,
        audit_quality_threshold: float = 98.0,
        api_key: str | None = None,
        base_dir: Path | str | None = None,
        cache_path: str | None = ".tw_translator_cache.sqlite3",
        max_steps: int = 12,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model
        self.translation_model = translation_model
        self.fallback_models = (
            list(fallback_models)
            if fallback_models is not None
            else list(_DEFAULT_AGENT_FALLBACKS)
        )
        self.escalation_ladder = (
            list(escalation_ladder)
            if escalation_ladder is not None
            else list(DEFAULT_ESCALATION_LADDER)
        )
        self.max_unit_escalations = max(1, min(2, int(max_unit_escalations)))
        self.audit_quality_threshold = float(audit_quality_threshold)
        self.base_dir = Path(base_dir).resolve() if base_dir else Path.cwd().resolve()
        self.cache_path = cache_path
        self.max_steps = max(1, min(30, max_steps))
        self.previous_interaction_id: str | None = None
        self.rate_limit_gate = GlobalRateLimitGate()
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY")

        # 追蹤本會話中各譯檔的來源檔、初次模型與術語表路徑，以及每個 (file, uid) 的升級重譯次數護欄
        self._translation_records: dict[str, dict[str, str]] = {}
        self._unit_escalation_counts: dict[tuple[str, str], int] = {}

        if client is not None:
            self.client = client
        else:
            if not self._api_key:
                raise ValueError(
                    "啟動翻譯總編 Agent 需要 Gemini API 金鑰。請設定 GEMINI_API_KEY 或傳入 api_key。"
                )
            self.client = genai.Client(
                api_key=self._api_key,
                http_options=genai_types.HttpOptions(
                    retry_options=genai_types.HttpRetryOptions(attempts=1)
                ),
            )

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = (self.base_dir / p).resolve()
        return p

    async def _call_llm_with_retry(
        self,
        *,
        on_event: Callable[[AgentEvent], None] | None = None,
        step_num: int = 1,
        **kwargs: Any,
    ) -> Any:
        """呼叫 Interactions API；若主模型持續 503 高負載，自動無縫切換至可用備援模型。"""
        candidates = [self.model] + [m for m in self.fallback_models if m != self.model]
        last_exc: Exception | None = None

        for idx, cand_model in enumerate(candidates):
            call_kwargs = dict(kwargs)
            call_kwargs["model"] = cand_model
            if idx > 0 and isinstance(call_kwargs.get("input"), str):
                call_kwargs.pop("previous_interaction_id", None)

            max_attempts = 2 if (idx < len(candidates) - 1) else 4
            for attempt in range(max_attempts):
                await self.rate_limit_gate.wait_if_cooling_down()
                try:
                    res = await asyncio.wait_for(
                        self.client.aio.interactions.create(timeout=90.0, **call_kwargs),
                        timeout=105.0,
                    )
                    self.rate_limit_gate.record_success()
                    if cand_model != self.model:
                        self.model = cand_model
                    return res
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if not _is_retryable_error(exc):
                        raise
                    if _is_rate_limit_error(exc):
                        await self.rate_limit_gate.trigger_429(exc)
                        continue
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(min(8.0, 1.5 ** attempt))
                        continue
                    if _is_service_overloaded_error(exc) and idx + 1 < len(candidates):
                        nxt = candidates[idx + 1]
                        if on_event is not None:
                            on_event(
                                AgentEvent(
                                    type="status",
                                    step=step_num,
                                    message=f"模型 {cand_model} 暫時高負載（503），自動切換備援模型 {nxt} 繼續執行……",
                                )
                            )
                        break
                    raise

        assert last_exc is not None
        raise last_exc

    async def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """分派並執行 Agent 選擇的工具，統一回傳可 JSON 序列化的結果字典。"""
        try:
            if name == "scan_folder":
                target = self._resolve_path(str(args.get("directory", ".")))
                recursive = bool(args.get("recursive", False))
                if not target.is_dir():
                    return {"ok": False, "error": f"找不到資料夾：{target}"}
                iterator = target.rglob("*") if recursive else target.glob("*")
                found: list[dict[str, Any]] = []
                for p in sorted(iterator):
                    if not p.is_file():
                        continue
                    try:
                        fmt = DocumentFormat.from_path(p)
                    except ValueError:
                        continue
                    found.append(
                        {
                            "path": str(p),
                            "name": p.name,
                            "format": fmt.value,
                            "size_kb": round(p.stat().st_size / 1024.0, 1),
                        }
                    )
                return {"ok": True, "directory": str(target), "count": len(found), "files": found[:100]}

            if name == "inspect_and_detect":
                fpath = self._resolve_path(str(args["file_path"]))
                det = await asyncio.to_thread(detect_document_language, fpath)
                return {"ok": True, **det.model_dump()}

            if name == "extract_glossary":
                fpath = self._resolve_path(str(args["file_path"]))
                out_raw = str(args.get("output_glossary_path") or "").strip()
                out_path = self._resolve_path(out_raw) if out_raw else fpath.with_name(f"{fpath.stem}_glossary.json")
                cfg = TranslationConfig(
                    model=str(args.get("model") or self.translation_model),
                    source_lang=str(args.get("source_lang") or "auto"),
                    api_key=self._api_key,
                    auto_glossary=True,
                )
                glossary, usage = await extract_document_glossary_async(
                    fpath, config=cfg, client=self.client
                )
                glossary.save_json(out_path)
                return {
                    "ok": True,
                    "glossary_path": str(out_path),
                    "book_title": glossary.book_title,
                    "style_guide": glossary.style_guide,
                    "entry_count": len(glossary.entries),
                    "top_entries": [e.model_dump() for e in glossary.entries[:20]],
                    "usage": usage.model_dump(),
                }

            if name == "save_glossary":
                gpath = self._resolve_path(str(args["glossary_path"]))
                terms = args.get("terms") or {}
                entries = [
                    GlossaryEntry(source=str(k), target=str(v))
                    for k, v in terms.items()
                    if str(k).strip() and str(v).strip()
                ]
                g = Glossary(
                    book_title=str(args.get("book_title") or ""),
                    style_guide=str(args.get("style_guide") or ""),
                    entries=entries,
                )
                if gpath.is_file():
                    try:
                        existing = Glossary.load_json(gpath)
                        g = existing.merge(g)
                    except Exception:
                        pass
                gpath.parent.mkdir(parents=True, exist_ok=True)
                g.save_json(gpath)
                return {"ok": True, "glossary_path": str(gpath), "entry_count": len(g.entries)}

            if name == "translate_file":
                fpath = self._resolve_path(str(args["file_path"]))
                engine_choice = str(args.get("engine") or "auto").lower()
                source_lang = str(args.get("source_lang") or "auto")
                if engine_choice == "auto":
                    det = await asyncio.to_thread(detect_document_language, fpath)
                    engine_choice = det.recommended_engine
                    if source_lang == "auto":
                        source_lang = det.recommended_source_lang

                mode_val = TranslationMode(str(args.get("mode") or "zh-tw"))
                out_raw = str(args.get("output_path") or "").strip()
                out_path = self._resolve_path(out_raw) if out_raw else default_output_path(fpath, mode_val)

                custom_g: Glossary | None = None
                g_raw = str(args.get("glossary_path") or "").strip()
                resolved_g_path = ""
                if g_raw:
                    g_obj_path = self._resolve_path(g_raw)
                    custom_g = Glossary.load_json(g_obj_path)
                    resolved_g_path = str(g_obj_path)

                model_name = str(args.get("model") or self.translation_model)
                tl = str(args.get("thinking_level") or ("minimal" if "flash-lite" in model_name else "low"))

                cfg = TranslationConfig(
                    engine="opencc" if engine_choice == "opencc" else "gemini",
                    opencc_profile=str(args.get("opencc_profile") or "s2twp"),  # type: ignore[arg-type]
                    model=model_name,
                    mode=mode_val,
                    source_lang=source_lang,
                    api_key=self._api_key,
                    auto_glossary=(engine_choice != "opencc" and custom_g is None),
                    custom_glossary=custom_g,
                    thinking_level=tl,  # type: ignore[arg-type]
                    concurrency=max(1, min(8, int(args.get("concurrency") or 2))),
                    use_cache=bool(self.cache_path),
                    cache_path=self.cache_path,
                    escalation_ladder=self.escalation_ladder,
                    max_unit_escalations=self.max_unit_escalations,
                    audit_quality_threshold=self.audit_quality_threshold,
                )
                res = await translate_document_async(
                    fpath,
                    output_path=out_path,
                    config=cfg,
                    client=self.client if cfg.engine == "gemini" else None,
                )

                # 若本次自動抽出了術語表且尚無檔案，自動存一份同目錄 glossary.json 供後續健檢／升級重譯使用
                if not resolved_g_path and res.glossary.entries:
                    auto_g_path = out_path.with_name(f"{out_path.stem}_glossary.json")
                    res.glossary.save_json(auto_g_path)
                    resolved_g_path = str(auto_g_path)

                # 記錄本次翻譯的來源檔、初次模型與術語表路徑，供後續健檢與升級閉環自動承接
                self._translation_records[str(out_path.resolve())] = {
                    "source_path": str(fpath.resolve()),
                    "initial_model": res.model,
                    "current_model": res.model,
                    "glossary_path": resolved_g_path,
                    "source_lang": source_lang,
                }

                return {
                    "ok": True,
                    "output_path": res.output_path,
                    "source_path": str(fpath),
                    "glossary_path": resolved_g_path,
                    "format": res.format.value,
                    "mode": res.mode.value,
                    "model": res.model,
                    "total_units": res.total_units,
                    "translated_units": res.translated_units,
                    "cached_units": res.cached_units,
                    "glossary_count": len(res.glossary.entries),
                    "elapsed_seconds": round(res.elapsed_seconds, 2),
                    "usage": res.usage.model_dump(),
                }

            if name == "audit_file":
                fpath = self._resolve_path(str(args["file_path"]))
                rec = self._translation_records.get(str(fpath.resolve()), {})
                g_raw = str(args.get("glossary_path") or rec.get("glossary_path") or "").strip()
                glossary = Glossary.load_json(self._resolve_path(g_raw)) if g_raw and self._resolve_path(g_raw).is_file() else None
                mode_val = TranslationMode(str(args.get("mode") or "zh-tw"))
                threshold = float(args.get("quality_threshold") or self.audit_quality_threshold)
                report = await asyncio.to_thread(
                    audit_document,
                    fpath,
                    glossary=glossary,
                    mode=mode_val,
                    quality_threshold=threshold,
                    max_issues=60,
                )
                cur_model = rec.get("current_model") or self.translation_model
                suggested_next = next_escalation_model(cur_model, self.escalation_ladder)
                return {
                    "ok": True,
                    "current_model": cur_model,
                    "escalation_ladder": self.escalation_ladder,
                    "suggested_next_model": suggested_next,
                    "glossary_path": g_raw,
                    **report.model_dump(),
                }

            if name == "repair_file":
                fpath = self._resolve_path(str(args["file_path"]))
                fkey = str(fpath.resolve())
                rec = self._translation_records.get(fkey, {})
                out_raw = str(args.get("output_path") or "").strip()
                out_path = self._resolve_path(out_raw) if out_raw else fpath
                g_raw = str(args.get("glossary_path") or rec.get("glossary_path") or "").strip()
                glossary = Glossary.load_json(self._resolve_path(g_raw)) if g_raw and self._resolve_path(g_raw).is_file() else None
                src_raw = str(args.get("source_file_path") or rec.get("source_path") or "").strip()
                src_path = self._resolve_path(src_raw) if src_raw else None

                eng = str(args.get("engine") or "opencc").lower()
                requested_uids_raw = args.get("target_uids")
                requested_uids: list[str] | None = (
                    [str(u) for u in requested_uids_raw] if isinstance(requested_uids_raw, list) else None
                )

                # 安全防護（Guardrail）：針對 Gemini AI 升級重譯強制檢查單段最大升級重譯次數上限
                skipped_max_retry: list[str] = []
                effective_uids = requested_uids
                if eng == "gemini":
                    if effective_uids is None:
                        pre_rep = await asyncio.to_thread(
                            audit_document,
                            fpath,
                            glossary=glossary,
                            quality_threshold=self.audit_quality_threshold,
                            max_issues=500,
                        )
                        effective_uids = list(pre_rep.severe_uids or [iss.uid for iss in pre_rep.issues])

                    filtered_uids: list[str] = []
                    for uid in dict.fromkeys(effective_uids):
                        cnt = self._unit_escalation_counts.get((fkey, uid), 0)
                        if cnt >= self.max_unit_escalations:
                            skipped_max_retry.append(uid)
                        else:
                            filtered_uids.append(uid)

                    if not filtered_uids and skipped_max_retry:
                        cur_rep = await asyncio.to_thread(
                            audit_document,
                            fpath,
                            glossary=glossary,
                            quality_threshold=self.audit_quality_threshold,
                            max_issues=60,
                        )
                        return {
                            "ok": True,
                            "guardrail_triggered": True,
                            "message": f"指定段落均已達單段最大升級重譯上限（{self.max_unit_escalations} 次），已自動停止重試以節省 Token。",
                            "output_path": str(fpath),
                            "repaired_unit_count": 0,
                            "skipped_max_retry_uids": skipped_max_retry,
                            "before_score": cur_rep.quality_score,
                            "after_score": cur_rep.quality_score,
                            "remaining_severe_uids": cur_rep.severe_uids,
                        }
                    effective_uids = filtered_uids

                # 若未指定升級模型且為 gemini，自動從當前模型升級至階梯下一階
                cur_model = rec.get("current_model") or self.translation_model
                chosen_model = str(args.get("model") or "").strip()
                if eng == "gemini" and not chosen_model:
                    chosen_model = next_escalation_model(cur_model, self.escalation_ladder) or cur_model

                tl = "low" if chosen_model.startswith("gemini-4-") else "minimal"
                cfg = TranslationConfig(
                    engine="opencc" if eng == "opencc" else "gemini",
                    model=chosen_model or self.translation_model,
                    source_lang=rec.get("source_lang", "auto"),
                    api_key=self._api_key,
                    custom_glossary=glossary,
                    thinking_level=tl,  # type: ignore[arg-type]
                    use_cache=bool(self.cache_path),
                    cache_path=self.cache_path,
                    escalation_ladder=self.escalation_ladder,
                    max_unit_escalations=self.max_unit_escalations,
                    audit_quality_threshold=self.audit_quality_threshold,
                )
                overwrite_models = [chosen_model]
                if rec.get("initial_model"):
                    overwrite_models.append(rec["initial_model"])
                if cur_model:
                    overwrite_models.append(cur_model)

                rep = await repair_document_async(
                    fpath,
                    output_path=out_path,
                    config=cfg,
                    glossary=glossary,
                    target_uids=effective_uids,
                    source_file_path=src_path,
                    cache_overwrite_models=overwrite_models,
                    include_context=bool(args.get("include_context", True)),
                    max_units=max(1, min(200, int(args.get("max_units") or 80))),
                    client=self.client if cfg.engine == "gemini" else None,
                )

                if eng == "gemini":
                    for uid in rep.repaired_uids:
                        self._unit_escalation_counts[(fkey, uid)] = (
                            self._unit_escalation_counts.get((fkey, uid), 0) + 1
                        )
                    if fkey in self._translation_records:
                        self._translation_records[fkey]["current_model"] = cfg.model
                    if str(out_path.resolve()) != fkey and fkey in self._translation_records:
                        self._translation_records[str(out_path.resolve())] = dict(self._translation_records[fkey])

                return {
                    "ok": True,
                    "output_path": rep.output_path,
                    "repaired_unit_count": rep.repaired_unit_count,
                    "repaired_uids": rep.repaired_uids,
                    "opencc_repaired_count": rep.opencc_repaired_count,
                    "ai_repaired_count": rep.ai_repaired_count,
                    "skipped_max_retry_uids": skipped_max_retry,
                    "engine_used": rep.engine_used,
                    "before_score": rep.before_score,
                    "after_score": rep.after_score,
                    "before_issues": rep.before_issues,
                    "after_issues": rep.after_issues,
                    "remaining_minor_uids": rep.after_report.minor_uids,
                    "remaining_severe_uids": rep.after_report.severe_uids,
                    "passed_threshold": rep.after_report.passed_threshold,
                    "usage": rep.usage.model_dump(),
                }

            if name == "audit_and_escalate":
                fpath = self._resolve_path(str(args["file_path"]))
                fkey = str(fpath.resolve())
                rec = self._translation_records.get(fkey, {})
                out_raw = str(args.get("output_path") or "").strip()
                out_path = self._resolve_path(out_raw) if out_raw else fpath
                src_raw = str(args.get("source_file_path") or rec.get("source_path") or "").strip()
                src_path = self._resolve_path(src_raw) if src_raw else None
                g_raw = str(args.get("glossary_path") or rec.get("glossary_path") or "").strip()
                glossary = Glossary.load_json(self._resolve_path(g_raw)) if g_raw and self._resolve_path(g_raw).is_file() else None
                init_model = str(args.get("initial_model") or rec.get("initial_model") or self.translation_model)
                ladder_arg = args.get("ladder")
                active_ladder = (
                    [str(m) for m in ladder_arg if str(m).strip()]
                    if isinstance(ladder_arg, list) and ladder_arg
                    else self.escalation_ladder
                )
                max_esc = max(1, min(2, int(args.get("max_unit_escalations") or self.max_unit_escalations)))

                cfg = TranslationConfig(
                    engine="gemini",
                    model=init_model,
                    source_lang=rec.get("source_lang", "auto"),
                    api_key=self._api_key,
                    custom_glossary=glossary,
                    use_cache=bool(self.cache_path),
                    cache_path=self.cache_path,
                    escalation_ladder=active_ladder,
                    max_unit_escalations=max_esc,
                    audit_quality_threshold=self.audit_quality_threshold,
                )
                summary = await run_audit_escalation_loop_async(
                    fpath,
                    output_path=out_path,
                    initial_model=init_model,
                    source_file_path=src_path,
                    config=cfg,
                    glossary=glossary,
                    ladder=active_ladder,
                    max_unit_escalations=max_esc,
                    client=self.client,
                )
                # 同步記錄已升級次數與最新模型
                for step_rec in summary.escalation_history:
                    for uid in step_rec.attempted_uids:
                        self._unit_escalation_counts[(fkey, uid)] = (
                            self._unit_escalation_counts.get((fkey, uid), 0) + 1
                        )
                if fkey in self._translation_records:
                    self._translation_records[fkey]["current_model"] = summary.final_model

                return {"ok": True, **summary.model_dump(exclude={"final_report"})}

            return {"ok": False, "error": f"未知的工具名稱：{name}"}
        except Exception as exc:
            return {"ok": False, "error": _format_error_detail(exc)}

    async def run(
        self,
        user_message: str,
        *,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> AgentRunResult:
        """執行一輪自主目標規劃與多步驟工具呼叫，直到完成並回覆使用者。"""
        def _emit(ev: AgentEvent) -> None:
            if on_event is not None:
                on_event(ev)

        total_usage = TokenUsage()
        executed_calls: list[dict[str, Any]] = []
        current_input: Any = user_message
        prev_id = self.previous_interaction_id
        sys_instruction = _build_agent_system_instruction(
            self.escalation_ladder,
            self.max_unit_escalations,
            self.audit_quality_threshold,
        )

        gen_cfg: dict[str, Any] = {"temperature": 0.2}
        if not self.model.lower().startswith("gemma-"):
            gen_cfg["thinking_level"] = "low"

        for step_num in range(1, self.max_steps + 1):
            _emit(AgentEvent(type="status", step=step_num, message=f"總編 Agent 思考與規劃中（第 {step_num} 步）……"))

            req_kwargs: dict[str, Any] = {
                "model": self.model,
                "system_instruction": sys_instruction,
                "input": current_input,
                "tools": _TOOL_DECLARATIONS,
                "generation_config": gen_cfg,
                "store": True,
            }
            if prev_id:
                req_kwargs["previous_interaction_id"] = prev_id

            interaction = await self._call_llm_with_retry(
                on_event=_emit,
                step_num=step_num,
                **req_kwargs,
            )
            prev_id = getattr(interaction, "id", prev_id)
            self.previous_interaction_id = prev_id
            total_usage.add(_extract_usage(interaction))

            steps = getattr(interaction, "steps", None) or []
            fc_steps = [s for s in steps if getattr(s, "type", None) == "function_call"]

            if not fc_steps:
                final_text = (getattr(interaction, "output_text", None) or "").strip()
                if not final_text:
                    final_text = "任務已完成。"
                _emit(AgentEvent(type="reply", step=step_num, message=final_text))
                return AgentRunResult(
                    reply=final_text,
                    model_used=self.model,
                    interaction_id=prev_id,
                    steps_taken=step_num,
                    tool_calls=executed_calls,
                    usage=total_usage,
                )

            result_blocks: list[dict[str, Any]] = []
            for fc in fc_steps:
                fn_name = str(getattr(fc, "name", ""))
                fn_id = str(getattr(fc, "id", ""))
                fn_args = dict(getattr(fc, "arguments", None) or {})
                _emit(
                    AgentEvent(
                        type="tool_call",
                        step=step_num,
                        tool_name=fn_name,
                        arguments=fn_args,
                        message=f"呼叫工具 `{fn_name}`",
                    )
                )

                tool_out = await self._execute_tool(fn_name, fn_args)
                preview = json.dumps(tool_out, ensure_ascii=False)[:320]
                executed_calls.append({"name": fn_name, "arguments": fn_args, "result": tool_out})
                _emit(
                    AgentEvent(
                        type="tool_result",
                        step=step_num,
                        tool_name=fn_name,
                        result_preview=preview,
                        message=f"工具 `{fn_name}` 執行{'成功' if tool_out.get('ok') else '失敗'}",
                    )
                )

                result_blocks.append(
                    {
                        "type": "function_result",
                        "name": fn_name,
                        "call_id": fn_id,
                        "result": [{"type": "text", "text": json.dumps(tool_out, ensure_ascii=False)}],
                    }
                )

            current_input = result_blocks

        timeout_msg = f"已達單次自主執行上限（{self.max_steps} 步），請檢視目前進度後再指示下一步。"
        _emit(AgentEvent(type="reply", step=self.max_steps, message=timeout_msg))
        return AgentRunResult(
            reply=timeout_msg,
            model_used=self.model,
            interaction_id=prev_id,
            steps_taken=self.max_steps,
            tool_calls=executed_calls,
            usage=total_usage,
        )
