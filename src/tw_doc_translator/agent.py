"""基於官方 Google GenAI SDK（Interactions API Function Calling）的自主翻譯出版總編 Agent。

能力：
- 以自然語言接收使用者的翻譯、簡轉臺、批次整理、術語訂正與品質審稿目標。
- 透過 Interactions API 的 `tools` + `function_call` / `function_result` + `previous_interaction_id`
  執行多輪「規劃 → 掃描檢視 → 決策選引擎 → 翻譯／轉寫 → 品質健檢 → 局部修復 → 回報」自主迴圈。
- 內建 429 全域冷卻保護與即時事件回呼（供 CLI 與 Web UI 對話助理即時顯示每個工具動作）。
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
    repair_document_async,
)
from tw_doc_translator.models import (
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


_AGENT_SYSTEM_INSTRUCTION = """你是「臺灣正體中文無損文件翻譯出版總編 Agent」。
你擁有掃描資料夾、檢視文件與語系、抽取／編輯全書術語表、執行無損翻譯（Gemini AI 或免金鑰離線 OpenCC 簡轉臺）、全書品質健檢（audit）與局部自動修復（repair）的完整工具。

【核心工作準則】
1. 全面使用**臺灣正體中文**回應，精簡扼要、條理分明。
2. 收到翻譯或整理請求時，請先用 `inspect_and_detect`（或 `scan_folder`）了解檔案格式、字數與語言，再決定最佳策略：
   - 若檔案是**簡體中文**：優先詢問或依使用者需求選擇「離線極速 OpenCC（`engine="opencc"`，免額外 Token、1 秒完成）」或「Gemini AI 簡轉臺精校（`source_lang="Simplified Chinese"`）」。
   - 若檔案是**英文或其他外文**：使用 `engine="gemini"`（長書優先搭配 `gemini-3.5-flash-lite` 搭配 `concurrency=2`～`3` 以兼顧速度與避免 429；精譯則用 `gemini-4-hydrogen` 或 `gemini-4-neon`）。
   - 若使用者有特定專有名詞要求（例如保留某些英文術語或指定譯名），先透過 `custom_terms_json` 或 `save_glossary` 寫入術語表再翻譯。
3. **翻譯完成後的自主品質把關**：
   - 翻譯完畢後，主動呼叫 `audit_file` 檢查譯檔品質分數（殘留外文、簡體字、中國大陸用語、標點與術語一致性）。
   - 若健檢發現問題（`issue_count > 0`），主動呼叫 `repair_file` 僅對問題段落進行局部修復，並在最終回覆附上「修復前後品質分數」與輸出檔案路徑。
4. 若工具執行失敗（如找不到檔案或 API 429），請誠實向使用者說明原因與具體解法，絕不編造不存在的輸出檔案。"""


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
                "model": {"type": "string", "description": "選填模型名稱，預設跟隨 Agent 模型。"},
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
        "description": "將單份文件（EPUB/DOCX/ODT/PDF/HTML/Markdown）無損翻譯或簡轉臺為臺灣正體中文，完整保留排版、圖片、字型、目錄與內部連結。",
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
        "description": "對翻譯後的文件執行全面臺灣正體中文品質健檢，檢查殘留簡體字、中國大陸用語、疑似漏譯外文、標點與術語一致性。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "待檢譯檔路徑。"},
                "glossary_path": {"type": "string", "description": "選填術語表 JSON 路徑以檢查譯名一致性。"},
                "mode": {
                    "type": "string",
                    "enum": ["zh-tw", "bilingual"],
                    "description": "文件模式（雙語對照會略過原文漏譯警示）。",
                },
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "repair_file",
        "description": "只針對品質健檢發現問題的段落進行局部自動修復（不重翻整本書），無損寫回並回傳修復前後品質分數。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "待修復的譯檔路徑。"},
                "output_path": {"type": "string", "description": "修復後輸出路徑（可與 file_path 相同以就地更新，或另存新檔）。"},
                "engine": {
                    "type": "string",
                    "enum": ["opencc", "gemini"],
                    "description": "opencc（僅快速離線修正簡體／大陸用語／標點）或 gemini（含 AI 局部重譯漏譯外文段）。",
                },
                "model": {"type": "string", "description": "engine=gemini 時使用的模型名稱。"},
                "glossary_path": {"type": "string", "description": "選填術語表 JSON 路徑。"},
                "max_units": {"type": "integer", "description": "單次最多修復段落數，預設 80。"},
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
        self.base_dir = Path(base_dir).resolve() if base_dir else Path.cwd().resolve()
        self.cache_path = cache_path
        self.max_steps = max(1, min(30, max_steps))
        self.previous_interaction_id: str | None = None
        self.rate_limit_gate = GlobalRateLimitGate()
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY")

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
            # 若切換到備援模型且原本在首步尚未形成工具對話，不帶舊模型的 previous_interaction_id 避免不相容
            if idx > 0 and isinstance(call_kwargs.get("input"), str):
                call_kwargs.pop("previous_interaction_id", None)

            # 主模型遇 503 重試 2 次即快速降級，避免使用者空等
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
                    # 若因 503 高負載失敗且還有備援模型，立即切換至下一個模型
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
                if g_raw:
                    custom_g = Glossary.load_json(self._resolve_path(g_raw))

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
                )
                res = await translate_document_async(
                    fpath,
                    output_path=out_path,
                    config=cfg,
                    client=self.client if cfg.engine == "gemini" else None,
                )
                return {
                    "ok": True,
                    "output_path": res.output_path,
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
                g_raw = str(args.get("glossary_path") or "").strip()
                glossary = Glossary.load_json(self._resolve_path(g_raw)) if g_raw else None
                mode_val = TranslationMode(str(args.get("mode") or "zh-tw"))
                report = await asyncio.to_thread(
                    audit_document,
                    fpath,
                    glossary=glossary,
                    mode=mode_val,
                    max_issues=40,
                )
                return {"ok": True, **report.model_dump()}

            if name == "repair_file":
                fpath = self._resolve_path(str(args["file_path"]))
                out_raw = str(args.get("output_path") or "").strip()
                out_path = self._resolve_path(out_raw) if out_raw else fpath
                g_raw = str(args.get("glossary_path") or "").strip()
                glossary = Glossary.load_json(self._resolve_path(g_raw)) if g_raw else None
                eng = str(args.get("engine") or "opencc")
                cfg = TranslationConfig(
                    engine="opencc" if eng == "opencc" else "gemini",
                    model=str(args.get("model") or self.translation_model),
                    api_key=self._api_key,
                    custom_glossary=glossary,
                    use_cache=bool(self.cache_path),
                    cache_path=self.cache_path,
                )
                rep = await repair_document_async(
                    fpath,
                    output_path=out_path,
                    config=cfg,
                    glossary=glossary,
                    max_units=max(1, min(200, int(args.get("max_units") or 80))),
                    client=self.client if cfg.engine == "gemini" else None,
                )
                return {
                    "ok": True,
                    "output_path": rep.output_path,
                    "repaired_unit_count": rep.repaired_unit_count,
                    "engine_used": rep.engine_used,
                    "before_score": rep.before_score,
                    "after_score": rep.after_score,
                    "before_issues": rep.before_issues,
                    "after_issues": rep.after_issues,
                    "usage": rep.usage.model_dump(),
                }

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

        gen_cfg: dict[str, Any] = {"temperature": 0.2}
        if not self.model.lower().startswith("gemma-"):
            gen_cfg["thinking_level"] = "low"

        for step_num in range(1, self.max_steps + 1):
            _emit(AgentEvent(type="status", step=step_num, message=f"總編 Agent 思考與規劃中（第 {step_num} 步）……"))

            req_kwargs: dict[str, Any] = {
                "model": self.model,
                "system_instruction": _AGENT_SYSTEM_INSTRUCTION,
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

            # 逐一執行模型請求的函式呼叫並回傳 function_result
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
            interaction_id=prev_id,
            steps_taken=self.max_steps,
            tool_calls=executed_calls,
            usage=total_usage,
        )
