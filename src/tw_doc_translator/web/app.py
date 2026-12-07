"""FastAPI 本機 Web UI 後端服務。

提供：
- 拖放上傳檔案即時結構分析（`/api/inspect`）
- 背景非同步翻譯任務管理（`/api/jobs`、`/api/jobs/{job_id}`）
- 失敗／中斷任務一鍵斷點續傳（`/api/jobs/{job_id}/resume`，無需重新上傳）
- Server-Sent Events 即時進度串流（`/api/jobs/{job_id}/events`）
- 翻譯成品與術語表一鍵下載（`/api/jobs/{job_id}/download`, `/api/jobs/{job_id}/glossary`）
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import google.genai as genai
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from tw_doc_translator.agent import TranslationAgent
from tw_doc_translator.auditor import (
    audit_document,
    repair_document_async,
    run_audit_escalation_loop_async,
)
from tw_doc_translator.models import (
    DEFAULT_ESCALATION_LADDER,
    DocumentFormat,
    Glossary,
    LocalizationOptions,
    ProgressEvent,
    RECOMMENDED_MODELS,
    TranslationConfig,
    TranslationMode,
    TranslationResult,
)
from tw_doc_translator.pipeline import (
    default_output_path,
    inspect_document,
    translate_document_async,
)

STATIC_DIR = Path(__file__).parent / "static"
JOBS_ROOT = Path(os.environ.get("TW_TRANSLATOR_JOBS_DIR", ".tw_translator_web_jobs")).resolve()
CACHE_DB_PATH = Path(os.environ.get("TW_TRANSLATOR_CACHE_DB", ".tw_translator_cache.sqlite3")).resolve()

app = FastAPI(
    title="臺灣正體中文無損文件翻譯引擎",
    description="基於 Google GenAI SDK >= 3.5.0 與 Interactions API 的多格式文件翻譯服務",
    version="1.0.0",
)


@dataclass
class _JobState:
    job_id: str
    filename: str
    input_path: Path
    output_path: Path
    glossary_path: Path
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    last_progress: dict[str, Any] | None = None
    result: TranslationResult | None = None
    error: str | None = None
    task: asyncio.Task[None] | None = None
    subscribers: list[asyncio.Queue[dict[str, Any] | None]] = field(default_factory=list)

    def publish(self, payload: dict[str, Any]) -> None:
        self.updated_at = time.time()
        self.events.append(payload)
        if payload.get("type") == "progress":
            self.last_progress = payload.get("data")
        for q in list(self.subscribers):
            q.put_nowait(payload)

    def close_streams(self) -> None:
        for q in list(self.subscribers):
            q.put_nowait(None)

    def to_summary(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "filename": self.filename,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "model": self.config_snapshot.get("model", "gemini-4-hydrogen"),
            "mode": self.config_snapshot.get("mode", "zh-tw"),
            "error": self.error,
            "last_progress": self.last_progress,
            "has_output": self.status == "completed" and self.output_path.is_file(),
            "has_glossary": self.glossary_path.is_file(),
            "can_resume": self.status in {"failed", "interrupted"} and self.input_path.is_file(),
        }

    def save_meta(self) -> None:
        """將任務中繼資訊寫入磁碟（絕不儲存 api_key），重啟後仍可檢視與一鍵續傳。"""
        meta_path = self.input_path.parent / "job_meta.json"
        safe_cfg = {k: v for k, v in self.config_snapshot.items() if k != "api_key"}
        payload = {
            "job_id": self.job_id,
            "filename": self.filename,
            "input_path": str(self.input_path),
            "output_path": str(self.output_path),
            "glossary_path": str(self.glossary_path),
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "config_snapshot": safe_cfg,
            "last_progress": self.last_progress,
            "error": self.error,
            "result": self.result.model_dump() if self.result else None,
        }
        try:
            meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass


_JOBS: dict[str, _JobState] = {}
_SCANNED_ROOT: Path | None = None
_AGENT_SESSIONS: dict[str, TranslationAgent] = {}


def _safe_filename(filename: str) -> str:
    clean = Path(filename or "document.epub").name
    return clean.replace("/", "_").replace("\\", "_")


def _count_cache_entries() -> int:
    if not CACHE_DB_PATH.is_file():
        return 0
    try:
        conn = sqlite3.connect(str(CACHE_DB_PATH), timeout=2.0)
        try:
            row = conn.execute("SELECT COUNT(*) FROM translations").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()
    except Exception:
        return 0


def _ensure_jobs_loaded() -> None:
    """從 JOBS_ROOT 載入歷史或先前中斷的任務（包含升級前遺留的任務目錄）。"""
    global _SCANNED_ROOT
    if _SCANNED_ROOT == JOBS_ROOT:
        return
    _SCANNED_ROOT = JOBS_ROOT
    if not JOBS_ROOT.is_dir():
        return

    for job_dir in sorted(JOBS_ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not job_dir.is_dir():
            continue
        job_id = job_dir.name
        if job_id in _JOBS:
            continue

        meta_file = job_dir / "job_meta.json"
        if meta_file.is_file():
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                status = raw.get("status", "interrupted")
                if status in {"queued", "running"}:
                    status = "interrupted"
                res_raw = raw.get("result")
                result_obj = TranslationResult.model_validate(res_raw) if res_raw else None
                state = _JobState(
                    job_id=job_id,
                    filename=raw.get("filename", Path(raw["input_path"]).name),
                    input_path=Path(raw["input_path"]),
                    output_path=Path(raw["output_path"]),
                    glossary_path=Path(raw["glossary_path"]),
                    status=status,
                    created_at=float(raw.get("created_at", job_dir.stat().st_mtime)),
                    updated_at=float(raw.get("updated_at", job_dir.stat().st_mtime)),
                    config_snapshot=raw.get("config_snapshot", {}),
                    last_progress=raw.get("last_progress"),
                    result=result_obj,
                    error=raw.get("error") or ("服務重新啟動導致先前任務中斷，可一鍵續傳。" if status == "interrupted" else None),
                )
                _JOBS[job_id] = state
                continue
            except Exception:
                pass

        # 相容升級前沒有 job_meta.json 的舊任務目錄：自動偵測原始文件
        candidate_input: Path | None = None
        for f in sorted(job_dir.iterdir()):
            if not f.is_file():
                continue
            if f.name.endswith(("_glossary.json", "_zh-TW.epub", "_bilingual.epub")) or f.stem.endswith(("_zh-TW", "_bilingual")):
                continue
            try:
                DocumentFormat.from_path(f)
                candidate_input = f
                break
            except ValueError:
                continue

        if candidate_input is None:
            continue

        default_out = job_dir / default_output_path(candidate_input, TranslationMode.ZH_TW).name
        bi_out = job_dir / default_output_path(candidate_input, TranslationMode.BILINGUAL).name
        if bi_out.is_file():
            out_path = bi_out
            detected_mode = "bilingual"
            status = "completed"
        elif default_out.is_file():
            out_path = default_out
            detected_mode = "zh-tw"
            status = "completed"
        else:
            out_path = default_out
            detected_mode = "zh-tw"
            status = "interrupted"

        glossary_path = job_dir / f"{candidate_input.stem}_glossary.json"
        mtime = candidate_input.stat().st_mtime
        _JOBS[job_id] = _JobState(
            job_id=job_id,
            filename=candidate_input.name,
            input_path=candidate_input,
            output_path=out_path,
            glossary_path=glossary_path,
            status=status,
            created_at=mtime,
            updated_at=mtime,
            config_snapshot={"model": "gemini-4-hydrogen", "mode": detected_mode},
            error="先前未完成的任務（已偵測原始檔案，可一鍵斷點續傳）" if status == "interrupted" else None,
        )


def _start_background_job(state: _JobState, cfg: TranslationConfig) -> None:
    """在事件迴圈中啟動指定任務的背景翻譯協程。"""
    state.status = "running"
    state.error = None
    state.result = None
    state.events.clear()
    state.updated_at = time.time()
    state.save_meta()

    async def _run_job() -> None:
        last_saved_ts = 0.0

        def _on_progress(ev: ProgressEvent) -> None:
            nonlocal last_saved_ts
            state.publish({"type": "progress", "data": ev.model_dump()})
            now = time.time()
            if now - last_saved_ts >= 3.0 or ev.stage in {"extracting_glossary", "rebuilding", "completed"}:
                last_saved_ts = now
                state.save_meta()

        try:
            result = await translate_document_async(
                input_path=state.input_path,
                output_path=state.output_path,
                config=cfg,
                progress_callback=_on_progress,
            )
            result.glossary.save_json(state.glossary_path)
            state.result = result
            state.status = "completed"
            state.publish({"type": "result", "data": result.model_dump()})
            state.save_meta()
        except asyncio.CancelledError:
            state.status = "interrupted"
            state.error = "已由使用者手動中止（已翻譯段落均保留於 SQLite 快取，可隨時續傳）"
            state.publish({"type": "error", "data": {"message": state.error}})
            state.save_meta()
        except Exception as exc:
            state.status = "failed"
            state.error = str(exc)
            state.publish({"type": "error", "data": {"message": str(exc)}})
            state.save_meta()
        finally:
            state.task = None
            state.close_streams()

    state.task = asyncio.create_task(_run_job())


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    """回傳單頁式臺灣正體中文 Web UI。"""
    html_file = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@app.get("/api/config")
async def get_server_config() -> JSONResponse:
    """回傳伺服器支援的格式、推薦模型清單與 API 金鑰狀態。"""
    _ensure_jobs_loaded()
    return JSONResponse(
        {
            "sdk_version": getattr(genai, "__version__", ">=3.5.0"),
            "has_env_api_key": bool(os.environ.get("GEMINI_API_KEY")),
            "default_model": os.environ.get("TW_TRANSLATOR_MODEL", "gemini-4-hydrogen"),
            "default_escalation_ladder": list(DEFAULT_ESCALATION_LADDER),
            "default_max_unit_escalations": 2,
            "default_quality_threshold": 98.0,
            "models": RECOMMENDED_MODELS,
            "supported_extensions": [".epub", ".docx", ".odt", ".pdf", ".html", ".htm", ".md"],
        }
    )


@app.get("/api/jobs")
async def api_list_jobs() -> JSONResponse:
    """列出所有執行中與歷史翻譯任務，並回報目前活躍任務數與 SQLite 快取統計。"""
    _ensure_jobs_loaded()
    jobs = sorted(_JOBS.values(), key=lambda s: s.updated_at, reverse=True)
    running_count = sum(1 for j in jobs if j.status in {"queued", "running"})
    return JSONResponse(
        {
            "running_count": running_count,
            "cache_entries": _count_cache_entries(),
            "jobs": [j.to_summary() for j in jobs[:30]],
        }
    )


@app.post("/api/inspect")
async def api_inspect(file: UploadFile = File(...)) -> JSONResponse:
    """上傳檔案並即時回傳文件結構資訊（不呼叫外部 API）。"""
    fname = _safe_filename(file.filename or "upload.epub")
    try:
        DocumentFormat.from_path(fname)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / fname
        with tmp_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        try:
            info = await asyncio.to_thread(inspect_document, tmp_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"解析檔案失敗：{exc}") from exc

    return JSONResponse(info.model_dump())


@app.post("/api/jobs")
async def api_create_job(
    file: UploadFile = File(...),
    engine: str = Form("gemini"),
    opencc_profile: str = Form("s2twp"),
    mode: str = Form("zh-tw"),
    model: str = Form("gemini-4-hydrogen"),
    source_lang: str = Form("auto"),
    api_key: str = Form(""),
    auto_glossary: bool = Form(True),
    chain_context: bool = Form(False),
    concurrency: int = Form(4),
    thinking_level: str = Form("low"),
    pdf_bilingual_layout: str = Form("interleaved"),
    use_cache: bool = Form(True),
    taiwan_quotes: bool = Form(True),
    cjk_latin_spacing: bool = Form(True),
    terminology_safeguard: bool = Form(True),
    normalize_punctuation: bool = Form(True),
    custom_glossary_json: str = Form(""),
) -> JSONResponse:
    """建立背景翻譯任務並立即回傳 job_id（engine=opencc 時免 API 金鑰）。"""
    _ensure_jobs_loaded()
    fname = _safe_filename(file.filename or "upload.epub")
    try:
        DocumentFormat.from_path(fname)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if engine not in {"gemini", "opencc"}:
        raise HTTPException(status_code=400, detail=f"不支援的翻譯引擎：{engine}")

    try:
        trans_mode = TranslationMode(mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"無效的翻譯模式：{mode}") from exc

    custom_glossary: Glossary | None = None
    if custom_glossary_json.strip():
        try:
            raw_g = json.loads(custom_glossary_json)
            if isinstance(raw_g, dict) and "entries" in raw_g:
                custom_glossary = Glossary.model_validate(raw_g)
            elif isinstance(raw_g, dict):
                from tw_doc_translator.models import GlossaryEntry

                custom_glossary = Glossary(
                    entries=[
                        GlossaryEntry(source=str(k), target=str(v))
                        for k, v in raw_g.items()
                        if str(k).strip() and str(v).strip()
                    ]
                )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"自訂術語表 JSON 格式錯誤：{exc}") from exc

    effective_key = api_key.strip() or os.environ.get("GEMINI_API_KEY") or None
    if engine == "gemini" and not effective_key:
        raise HTTPException(
            status_code=400,
            detail="尚未設定 GEMINI_API_KEY，請於環境變數設定、在介面輸入金鑰，或切換為「離線極速 OpenCC（簡轉臺）」免金鑰模式。",
        )

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    in_path = job_dir / fname
    with in_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    out_path = job_dir / default_output_path(in_path, trans_mode).name
    glossary_path = job_dir / f"{in_path.stem}_glossary.json"

    cfg = TranslationConfig(
        engine=engine,  # type: ignore[arg-type]
        opencc_profile=opencc_profile if opencc_profile in {"s2twp", "s2tw", "s2t"} else "s2twp",  # type: ignore[arg-type]
        model=model.strip() or "gemini-4-hydrogen",
        mode=trans_mode,
        source_lang=source_lang.strip() or "auto",
        api_key=effective_key,
        auto_glossary=auto_glossary if engine == "gemini" else False,
        custom_glossary=custom_glossary,
        chain_context=chain_context,
        concurrency=max(1, min(16, int(concurrency))),
        thinking_level=thinking_level.strip() or None,  # type: ignore[arg-type]
        pdf_bilingual_layout=pdf_bilingual_layout,  # type: ignore[arg-type]
        use_cache=use_cache,
        cache_path=str(CACHE_DB_PATH) if use_cache else None,
        localization=LocalizationOptions(
            taiwan_quotes=taiwan_quotes,
            cjk_latin_spacing=cjk_latin_spacing,
            terminology_safeguard=terminology_safeguard,
            normalize_punctuation=normalize_punctuation,
        ),
    )

    cfg_snap = cfg.model_dump(exclude={"api_key"})
    if engine == "opencc":
        cfg_snap["model"] = f"opencc:{cfg.opencc_profile}"
    state = _JobState(
        job_id=job_id,
        filename=fname,
        input_path=in_path,
        output_path=out_path,
        glossary_path=glossary_path,
        config_snapshot=cfg_snap,
    )
    _JOBS[job_id] = state
    _start_background_job(state, cfg)

    return JSONResponse({"job_id": job_id, "status": state.status})


@app.post("/api/jobs/{job_id}/resume")
async def api_resume_job(
    job_id: str,
    api_key: str = Form(""),
    model: str = Form(""),
    mode: str = Form(""),
    thinking_level: str = Form("low"),
    concurrency: int = Form(0),
) -> JSONResponse:
    """從 SQLite 快取一鍵斷點續傳先前中斷或失敗的任務，無需重新上傳檔案。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="找不到指定的翻譯任務。")
    if state.status in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="該任務目前仍在執行中，若需重跑請先按「中止」。")
    if not state.input_path.is_file():
        raise HTTPException(status_code=404, detail="找不到原始上傳檔案，無法續傳。")

    effective_key = api_key.strip() or os.environ.get("GEMINI_API_KEY") or None
    if not effective_key:
        raise HTTPException(
            status_code=400,
            detail="尚未設定 GEMINI_API_KEY，請於環境變數設定或在介面中輸入金鑰後再按續傳。",
        )

    snap = dict(state.config_snapshot)
    if model.strip():
        snap["model"] = model.strip()
    if mode.strip():
        snap["mode"] = mode.strip()
    if thinking_level.strip():
        snap["thinking_level"] = thinking_level.strip()
    if concurrency > 0:
        snap["concurrency"] = max(1, min(16, int(concurrency)))

    # 續傳一律強制開啟 SQLite 快取，確保完整接續先前進度
    snap["use_cache"] = True
    snap["cache_path"] = str(CACHE_DB_PATH)
    snap["api_key"] = effective_key

    cfg = TranslationConfig.model_validate(snap)
    state.output_path = state.input_path.parent / default_output_path(state.input_path, cfg.mode).name
    state.config_snapshot = cfg.model_dump(exclude={"api_key"})

    _start_background_job(state, cfg)
    return JSONResponse({"job_id": job_id, "status": state.status})


@app.post("/api/jobs/{job_id}/cancel")
async def api_cancel_job(job_id: str) -> JSONResponse:
    """手動中止執行中的翻譯任務（已翻完段落會安全保留於 SQLite 快取）。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="找不到指定的翻譯任務。")
    if state.task is not None and not state.task.done():
        state.task.cancel()
        return JSONResponse({"job_id": job_id, "status": "cancelling"})
    if state.status in {"queued", "running"}:
        state.status = "interrupted"
        state.error = "已手動中止，可一鍵斷點續傳。"
        state.save_meta()
    return JSONResponse({"job_id": job_id, "status": state.status})


def _remove_job_dir(state: _JobState) -> None:
    """安全刪除單一任務於 JOBS_ROOT 下的專屬資料夾。"""
    job_dir = state.input_path.parent.resolve()
    root_resolved = JOBS_ROOT.resolve()
    if job_dir != root_resolved and root_resolved in job_dir.parents and job_dir.is_dir():
        shutil.rmtree(job_dir, ignore_errors=True)


@app.delete("/api/jobs/{job_id}")
async def api_delete_job(job_id: str) -> JSONResponse:
    """刪除單筆非執行中的歷史任務與其上傳／輸出暫存檔（不影響 SQLite 翻譯快取）。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="找不到指定的翻譯任務。")
    if state.status in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="任務仍在執行中，請先按「中止」再刪除。")
    _JOBS.pop(job_id, None)
    _remove_job_dir(state)
    return JSONResponse({"deleted": job_id})


@app.delete("/api/jobs")
async def api_clear_jobs() -> JSONResponse:
    """一次清空所有非執行中的歷史任務紀錄與暫存檔案（保留執行中任務與 SQLite 快取）。"""
    _ensure_jobs_loaded()
    removed: list[str] = []
    for jid, state in list(_JOBS.items()):
        if state.status in {"queued", "running"}:
            continue
        _JOBS.pop(jid, None)
        _remove_job_dir(state)
        removed.append(jid)
    return JSONResponse({"deleted_count": len(removed), "deleted_ids": removed})


@app.get("/api/jobs/{job_id}")
async def api_job_status(job_id: str) -> JSONResponse:
    """查詢指定任務的目前狀態與完成結果。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="找不到指定的翻譯任務。")
    return JSONResponse(
        {
            "job_id": state.job_id,
            "filename": state.filename,
            "status": state.status,
            "error": state.error,
            "last_progress": state.last_progress,
            "result": state.result.model_dump() if state.result else None,
            "last_event": state.events[-1] if state.events else None,
        }
    )


@app.get("/api/jobs/{job_id}/events")
async def api_job_events(job_id: str) -> StreamingResponse:
    """透過 Server-Sent Events 即時推送翻譯進度與完成事件。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="找不到指定的翻譯任務。")

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    for ev in state.events:
        queue.put_nowait(ev)

    if state.status in {"completed", "failed", "interrupted"}:
        if not state.events:
            if state.result:
                queue.put_nowait({"type": "result", "data": state.result.model_dump()})
            elif state.error:
                queue.put_nowait({"type": "error", "data": {"message": state.error}})
        queue.put_nowait(None)
    else:
        state.subscribers.append(queue)

    async def _event_gen():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            if queue in state.subscribers:
                state.subscribers.remove(queue)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.get("/api/jobs/{job_id}/download")
async def api_download_output(job_id: str) -> FileResponse:
    """下載翻譯完成的無損排版文件。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None or state.status != "completed" or not state.output_path.is_file():
        raise HTTPException(status_code=404, detail="翻譯成品尚未就緒或不存在。")
    encoded_name = quote(state.output_path.name)
    return FileResponse(
        path=str(state.output_path),
        filename=state.output_path.name,
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}"
        },
    )


@app.get("/api/jobs/{job_id}/glossary")
async def api_download_glossary(job_id: str) -> FileResponse:
    """下載本次任務自動抽取／使用的術語表 JSON。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None or not state.glossary_path.is_file():
        raise HTTPException(status_code=404, detail="術語表檔案不存在。")
    encoded_name = quote(state.glossary_path.name)
    return FileResponse(
        path=str(state.glossary_path),
        media_type="application/json",
        filename=state.glossary_path.name,
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}"
        },
    )


def _parse_escalation_ladder(raw: list[str] | str | None) -> list[str]:
    """解析模型升級階梯設定（支援清單或逗號分隔字串）。"""
    if raw is None:
        return list(DEFAULT_ESCALATION_LADDER)
    if isinstance(raw, str):
        items = [m.strip() for m in raw.split(",") if m.strip()]
        return items or list(DEFAULT_ESCALATION_LADDER)
    items = [str(m).strip() for m in raw if str(m).strip()]
    return items or list(DEFAULT_ESCALATION_LADDER)


@app.post("/api/jobs/{job_id}/audit")
async def api_audit_job(
    job_id: str,
    quality_threshold: float = 98.0,
) -> JSONResponse:
    """免 API Key 對已完成譯檔執行全書臺灣正體中文品質健檢（含輕微／嚴重分級）。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None or state.status != "completed" or not state.output_path.is_file():
        raise HTTPException(status_code=404, detail="找不到已完成的翻譯成品，無法健檢。")
    glossary = Glossary.load_json(state.glossary_path) if state.glossary_path.is_file() else None
    mode_val = TranslationMode(str(state.config_snapshot.get("mode", "zh-tw")))
    report = await asyncio.to_thread(
        audit_document,
        state.output_path,
        glossary=glossary,
        mode=mode_val,
        max_issues=50,
        quality_threshold=float(quality_threshold),
    )
    payload = report.model_dump()
    payload["initial_model"] = str(state.config_snapshot.get("model", "gemini-4-hydrogen"))
    return JSONResponse(payload)


@app.post("/api/jobs/{job_id}/repair")
async def api_repair_job(
    job_id: str,
    engine: str = Form("opencc"),
    model: str = Form("gemini-3.5-flash-lite"),
    api_key: str = Form(""),
) -> JSONResponse:
    """針對已完成譯檔的健檢異常段落執行局部自動修復並就地更新成品。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None or state.status != "completed" or not state.output_path.is_file():
        raise HTTPException(status_code=404, detail="找不到已完成的翻譯成品，無法修復。")

    effective_key = api_key.strip() or os.environ.get("GEMINI_API_KEY") or None
    if engine == "gemini" and not effective_key:
        raise HTTPException(status_code=400, detail="使用 Gemini AI 修復需要設定 GEMINI_API_KEY。")

    glossary = Glossary.load_json(state.glossary_path) if state.glossary_path.is_file() else None
    mode_val = TranslationMode(str(state.config_snapshot.get("mode", "zh-tw")))
    target_model = model.strip() or "gemini-3.5-flash-lite"
    orig_model = str(state.config_snapshot.get("model", ""))
    overwrite_models = [m for m in [orig_model, target_model] if m and not m.startswith("opencc:")]
    cfg = TranslationConfig(
        engine="opencc" if engine == "opencc" else "gemini",
        model=target_model,
        mode=mode_val,
        source_lang=str(state.config_snapshot.get("source_lang", "auto")),
        api_key=effective_key,
        custom_glossary=glossary,
        cache_path=str(CACHE_DB_PATH),
    )
    rep = await repair_document_async(
        state.output_path,
        output_path=state.output_path,
        config=cfg,
        glossary=glossary,
        source_file_path=state.input_path if state.input_path.is_file() else None,
        cache_overwrite_models=overwrite_models or None,
        include_context=True,
    )
    return JSONResponse(rep.model_dump())


@app.post("/api/jobs/{job_id}/escalate")
async def api_escalate_job(
    job_id: str,
    api_key: str = Form(""),
    initial_model: str = Form(""),
    escalation_ladder: str = Form(""),
    max_unit_escalations: int = Form(2),
    quality_threshold: float = Form(98.0),
) -> JSONResponse:
    """執行健檢驅動模型升級閉環（OpenCC 零成本修輕微項 → 嚴重漏譯／術語違反逐階升級模型重譯＋快取覆寫）。"""
    _ensure_jobs_loaded()
    state = _JOBS.get(job_id)
    if state is None or state.status != "completed" or not state.output_path.is_file():
        raise HTTPException(status_code=404, detail="找不到已完成的翻譯成品，無法執行升級閉環修復。")

    glossary = Glossary.load_json(state.glossary_path) if state.glossary_path.is_file() else None
    mode_val = TranslationMode(str(state.config_snapshot.get("mode", "zh-tw")))
    ladder = _parse_escalation_ladder(escalation_ladder)
    raw_init = initial_model.strip() or str(state.config_snapshot.get("model", "")).strip()
    if not raw_init or raw_init.startswith("opencc:"):
        effective_initial_model = ladder[0]
    else:
        effective_initial_model = raw_init

    effective_key = api_key.strip() or os.environ.get("GEMINI_API_KEY") or None
    clamped_retries = max(1, min(2, int(max_unit_escalations)))
    threshold_val = max(50.0, min(100.0, float(quality_threshold)))

    # 若預先健檢存在嚴重問題（漏譯或違反術語表）且未提供金鑰，提早給出友善錯誤訊息
    pre_report = await asyncio.to_thread(
        audit_document,
        state.output_path,
        glossary=glossary,
        mode=mode_val,
        quality_threshold=threshold_val,
    )
    if pre_report.severe_uids and not effective_key:
        raise HTTPException(
            status_code=400,
            detail=f"偵測到 {len(pre_report.severe_uids)} 個嚴重異常段落（漏譯／術語違反），升級高階模型重譯需要設定 GEMINI_API_KEY。",
        )

    cfg = TranslationConfig(
        engine="gemini",
        model=effective_initial_model,
        mode=mode_val,
        source_lang=str(state.config_snapshot.get("source_lang", "auto")),
        api_key=effective_key,
        custom_glossary=glossary,
        use_cache=True,
        cache_path=str(CACHE_DB_PATH),
        escalation_ladder=ladder,
        max_unit_escalations=clamped_retries,
        audit_quality_threshold=threshold_val,
    )

    try:
        summary = await run_audit_escalation_loop_async(
            state.output_path,
            output_path=state.output_path,
            source_file_path=state.input_path if state.input_path.is_file() else None,
            initial_model=effective_initial_model,
            config=cfg,
            glossary=glossary,
            ladder=ladder,
            max_unit_escalations=clamped_retries,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"升級閉環修復失敗：{exc}") from exc

    after_report = await asyncio.to_thread(
        audit_document,
        state.output_path,
        glossary=glossary,
        mode=mode_val,
        max_issues=50,
        quality_threshold=threshold_val,
    )
    payload = summary.model_dump()
    payload["after_report"] = after_report.model_dump()
    return JSONResponse(payload)


class _AgentChatRequest(BaseModel):
    message: str
    session_id: str = ""
    model: str = "gemini-4-hydrogen"
    translation_model: str = "gemini-3.5-flash-lite"
    escalation_ladder: list[str] | str | None = None
    max_unit_escalations: int = 2
    audit_quality_threshold: float = 98.0
    api_key: str = ""
    work_dir: str = ""


@app.post("/api/agent/chat")
async def api_agent_chat(req: _AgentChatRequest) -> JSONResponse:
    """與自主翻譯出版總編 Agent 進行多輪自然語言對話與工具調度。"""
    msg = req.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="請輸入給 Agent 的指令或問題。")

    effective_key = req.api_key.strip() or os.environ.get("GEMINI_API_KEY") or None
    if not effective_key:
        raise HTTPException(
            status_code=400,
            detail="翻譯總編 Agent 需要 Gemini API 金鑰，請先設定 GEMINI_API_KEY 或於上方金鑰欄位輸入。",
        )

    sid = req.session_id.strip() or uuid.uuid4().hex[:12]
    req_model = req.model.strip() or "gemini-4-hydrogen"
    req_trans_model = req.translation_model.strip() or "gemini-3.5-flash-lite"
    ladder = _parse_escalation_ladder(req.escalation_ladder)
    max_retries = max(1, min(2, int(req.max_unit_escalations)))
    threshold = max(50.0, min(100.0, float(req.audit_quality_threshold)))

    agent = _AGENT_SESSIONS.get(sid)
    if agent is None:
        base_dir = Path(req.work_dir).expanduser() if req.work_dir.strip() else Path.cwd()
        agent = TranslationAgent(
            model=req_model,
            translation_model=req_trans_model,
            escalation_ladder=ladder,
            max_unit_escalations=max_retries,
            audit_quality_threshold=threshold,
            api_key=effective_key,
            base_dir=base_dir,
            cache_path=str(CACHE_DB_PATH),
        )
        _AGENT_SESSIONS[sid] = agent
    else:
        if agent.model != req_model:
            # 使用者在介面切換模型時即時套用，避免仍沿用先前 503 的舊模型
            agent.model = req_model
            agent.previous_interaction_id = None
        agent.translation_model = req_trans_model
        agent.escalation_ladder = ladder
        agent.max_unit_escalations = max_retries
        agent.audit_quality_threshold = threshold

    try:
        res = await agent.run(msg)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent 執行失敗：{exc}") from exc

    return JSONResponse(
        {
            "session_id": sid,
            "model_used": res.model_used or agent.model,
            "escalation_ladder": agent.escalation_ladder,
            "max_unit_escalations": agent.max_unit_escalations,
            "audit_quality_threshold": agent.audit_quality_threshold,
            "reply": res.reply,
            "steps_taken": res.steps_taken,
            "tool_calls": [
                {
                    "name": tc["name"],
                    "arguments": tc["arguments"],
                    "ok": bool(tc.get("result", {}).get("ok", True)),
                }
                for tc in res.tool_calls
            ],
            "usage": res.usage.model_dump(),
        }
    )
