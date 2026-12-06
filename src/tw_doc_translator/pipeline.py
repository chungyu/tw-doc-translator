"""端對端文件翻譯管線（解析 → 自動術語表 → 快取查詢與斷點續傳 → 批次翻譯 → 無損回寫）。"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable
from pathlib import Path

from google import genai

from tw_doc_translator.cache import TranslationCache
from tw_doc_translator.formats import create_adapter
from tw_doc_translator.localizer import localize_taiwan_text
from tw_doc_translator.opencc_converter import OpenCCLocalConverter
from tw_doc_translator.models import (
    DocumentInfo,
    Glossary,
    ProgressEvent,
    TokenUsage,
    TranslationConfig,
    TranslationMode,
    TranslationResult,
    TranslationUnit,
)
from tw_doc_translator.translator import (
    GeminiInteractionsTranslator,
    build_translation_batches,
)

ProgressCallback = Callable[[ProgressEvent], None]


def default_output_path(input_path: Path | str, mode: TranslationMode) -> Path:
    """依據原檔名與翻譯模式產生預設輸出檔名（例如 `book_zh-TW.epub` 或 `book_bilingual.epub`）。"""
    p = Path(input_path)
    suffix_tag = "zh-TW" if mode == TranslationMode.ZH_TW else "bilingual"
    return p.with_name(f"{p.stem}_{suffix_tag}{p.suffix}")


def _compute_doc_fingerprint(units: list[TranslationUnit]) -> str:
    h = hashlib.sha256()
    for u in units[:300]:
        h.update(u.text.encode("utf-8"))
        h.update(b"\n")
    h.update(str(len(units)).encode("utf-8"))
    return h.hexdigest()[:24]


def inspect_document(input_path: Path | str) -> DocumentInfo:
    """快速檢視文件結構（格式、段落數、字元數、圖片數、字型數、目錄與連結數）。"""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到檔案：{path}")
    adapter = create_adapter(path)
    adapter.load(path)
    return adapter.inspect()


async def extract_document_glossary_async(
    input_path: Path | str,
    config: TranslationConfig | None = None,
    client: genai.Client | None = None,
) -> tuple[Glossary, TokenUsage]:
    """非同步抽取指定文件的專有名詞術語表。"""
    cfg = config or TranslationConfig()
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到檔案：{path}")

    adapter = create_adapter(path)
    adapter.load(path)
    info = adapter.inspect()
    units = adapter.extract_units()

    translator = GeminiInteractionsTranslator(cfg, client=client)
    glossary, usage = await translator.extract_glossary(units, metadata=info.metadata)
    if cfg.custom_glossary:
        glossary = glossary.merge(cfg.custom_glossary)
    return glossary, usage


def extract_document_glossary(
    input_path: Path | str,
    config: TranslationConfig | None = None,
    client: genai.Client | None = None,
) -> Glossary:
    """同步抽取指定文件的專有名詞術語表。"""
    glossary, _ = asyncio.run(
        extract_document_glossary_async(input_path, config=config, client=client)
    )
    return glossary


async def translate_document_async(
    input_path: Path | str,
    output_path: Path | str | None = None,
    config: TranslationConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    client: genai.Client | None = None,
) -> TranslationResult:
    """非同步執行完整文件翻譯管線。"""
    started = time.perf_counter()
    cfg = config or TranslationConfig()
    src_path = Path(input_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"找不到輸入檔案：{src_path}")

    out_path = Path(output_path) if output_path else default_output_path(src_path, cfg.mode)

    def _emit(event: ProgressEvent) -> None:
        if progress_callback is not None:
            progress_callback(event)

    # 1. 載入與解析文件
    _emit(ProgressEvent(stage="inspecting", message=f"正在解析文件結構：{src_path.name}"))
    adapter = create_adapter(src_path)
    adapter.load(src_path)
    doc_info = adapter.inspect()
    units = adapter.extract_units()
    total_units = len(units)
    usage = TokenUsage()

    if total_units == 0:
        # 無可譯文字時直接輸出原檔副本
        adapter.apply_translations({}, cfg.mode, cfg)
        adapter.save(out_path)
        elapsed = time.perf_counter() - started
        _emit(ProgressEvent(stage="completed", current=0, total=0, message="文件無待譯文字，已輸出原檔。"))
        return TranslationResult(
            input_path=str(src_path),
            output_path=str(out_path),
            format=doc_info.format,
            mode=cfg.mode,
            model=cfg.model,
            total_units=0,
            translated_units=0,
            cached_units=0,
            glossary=cfg.custom_glossary or Glossary(),
            usage=usage,
            elapsed_seconds=elapsed,
            document_info=doc_info,
        )

    # ==================== 離線極速 OpenCC（簡體 → 臺灣正體）分支 ====================
    if cfg.engine == "opencc":
        _emit(
            ProgressEvent(
                stage="translating",
                current=0,
                total=total_units,
                message=f"正在以離線 OpenCC（{cfg.opencc_profile}）極速轉換為臺灣正體中文（免 API Key）……",
            )
        )
        converter = OpenCCLocalConverter(
            profile=cfg.opencc_profile,
            localization=cfg.localization,
            custom_glossary=cfg.custom_glossary,
        )
        translations = await asyncio.to_thread(converter.convert_units, units)
        _emit(
            ProgressEvent(
                stage="rebuilding",
                current=total_units,
                total=total_units,
                message="正在無損重建原始排版、圖片、字型、目錄與內部連結……",
            )
        )
        adapter.apply_translations(translations, cfg.mode, cfg)
        adapter.save(out_path)
        elapsed = time.perf_counter() - started
        _emit(
            ProgressEvent(
                stage="completed",
                current=total_units,
                total=total_units,
                message=f"離線簡轉臺完成！耗時 {elapsed:.2f} 秒，輸出至 {out_path.name}",
            )
        )
        return TranslationResult(
            input_path=str(src_path),
            output_path=str(out_path),
            format=doc_info.format,
            mode=cfg.mode,
            model=f"opencc:{cfg.opencc_profile}",
            total_units=total_units,
            translated_units=len(translations),
            cached_units=0,
            glossary=cfg.custom_glossary or Glossary(),
            usage=usage,
            elapsed_seconds=elapsed,
            document_info=doc_info,
        )

    # ==================== Gemini Interactions API 深度翻譯分支 ====================
    cached_count = 0
    completed_count = 0
    glossary_entry_count = 0
    current_stage: str = "translating"

    def _on_translator_status(msg: str) -> None:
        _emit(
            ProgressEvent(
                stage=current_stage,  # type: ignore[arg-type]
                current=completed_count,
                total=total_units,
                cache_hits=cached_count,
                glossary_count=glossary_entry_count,
                usage=usage.model_copy(),
                message=msg,
            )
        )

    translator = GeminiInteractionsTranslator(
        cfg,
        client=client,
        status_callback=_on_translator_status,
    )
    cache: TranslationCache | None = (
        TranslationCache(cfg.cache_path) if (cfg.use_cache and cfg.cache_path) else None
    )

    try:
        # 2. 自動術語表抽取（支援快取與自訂術語表合併）
        glossary = Glossary()
        doc_fp = _compute_doc_fingerprint(units)
        if cfg.auto_glossary:
            current_stage = "extracting_glossary"
            _emit(
                ProgressEvent(
                    stage="extracting_glossary",
                    current=0,
                    total=total_units,
                    message="正在分析全書專有名詞與語氣風格，建立統一術語表……",
                )
            )
            cached_glossary = cache.get_glossary(doc_fp, cfg.model) if cache else None
            if cached_glossary is not None:
                glossary = cached_glossary
            else:
                glossary, g_usage = await translator.extract_glossary(
                    units, metadata=doc_info.metadata
                )
                usage.add(g_usage)
                if cache:
                    cache.put_glossary(doc_fp, cfg.model, glossary)

        if cfg.custom_glossary:
            glossary = glossary.merge(cfg.custom_glossary)

        glossary_fp = glossary.fingerprint()
        glossary_entry_count = len(glossary.entries)
        current_stage = "translating"
        _emit(
            ProgressEvent(
                stage="translating",
                current=0,
                total=total_units,
                glossary_count=glossary_entry_count,
                usage=usage.model_copy(),
                message=f"術語表就緒（{glossary_entry_count} 筆詞條），準備檢查快取與開始翻譯……",
            )
        )

        # 3. 查詢 SQLite 快取並對相同原文去重（避免重複呼叫 API）
        translations: dict[str, str] = {}
        # 相同原文文字 -> 共用的所有 uid 清單
        unique_text_to_uids: dict[str, list[str]] = {}
        representative_units: list[TranslationUnit] = []

        for unit in units:
            if cache:
                hit = cache.get(unit.text, cfg.model, cfg.source_lang, glossary_fp)
                if hit is not None:
                    # 即便命中快取，仍依目前在地化規則確保一致
                    translations[unit.uid] = localize_taiwan_text(hit, cfg.localization)
                    cached_count += 1
                    continue

            if unit.text not in unique_text_to_uids:
                unique_text_to_uids[unit.text] = [unit.uid]
                representative_units.append(unit)
            else:
                unique_text_to_uids[unit.text].append(unit.uid)

        completed_count = cached_count
        if cached_count > 0:
            _emit(
                ProgressEvent(
                    stage="translating",
                    current=completed_count,
                    total=total_units,
                    cache_hits=cached_count,
                    glossary_count=len(glossary.entries),
                    usage=usage.model_copy(),
                    message=f"快取命中 {cached_count}/{total_units} 段（斷點續傳），開始翻譯剩餘段落……",
                )
            )

        # 4. 批次翻譯（依 chain_context 選擇章節串接模式或高速並行模式）
        batches = build_translation_batches(
            representative_units,
            max_chars=cfg.batch_max_chars,
            max_units=cfg.batch_max_units,
        )

        def _commit_batch(batch_units: list[TranslationUnit], batch_res: dict[str, str], batch_usage: TokenUsage) -> None:
            nonlocal completed_count
            usage.add(batch_usage)
            cache_pairs: list[tuple[str, str]] = []
            for rep_unit in batch_units:
                tr = batch_res.get(rep_unit.uid)
                if tr is None:
                    continue
                cache_pairs.append((rep_unit.text, tr))
                for shared_uid in unique_text_to_uids.get(rep_unit.text, [rep_unit.uid]):
                    translations[shared_uid] = tr
                    completed_count += 1

            if cache and cache_pairs:
                cache.put_many(cache_pairs, cfg.model, cfg.source_lang, glossary_fp)

            _emit(
                ProgressEvent(
                    stage="translating",
                    current=completed_count,
                    total=total_units,
                    cache_hits=cached_count,
                    glossary_count=len(glossary.entries),
                    usage=usage.model_copy(),
                    message=f"已翻譯 {completed_count}/{total_units} 段（累計 {usage.total_tokens:,} tokens）",
                )
            )

        if cfg.chain_context:
            # 同章節依序串接 previous_interaction_id（每 6 個批次自動重開視窗防止上下文過度膨脹）
            prev_id: str | None = None
            prev_section: str | None = None
            chain_len = 0
            for batch in batches:
                sec = batch[0].section
                if sec != prev_section or chain_len >= 6:
                    prev_id = None
                    chain_len = 0
                batch_res, batch_usage, next_id = await translator.translate_batch(
                    batch,
                    glossary=glossary,
                    previous_interaction_id=prev_id,
                )
                prev_id = next_id
                prev_section = sec
                chain_len += 1
                _commit_batch(batch, batch_res, batch_usage)
        else:
            # 非同步並行模式（以 Semaphore 控制並行度）
            sem = asyncio.Semaphore(cfg.concurrency)
            lock = asyncio.Lock()

            async def _worker(batch: list[TranslationUnit]) -> None:
                async with sem:
                    batch_res, batch_usage, _ = await translator.translate_batch(
                        batch,
                        glossary=glossary,
                        previous_interaction_id=None,
                    )
                async with lock:
                    _commit_batch(batch, batch_res, batch_usage)

            await asyncio.gather(*(_worker(b) for b in batches))

        # 5. 無損回寫與封裝儲存
        _emit(
            ProgressEvent(
                stage="rebuilding",
                current=total_units,
                total=total_units,
                cache_hits=cached_count,
                glossary_count=len(glossary.entries),
                usage=usage.model_copy(),
                message="正在無損重建原始排版、圖片、字型、目錄與內部連結……",
            )
        )
        adapter.apply_translations(translations, cfg.mode, cfg)
        adapter.save(out_path)

        elapsed = time.perf_counter() - started
        _emit(
            ProgressEvent(
                stage="completed",
                current=total_units,
                total=total_units,
                cache_hits=cached_count,
                glossary_count=len(glossary.entries),
                usage=usage.model_copy(),
                message=f"翻譯完成！耗時 {elapsed:.1f} 秒，輸出至 {out_path.name}",
            )
        )

        return TranslationResult(
            input_path=str(src_path),
            output_path=str(out_path),
            format=doc_info.format,
            mode=cfg.mode,
            model=cfg.model,
            total_units=total_units,
            translated_units=len(translations) - cached_count,
            cached_units=cached_count,
            glossary=glossary,
            usage=usage,
            elapsed_seconds=elapsed,
            document_info=doc_info,
        )
    finally:
        if cache is not None:
            cache.close()


def translate_document(
    input_path: Path | str,
    output_path: Path | str | None = None,
    config: TranslationConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    client: genai.Client | None = None,
) -> TranslationResult:
    """同步執行完整文件翻譯管線。"""
    return asyncio.run(
        translate_document_async(
            input_path=input_path,
            output_path=output_path,
            config=config,
            progress_callback=progress_callback,
            client=client,
        )
    )
