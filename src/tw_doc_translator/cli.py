"""命令列介面（CLI）：支援單檔翻譯、批次翻譯、術語表抽取、結構檢視與啟動本機 Web UI。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from tw_doc_translator.agent import AgentEvent, TranslationAgent
from tw_doc_translator.auditor import (
    audit_document,
    detect_document_language,
    repair_document,
    run_audit_escalation_loop_async,
)
from tw_doc_translator.mcp_server import run_mcp_server
from tw_doc_translator.models import (
    DEFAULT_ESCALATION_LADDER,
    DocumentFormat,
    Glossary,
    LocalizationOptions,
    ProgressEvent,
    TranslationConfig,
    TranslationMode,
)
from tw_doc_translator.pipeline import (
    default_output_path,
    extract_document_glossary,
    inspect_document,
    translate_document,
)

app = typer.Typer(
    name="tw-translate",
    help="使用最新 Google GenAI SDK（google-genai >= 3.5.0 與 Interactions API）將外文文件無損翻譯為道地臺灣正體中文。",
    add_completion=False,
)
console = Console()


def _load_dotenv_if_present() -> None:
    """若工作目錄存在 .env 檔案則自動載入環境變數。"""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass


def _build_config(
    *,
    engine: Literal["gemini", "opencc"],
    opencc_profile: Literal["s2twp", "s2tw", "s2t"],
    model: str,
    mode: TranslationMode,
    source_lang: str,
    api_key: str | None,
    auto_glossary: bool,
    glossary_path: Path | None,
    chain_context: bool,
    concurrency: int,
    thinking_level: Literal["minimal", "low", "medium", "high"] | None,
    temperature: float,
    pdf_bilingual_layout: Literal["interleaved", "side_by_side"],
    use_cache: bool,
    cache_db: str,
    taiwan_quotes: bool,
    cjk_spacing: bool,
    term_safeguard: bool,
    normalize_punctuation: bool,
) -> TranslationConfig:
    custom_glossary = Glossary.load_json(glossary_path) if glossary_path else None
    return TranslationConfig(
        engine=engine,
        opencc_profile=opencc_profile,
        model=model,
        mode=mode,
        source_lang=source_lang,
        api_key=api_key,
        auto_glossary=auto_glossary,
        custom_glossary=custom_glossary,
        chain_context=chain_context,
        concurrency=concurrency,
        thinking_level=thinking_level,
        temperature=temperature,
        pdf_bilingual_layout=pdf_bilingual_layout,
        use_cache=use_cache,
        cache_path=cache_db if use_cache else None,
        localization=LocalizationOptions(
            taiwan_quotes=taiwan_quotes,
            cjk_latin_spacing=cjk_spacing,
            terminology_safeguard=term_safeguard,
            normalize_punctuation=normalize_punctuation,
        ),
    )


@app.command("inspect")
def cmd_inspect(
    input_file: Path = typer.Argument(..., exists=True, readable=True, help="欲檢視的文件路徑（EPUB/DOCX/ODT/PDF/HTML/MD）"),
) -> None:
    """檢視文件結構（段落數、字元數、圖片、內嵌字型、目錄與連結統計）。"""
    info = inspect_document(input_file)
    table = Table(title=f"文件結構分析：{input_file.name}", show_header=True, header_style="bold cyan")
    table.add_column("項目", style="bold")
    table.add_column("數值")
    table.add_row("檔案格式", info.format.value.upper())
    table.add_row("可翻譯段落數", f"{info.unit_count:,}")
    table.add_row("估計待譯字元數", f"{info.char_count:,}")
    table.add_row("圖片數量", f"{info.image_count:,}")
    table.add_row("內嵌／使用字型數", f"{info.font_count:,}")
    table.add_row("目錄（TOC）項目數", f"{info.toc_count:,}")
    table.add_row("超連結數量", f"{info.link_count:,}")
    table.add_row("章節／區段數", f"{len(info.sections):,}")
    if info.metadata:
        for k, v in info.metadata.items():
            table.add_row(f"中繼資料 · {k}", str(v))
    console.print(table)


@app.command("glossary")
def cmd_glossary(
    input_file: Path = typer.Argument(..., exists=True, readable=True, help="來源文件路徑"),
    output: Path = typer.Option(Path("glossary.json"), "-o", "--output", help="輸出術語表 JSON 路徑"),
    model: str = typer.Option("gemini-4-hydrogen", "-m", "--model", help="使用的 Gemini 模型"),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Gemini API 金鑰（預設讀取 GEMINI_API_KEY）"),
) -> None:
    """僅抽取文件專有名詞術語表並輸出為 JSON，方便人工審訂後再進行全文翻譯。"""
    _load_dotenv_if_present()
    cfg = TranslationConfig(model=model, api_key=api_key, auto_glossary=True)
    with console.status(f"[bold cyan]正在以 {model} 抽取《{input_file.name}》專有名詞術語表……"):
        glossary = extract_document_glossary(input_file, config=cfg)

    glossary.save_json(output)
    console.print(
        Panel.fit(
            f"[bold green]術語表抽取完成！[/bold green]\n"
            f"書名譯名：{glossary.book_title or '（未指定）'}\n"
            f"詞條總數：{len(glossary.entries)} 筆\n"
            f"已儲存至：{output}",
            title="術語表摘要",
        )
    )


@app.command("translate")
def cmd_translate(
    input_file: Path = typer.Argument(..., exists=True, readable=True, help="來源文件路徑"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="輸出檔案路徑（省略則自動命名）"),
    engine: str = typer.Option("gemini", "--engine", help="翻譯引擎：gemini（AI 深度翻譯）或 opencc（離線極速簡轉臺，免 API Key）"),
    opencc_profile: str = typer.Option("s2twp", "--opencc-profile", help="OpenCC 規則：s2twp（含臺灣慣用語，推薦）/ s2tw / s2t"),
    mode: TranslationMode = typer.Option(TranslationMode.ZH_TW, "--mode", help="輸出模式：zh-tw 或 bilingual"),
    model: str = typer.Option("gemini-4-hydrogen", "-m", "--model", help="Gemini 模型名稱"),
    source_lang: str = typer.Option("auto", "--source-lang", help="來源語言（auto 自動偵測，或填 Simplified Chinese 啟用簡轉臺專屬精校）"),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Gemini API 金鑰（省略時讀取 GEMINI_API_KEY）"),
    glossary: Optional[Path] = typer.Option(None, "--glossary", exists=True, help="載入自訂術語表 JSON"),
    export_glossary: Optional[Path] = typer.Option(None, "--export-glossary", help="輸出本次使用的術語表 JSON"),
    auto_glossary: bool = typer.Option(True, "--auto-glossary/--no-auto-glossary", help="是否自動抽取全書術語表"),
    chain_context: bool = typer.Option(False, "--chain-context", help="啟用 Interactions API 同章節 previous_interaction_id 串接"),
    concurrency: int = typer.Option(4, "--concurrency", min=1, max=16, help="並行翻譯批次數"),
    thinking_level: Optional[str] = typer.Option("low", "--thinking-level", help="推理強度：minimal / low（預設）/ medium / high"),
    temperature: float = typer.Option(0.2, "--temperature", min=0.0, max=2.0, help="生成溫度"),
    pdf_bilingual_layout: str = typer.Option("interleaved", "--pdf-bilingual-layout", help="PDF 雙語排版：interleaved 或 side_by_side"),
    use_cache: bool = typer.Option(True, "--cache/--no-cache", help="是否啟用 SQLite 翻譯快取與斷點續傳"),
    cache_db: str = typer.Option(".tw_translator_cache.sqlite3", "--cache-db", help="快取資料庫路徑"),
    taiwan_quotes: bool = typer.Option(True, "--taiwan-quotes/--no-taiwan-quotes", help="轉換為臺灣全形「」『』引號"),
    cjk_spacing: bool = typer.Option(True, "--cjk-spacing/--no-cjk-spacing", help="中英數字混排自動補空格"),
    term_safeguard: bool = typer.Option(True, "--term-safeguard/--no-term-safeguard", help="套用臺灣用語安全修正表"),
    normalize_punctuation: bool = typer.Option(True, "--normalize-punctuation/--no-normalize-punctuation", help="規範中文全形標點"),
) -> None:
    """將單份外文或簡體中文文件無損翻譯／轉換為道地臺灣正體中文。"""
    _load_dotenv_if_present()
    cfg = _build_config(
        engine=engine,  # type: ignore[arg-type]
        opencc_profile=opencc_profile,  # type: ignore[arg-type]
        model=model,
        mode=mode,
        source_lang=source_lang,
        api_key=api_key,
        auto_glossary=auto_glossary,
        glossary_path=glossary,
        chain_context=chain_context,
        concurrency=concurrency,
        thinking_level=thinking_level,  # type: ignore[arg-type]
        temperature=temperature,
        pdf_bilingual_layout=pdf_bilingual_layout,  # type: ignore[arg-type]
        use_cache=use_cache,
        cache_db=cache_db,
        taiwan_quotes=taiwan_quotes,
        cjk_spacing=cjk_spacing,
        term_safeguard=term_safeguard,
        normalize_punctuation=normalize_punctuation,
    )

    out_path = output or default_output_path(input_file, mode)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"準備翻譯 {input_file.name}", total=None)

        def _on_progress(ev: ProgressEvent) -> None:
            if ev.total > 0:
                progress.update(task_id, total=ev.total, completed=ev.current, description=ev.message)
            else:
                progress.update(task_id, description=ev.message)

        result = translate_document(
            input_path=input_file,
            output_path=out_path,
            config=cfg,
            progress_callback=_on_progress,
        )

    if export_glossary:
        result.glossary.save_json(export_glossary)

    summary = Table.grid(padding=(0, 2))
    summary.add_row("[bold]輸出檔案：[/bold]", result.output_path)
    summary.add_row("[bold]格式／模式：[/bold]", f"{result.format.value.upper()} · {result.mode.value}")
    summary.add_row("[bold]使用模型：[/bold]", result.model)
    summary.add_row(
        "[bold]段落統計：[/bold]",
        f"共 {result.total_units:,} 段（新譯 {result.translated_units:,}、快取命中 {result.cached_units:,}）",
    )
    summary.add_row("[bold]保留資源：[/bold]", f"圖片 {result.document_info.image_count}、字型 {result.document_info.font_count}、目錄 {result.document_info.toc_count}、連結 {result.document_info.link_count}")
    summary.add_row("[bold]術語詞條：[/bold]", f"{len(result.glossary.entries)} 筆")
    summary.add_row(
        "[bold]Token 用量：[/bold]",
        f"總計 {result.usage.total_tokens:,}（輸入 {result.usage.input_tokens:,} / 輸出 {result.usage.output_tokens:,} / 快取 {result.usage.cached_tokens:,}）",
    )
    summary.add_row("[bold]總耗時：[/bold]", f"{result.elapsed_seconds:.1f} 秒")
    console.print(Panel(summary, title="[bold green]臺灣正體中文無損翻譯完成[/bold green]", border_style="green"))


@app.command("s2tw")
def cmd_s2tw(
    input_file: Path = typer.Argument(..., exists=True, readable=True, help="簡體中文來源文件路徑"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="輸出檔案路徑（省略則自動加 _zh-TW）"),
    profile: str = typer.Option("s2twp", "--profile", help="OpenCC 規則：s2twp（含臺灣慣用語，推薦）/ s2tw（僅轉字形）/ s2t"),
    glossary: Optional[Path] = typer.Option(None, "--glossary", exists=True, help="選填：載入自訂詞彙對照表 JSON"),
    taiwan_quotes: bool = typer.Option(True, "--taiwan-quotes/--no-taiwan-quotes", help="轉換為臺灣全形「」『』引號"),
    cjk_spacing: bool = typer.Option(True, "--cjk-spacing/--no-cjk-spacing", help="中英數字混排自動補空格"),
) -> None:
    """免 API Key！使用離線 OpenCC（s2twp）秒速將簡體中文文件無損轉為臺灣正體中文。"""
    custom_glossary = Glossary.load_json(glossary) if glossary else None
    cfg = TranslationConfig(
        engine="opencc",
        opencc_profile=profile,  # type: ignore[arg-type]
        mode=TranslationMode.ZH_TW,
        source_lang="Simplified Chinese",
        custom_glossary=custom_glossary,
        localization=LocalizationOptions(
            taiwan_quotes=taiwan_quotes,
            cjk_latin_spacing=cjk_spacing,
        ),
    )
    out_path = output or default_output_path(input_file, TranslationMode.ZH_TW)
    result = translate_document(input_file, output_path=out_path, config=cfg)
    console.print(
        Panel.fit(
            f"[bold green]離線簡轉臺完成！[/bold green]\n"
            f"輸出檔案：{result.output_path}\n"
            f"使用規則：{result.model}（免 API Key）\n"
            f"處理段落：{result.total_units:,} 段 · 耗時 {result.elapsed_seconds:.2f} 秒\n"
            f"保留資源：圖片 {result.document_info.image_count}、字型 {result.document_info.font_count}、目錄 {result.document_info.toc_count}、連結 {result.document_info.link_count}",
            title="tw-translate s2tw",
            border_style="green",
        )
    )


@app.command("batch")
def cmd_batch(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="包含待譯文件的資料夾"),
    out_dir: Optional[Path] = typer.Option(None, "-o", "--out-dir", help="輸出資料夾（預設輸出於原檔案同目錄）"),
    engine: str = typer.Option("gemini", "--engine", help="翻譯引擎：gemini 或 opencc（離線免金鑰簡轉臺）"),
    opencc_profile: str = typer.Option("s2twp", "--opencc-profile", help="OpenCC 規則（engine=opencc 時生效）"),
    mode: TranslationMode = typer.Option(TranslationMode.ZH_TW, "--mode", help="輸出模式：zh-tw 或 bilingual"),
    model: str = typer.Option("gemini-4-hydrogen", "-m", "--model", help="Gemini 模型名稱"),
    source_lang: str = typer.Option("auto", "--source-lang", help="來源語言（簡體中文可填 Simplified Chinese）"),
    recursive: bool = typer.Option(False, "-r", "--recursive", help="是否遞迴搜尋子資料夾"),
    concurrency: int = typer.Option(4, "--concurrency", min=1, max=16, help="單檔並行批次數"),
    cache_db: str = typer.Option(".tw_translator_cache.sqlite3", "--cache-db", help="共用快取資料庫路徑"),
) -> None:
    """批次翻譯資料夾內所有支援格式文件（EPUB/DOCX/ODT/PDF/HTML/Markdown）。"""
    _load_dotenv_if_present()
    pattern_iter = input_dir.rglob("*") if recursive else input_dir.glob("*")
    files: list[Path] = []
    for p in sorted(pattern_iter):
        if not p.is_file():
            continue
        if p.stem.endswith(("_zh-TW", "_bilingual")):
            continue
        try:
            DocumentFormat.from_path(p)
            files.append(p)
        except ValueError:
            continue

    if not files:
        console.print("[yellow]找不到任何支援格式的待譯文件。[/yellow]")
        raise typer.Exit(code=0)

    console.print(f"[bold cyan]共找到 {len(files)} 份文件，開始批次處理（引擎：{engine}）……[/bold cyan]")
    cfg = TranslationConfig(
        engine=engine,  # type: ignore[arg-type]
        opencc_profile=opencc_profile,  # type: ignore[arg-type]
        model=model,
        mode=mode,
        source_lang=source_lang,
        concurrency=concurrency,
        cache_path=cache_db,
    )

    for idx, fpath in enumerate(files, start=1):
        rel_out = (
            (out_dir / default_output_path(fpath, mode).name)
            if out_dir
            else default_output_path(fpath, mode)
        )
        console.print(f"\n[bold][{idx}/{len(files)}][/bold] {fpath.name} → {rel_out.name}")
        result = translate_document(fpath, output_path=rel_out, config=cfg)
        console.print(
            f"  [green]✓ 完成[/green]（{result.total_units} 段，耗時 {result.elapsed_seconds:.1f}s，{result.usage.total_tokens:,} tokens）"
        )


@app.command("audit")
def cmd_audit(
    input_file: Path = typer.Argument(..., exists=True, readable=True, help="欲健檢的譯檔路徑"),
    glossary: Optional[Path] = typer.Option(None, "--glossary", exists=True, help="選填術語表 JSON 以檢查譯名一致性"),
    mode: TranslationMode = typer.Option(TranslationMode.ZH_TW, "--mode", help="譯檔模式：zh-tw 或 bilingual"),
    threshold: float = typer.Option(98.0, "--threshold", min=0.0, max=100.0, help="品質通過門檻分數"),
    limit: int = typer.Option(25, "--limit", min=1, max=200, help="最多顯示的問題明細筆數"),
) -> None:
    """免 API Key！全面健檢譯檔的臺灣正體中文品質（區分輕微／嚴重異常與升級建議）。"""
    g = Glossary.load_json(glossary) if glossary else None
    report = audit_document(input_file, glossary=g, mode=mode, quality_threshold=threshold, max_issues=limit)

    color = "green" if report.passed_threshold else ("yellow" if report.quality_score >= 90 else "red")
    console.print(
        Panel.fit(
            f"[bold {color}]品質分數：{report.quality_score:.2f} / 100（門檻 {threshold:.1f} · {'通過' if report.passed_threshold else '未通過'}）[/bold {color}]\n"
            f"總段落數：{report.total_units:,} · 通過：{report.clean_units:,} · 待修正段落：{report.flagged_units:,}（輕微 {len(report.minor_uids)} 段／嚴重 {len(report.severe_uids)} 段）\n"
            f"問題分佈：{report.summary_by_type or '無問題'} · 建議動作：[bold]{report.recommended_action}[/bold]",
            title=f"臺灣正體品質健檢：{input_file.name}",
            border_style=color,
        )
    )
    if report.issues:
        tbl = Table(show_header=True, header_style="bold yellow")
        tbl.add_column("嚴重度", style="bold")
        tbl.add_column("類型", style="bold")
        tbl.add_column("UID")
        tbl.add_column("說明")
        tbl.add_column("片段摘錄", overflow="fold")
        for iss in report.issues[:limit]:
            sev_txt = "[red]severe[/red]" if iss.severity == "severe" else "[yellow]minor[/yellow]"
            tbl.add_row(sev_txt, iss.issue_type, iss.uid, iss.detail, iss.excerpt)
        console.print(tbl)


@app.command("repair")
def cmd_repair(
    input_file: Path = typer.Argument(..., exists=True, readable=True, help="欲修復的譯檔路徑"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="輸出檔案路徑（省略則另存 _repaired）"),
    engine: str = typer.Option("opencc", "--engine", help="修復引擎：opencc（免金鑰修輕微問題）或 gemini（AI 局部重譯）"),
    model: str = typer.Option("gemini-4-hydrogen", "-m", "--model", help="engine=gemini 時使用的模型"),
    uids: Optional[str] = typer.Option(None, "--uids", help="選填：僅重譯以逗號分隔的特定段落 UID"),
    source_file: Optional[Path] = typer.Option(None, "--source-file", exists=True, help="選填：原始外文檔案，供重譯與覆寫快取"),
    escalate: bool = typer.Option(False, "--escalate", help="啟用完整模型升級階梯閉環（OpenCC 清理輕微問題 + 高階模型逐階重譯嚴重問題）"),
    initial_model: str = typer.Option("gemini-3.5-flash-lite", "--initial-model", help="--escalate 時指定初次翻譯模型"),
    ladder: Optional[str] = typer.Option(None, "--ladder", help="覆寫模型升級階梯（逗號分隔，預設 gemini-3.5-flash-lite,gemini-4-hydrogen,gemini-4-neon）"),
    max_unit_escalations: int = typer.Option(2, "--max-unit-escalations", min=1, max=2, help="單段最多升級重譯次數上限（1~2）"),
    glossary: Optional[Path] = typer.Option(None, "--glossary", exists=True, help="選填術語表 JSON"),
    max_units: int = typer.Option(80, "--max-units", min=1, max=500, help="單次最多修復段落數"),
) -> None:
    """只針對品質健檢抓出的問題段落進行局部自動修復或模型升級閉環重譯（不重翻整本書）。"""
    import asyncio

    _load_dotenv_if_present()
    g = Glossary.load_json(glossary) if glossary else None
    ladder_list = (
        [m.strip() for m in ladder.split(",") if m.strip()]
        if ladder
        else list(DEFAULT_ESCALATION_LADDER)
    )

    if escalate:
        cfg = TranslationConfig(
            engine="gemini",
            model=initial_model,
            custom_glossary=g,
            escalation_ladder=ladder_list,
            max_unit_escalations=max_unit_escalations,
        )
        with console.status("[bold cyan]正在執行健檢驅動模型升級閉環……"):
            summary = asyncio.run(
                run_audit_escalation_loop_async(
                    input_file,
                    output_path=output or input_file.with_name(f"{input_file.stem}_repaired{input_file.suffix}"),
                    initial_model=initial_model,
                    source_file_path=source_file,
                    config=cfg,
                    glossary=g,
                    ladder=ladder_list,
                    max_unit_escalations=max_unit_escalations,
                    max_units_per_round=max_units,
                )
            )
        console.print(
            Panel.fit(
                f"[bold green]模型升級閉環完成（狀態：{summary.final_status}）[/bold green]\n"
                f"輸出檔案：{summary.output_path}\n"
                f"初次模型：{summary.initial_model} → 最終模型：{summary.final_model}\n"
                f"健檢問題：共 {summary.issues_found} 項（輕微 {summary.minor_issues_found}／嚴重 {summary.severe_issues_found}）\n"
                f"修復統計：OpenCC 零成本修復 {summary.opencc_repaired_units} 段 · 升級模型重譯 {summary.escalated_repaired_units} 段\n"
                f"品質分數：{summary.initial_score:.2f} → [bold green]{summary.final_score:.2f}[/bold green]"
                + (f"\n達重試上限跳過：{', '.join(summary.skipped_max_retry_uids)}" if summary.skipped_max_retry_uids else ""),
                title="tw-translate repair --escalate",
                border_style="green" if summary.final_status == "passed" else "yellow",
            )
        )
        return

    target_uid_list = [u.strip() for u in uids.split(",") if u.strip()] if uids else None
    cfg = TranslationConfig(
        engine="opencc" if engine == "opencc" else "gemini",
        model=model,
        custom_glossary=g,
    )
    with console.status("[bold cyan]正在掃描並局部修復問題段落……"):
        res = repair_document(
            input_file,
            output_path=output,
            config=cfg,
            glossary=g,
            target_uids=target_uid_list,
            source_file_path=source_file,
            max_units=max_units,
        )

    console.print(
        Panel.fit(
            f"[bold green]局部修復完成！[/bold green]\n"
            f"輸出檔案：{res.output_path}\n"
            f"修復段落：{res.repaired_unit_count:,} 段（OpenCC {res.opencc_repaired_count}／AI {res.ai_repaired_count} · 引擎：{res.engine_used}）\n"
            f"品質分數：{res.before_score:.2f} → [bold green]{res.after_score:.2f}[/bold green]（問題數 {res.before_issues} → {res.after_issues}）",
            title="tw-translate repair",
            border_style="green",
        )
    )


@app.command("agent")
def cmd_agent(
    prompt: Optional[str] = typer.Argument(None, help="自然語言任務指令（省略則進入多輪互動式總編對話模式）"),
    model: str = typer.Option("gemini-4-hydrogen", "-m", "--model", help="總編 Agent 決策模型"),
    translation_model: str = typer.Option("gemini-3.5-flash-lite", "--translation-model", help="Agent 初次翻譯的預設模型"),
    escalation_ladder: Optional[str] = typer.Option(
        None,
        "--escalation-ladder",
        help="覆寫模型升級階梯（逗號分隔，預設 gemini-3.5-flash-lite,gemini-4-hydrogen,gemini-4-neon）",
    ),
    max_unit_escalations: int = typer.Option(
        2,
        "--max-unit-escalations",
        min=1,
        max=2,
        help="單一段落最多升級重譯次數上限（1~2 次安全防護）",
    ),
    quality_threshold: float = typer.Option(98.0, "--quality-threshold", min=0.0, max=100.0, help="品質健檢通過分數門檻"),
    work_dir: Path = typer.Option(Path("."), "--dir", help="Agent 預設工作目錄"),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Gemini API 金鑰（省略時讀取 GEMINI_API_KEY）"),
    max_steps: int = typer.Option(12, "--max-steps", min=1, max=30, help="單輪最大自主工具步驟數"),
) -> None:
    """啟動基於 Interactions API Function Calling 的自主翻譯總編 Agent（內建健檢驅動模型升級閉環）。"""
    import asyncio

    _load_dotenv_if_present()
    ladder_list = (
        [m.strip() for m in escalation_ladder.split(",") if m.strip()]
        if escalation_ladder
        else list(DEFAULT_ESCALATION_LADDER)
    )
    agent = TranslationAgent(
        model=model,
        translation_model=translation_model,
        escalation_ladder=ladder_list,
        max_unit_escalations=max_unit_escalations,
        audit_quality_threshold=quality_threshold,
        api_key=api_key,
        base_dir=work_dir,
        max_steps=max_steps,
    )

    def _on_event(ev: AgentEvent) -> None:
        if ev.type == "tool_call":
            console.print(f"  [bold cyan]⚙ 步驟 {ev.step} 呼叫工具：[/bold cyan]{ev.tool_name}({ev.arguments})")
        elif ev.type == "tool_result":
            console.print(f"  [dim]✓ {ev.message}[/dim]")

    async def _run_once(msg: str) -> None:
        res = await agent.run(msg, on_event=_on_event)
        console.print(
            Panel(
                res.reply,
                title=f"[bold green]翻譯總編 Agent 回覆（共 {len(res.tool_calls)} 次工具呼叫 · {res.usage.total_tokens:,} tokens）[/bold green]",
                border_style="green",
            )
        )

    if prompt:
        asyncio.run(_run_once(prompt))
        return

    console.print(
        Panel.fit(
            f"[bold cyan]臺灣正體中文翻譯出版總編 Agent 已啟動[/bold cyan]\n"
            f"決策模型：{model} · 翻譯工具預設模型：{translation_model}\n"
            f"工作目錄：{work_dir.resolve()}\n"
            f"輸入您的自然語言需求（輸入 exit 或 quit 離開）。",
            title="tw-translate agent",
        )
    )
    while True:
        try:
            user_in = console.input("\n[bold yellow]您 > [/bold yellow]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n已結束對話。")
            break
        if not user_in:
            continue
        if user_in.lower() in {"exit", "quit", "q"}:
            break
        asyncio.run(_run_once(user_in))


@app.command("mcp")
def cmd_mcp(
    transport: str = typer.Option("stdio", "--transport", help="MCP 傳輸協定：stdio（預設，供 Antigravity/IDE 掛載）/ streamable-http / sse"),
) -> None:
    """啟動標準 MCP Server，讓外部 AI Agent 直接呼叫本專案翻譯、離線簡轉臺與品質健檢工具。"""
    _load_dotenv_if_present()
    run_mcp_server(transport=transport)


@app.command("web")
def cmd_web(
    host: str = typer.Option("127.0.0.1", "--host", help="監聽主機位址"),
    port: int = typer.Option(8765, "--port", help="監聽連接埠"),
    reload: bool = typer.Option(False, "--reload", help="開發模式熱重載"),
) -> None:
    """啟動本機 Web 視覺化翻譯介面（支援拖放上傳、即時進度與術語表檢視）。"""
    _load_dotenv_if_present()
    import uvicorn

    console.print(
        Panel.fit(
            f"[bold green]臺灣正體中文無損文件翻譯 Web UI 啟動中[/bold green]\n"
            f"請於瀏覽器開啟：[link=http://{host}:{port}]http://{host}:{port}[/link]\n"
            f"環境金鑰狀態：{'[green]已偵測到 GEMINI_API_KEY[/green]' if os.environ.get('GEMINI_API_KEY') else '[yellow]尚未設定 GEMINI_API_KEY（可於網頁介面中輸入）[/yellow]'}",
            title="tw-translate web",
        )
    )
    uvicorn.run(
        "tw_doc_translator.web.app:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    app()
