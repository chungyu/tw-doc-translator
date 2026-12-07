"""標準 Model Context Protocol（MCP）Server 介面。

讓 Antigravity、Claude Code 或任何支援 MCP 的外部 AI Agent 直接呼叫本專案的
無損翻譯、免金鑰離線簡轉臺（OpenCC）、術語表抽取與全書品質健檢／修復能力。

相容 `mcp >= 2.0`（`MCPServer`）與 `mcp 1.x`（`FastMCP`）。
啟動方式：`tw-translate mcp`（預設 stdio）或 `tw-translate mcp --transport streamable-http`。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from tw_doc_translator.auditor import (
    audit_document,
    detect_document_language,
    repair_document_async,
    run_audit_escalation_loop_async,
)
from tw_doc_translator.models import (
    DocumentFormat,
    Glossary,
    GlossaryEntry,
    TranslationConfig,
    TranslationMode,
)
from tw_doc_translator.pipeline import (
    default_output_path,
    extract_document_glossary_async,
    translate_document_async,
)

try:
    from mcp.server.mcpserver import MCPServer as _BaseMCPServer
except ImportError:  # pragma: no cover - 相容 mcp 1.x
    from mcp.server.fastmcp import FastMCP as _BaseMCPServer  # type: ignore[assignment]


def _parse_glossary_inputs(
    glossary_path: str = "",
    custom_glossary_json: str = "",
) -> Glossary | None:
    g: Glossary | None = None
    if glossary_path.strip():
        g = Glossary.load_json(Path(glossary_path).expanduser())
    if custom_glossary_json.strip():
        raw = json.loads(custom_glossary_json)
        if isinstance(raw, dict) and "entries" in raw:
            override = Glossary.model_validate(raw)
        elif isinstance(raw, dict):
            override = Glossary(
                entries=[
                    GlossaryEntry(source=str(k), target=str(v))
                    for k, v in raw.items()
                    if str(k).strip() and str(v).strip()
                ]
            )
        else:
            raise ValueError("custom_glossary_json 必須是 JSON 物件。")
        g = g.merge(override) if g else override
    return g


def create_mcp_server() -> Any:
    """建立並註冊全部臺灣正體中文無損文件翻譯 MCP 工具。"""
    server = _BaseMCPServer(
        name="tw-doc-translator",
        instructions=(
            "臺灣正體中文無損文件翻譯與簡轉臺 MCP 伺服器。"
            "支援 EPUB、DOCX、ODT、PDF、HTML 與 Markdown，保留原書排版、圖片、字型、目錄與內部連結。"
            "簡體中文文件建議優先使用免 API Key 的 convert_s2tw_offline 工具秒速轉換。"
        ),
    )

    @server.tool()
    async def scan_documents(directory: str, recursive: bool = False) -> str:
        """掃描資料夾內所有支援格式文件（EPUB/DOCX/ODT/PDF/HTML/Markdown）。"""
        target = Path(directory).expanduser().resolve()
        if not target.is_dir():
            return json.dumps({"ok": False, "error": f"找不到資料夾：{target}"}, ensure_ascii=False)
        it = target.rglob("*") if recursive else target.glob("*")
        files = []
        for p in sorted(it):
            if not p.is_file():
                continue
            try:
                fmt = DocumentFormat.from_path(p)
            except ValueError:
                continue
            files.append(
                {
                    "path": str(p),
                    "name": p.name,
                    "format": fmt.value,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                }
            )
        return json.dumps({"ok": True, "count": len(files), "files": files}, ensure_ascii=False, indent=2)

    @server.tool()
    async def inspect_document_tool(file_path: str) -> str:
        """免消耗 API Token 檢視文件結構（段落、圖片、字型、目錄、連結）並自動偵測語系與推薦引擎。"""
        det = await asyncio.to_thread(detect_document_language, Path(file_path).expanduser())
        return det.model_dump_json(indent=2)

    @server.tool()
    async def convert_s2tw_offline(
        file_path: str,
        output_path: str = "",
        profile: str = "s2twp",
        custom_glossary_json: str = "",
    ) -> str:
        """免 Gemini API Key！以離線 OpenCC（預設 s2twp）極速將簡體中文文件無損轉為臺灣正體中文。"""
        src = Path(file_path).expanduser()
        out = Path(output_path).expanduser() if output_path.strip() else default_output_path(src, TranslationMode.ZH_TW)
        custom_g = _parse_glossary_inputs(custom_glossary_json=custom_glossary_json)
        cfg = TranslationConfig(
            engine="opencc",
            opencc_profile=profile if profile in {"s2twp", "s2tw", "s2t"} else "s2twp",  # type: ignore[arg-type]
            mode=TranslationMode.ZH_TW,
            source_lang="Simplified Chinese",
            custom_glossary=custom_g,
        )
        res = await translate_document_async(src, output_path=out, config=cfg)
        return res.model_dump_json(indent=2)

    @server.tool()
    async def extract_glossary_tool(
        file_path: str,
        output_path: str = "",
        model: str = "gemini-3.5-flash-lite",
        source_lang: str = "auto",
    ) -> str:
        """使用 Gemini Interactions API 抽取全書專有名詞術語表並輸出為 JSON。"""
        src = Path(file_path).expanduser()
        out = Path(output_path).expanduser() if output_path.strip() else src.with_name(f"{src.stem}_glossary.json")
        cfg = TranslationConfig(model=model, source_lang=source_lang, auto_glossary=True)
        glossary, usage = await extract_document_glossary_async(src, config=cfg)
        glossary.save_json(out)
        return json.dumps(
            {
                "glossary_path": str(out),
                "book_title": glossary.book_title,
                "entry_count": len(glossary.entries),
                "usage": usage.model_dump(),
            },
            ensure_ascii=False,
            indent=2,
        )

    @server.tool()
    async def translate_document_tool(
        file_path: str,
        output_path: str = "",
        mode: str = "zh-tw",
        model: str = "gemini-3.5-flash-lite",
        source_lang: str = "auto",
        thinking_level: str = "low",
        concurrency: int = 2,
        glossary_path: str = "",
        custom_glossary_json: str = "",
    ) -> str:
        """使用最新 Google GenAI Interactions API 將外文或簡體文件無損翻譯為道地臺灣正體中文。"""
        src = Path(file_path).expanduser()
        t_mode = TranslationMode(mode)
        out = Path(output_path).expanduser() if output_path.strip() else default_output_path(src, t_mode)
        custom_g = _parse_glossary_inputs(glossary_path=glossary_path, custom_glossary_json=custom_glossary_json)
        cfg = TranslationConfig(
            engine="gemini",
            model=model,
            mode=t_mode,
            source_lang=source_lang,
            thinking_level=thinking_level,  # type: ignore[arg-type]
            concurrency=max(1, min(8, concurrency)),
            custom_glossary=custom_g,
            auto_glossary=(custom_g is None),
        )
        res = await translate_document_async(src, output_path=out, config=cfg)
        return res.model_dump_json(indent=2)

    @server.tool()
    async def audit_and_repair_document(
        file_path: str,
        auto_repair: bool = False,
        escalate: bool = False,
        initial_model: str = "gemini-3.5-flash-lite",
        source_file_path: str = "",
        output_path: str = "",
        repair_engine: str = "opencc",
        model: str = "gemini-4-hydrogen",
        glossary_path: str = "",
        max_unit_escalations: int = 2,
        mode: str = "zh-tw",
    ) -> str:
        """對譯檔執行全書臺灣正體品質健檢；設 auto_repair=True 可局部修復，設 escalate=True 啟用完整模型升級階梯閉環。"""
        src = Path(file_path).expanduser()
        glossary = Glossary.load_json(Path(glossary_path).expanduser()) if glossary_path.strip() else None
        t_mode = TranslationMode(mode)
        if not auto_repair and not escalate:
            report = await asyncio.to_thread(audit_document, src, glossary=glossary, mode=t_mode)
            return report.model_dump_json(indent=2)

        out = Path(output_path).expanduser() if output_path.strip() else src.with_name(f"{src.stem}_repaired{src.suffix}")
        orig_src = Path(source_file_path).expanduser() if source_file_path.strip() else None
        if escalate:
            cfg = TranslationConfig(
                engine="gemini",
                model=initial_model,
                mode=t_mode,
                custom_glossary=glossary,
                max_unit_escalations=max(1, min(2, max_unit_escalations)),
            )
            summary = await run_audit_escalation_loop_async(
                src,
                output_path=out,
                initial_model=initial_model,
                source_file_path=orig_src,
                config=cfg,
                glossary=glossary,
                max_unit_escalations=max(1, min(2, max_unit_escalations)),
            )
            return summary.model_dump_json(indent=2)

        cfg = TranslationConfig(
            engine="opencc" if repair_engine == "opencc" else "gemini",
            model=model,
            mode=t_mode,
            custom_glossary=glossary,
        )
        rep = await repair_document_async(
            src,
            output_path=out,
            config=cfg,
            glossary=glossary,
            source_file_path=orig_src,
        )
        return rep.model_dump_json(indent=2)

    return server


def run_mcp_server(transport: str = "stdio") -> None:
    """啟動 MCP Server（支援 stdio / streamable-http / sse）。"""
    server = create_mcp_server()
    server.run(transport=transport)
