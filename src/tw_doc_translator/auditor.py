"""全書語系偵測、臺灣正體中文品質健檢（Audit）與局部自動修復（Repair）引擎。

功能：
1. `detect_document_language`：免呼叫 API 即時分析文件語言（簡體中文／繁體中文／英文／日文／韓文），
   並推薦最適引擎（離線 OpenCC 或 Gemini Interactions API）。
2. `audit_document`：全面掃描譯檔的每個文字單元，抓出殘留大陸慣用語、漏轉簡體字、疑似未譯外文段落、
   術語表不一致與未臺灣化標點，產出量化品質分數（0~100）與逐筆問題清單。
3. `repair_document_async`：僅針對審稿揪出的問題段落進行局部重譯／修正並無損回寫，
   不重跑整本書、不浪費 Token，並自動回傳修復前後的品質分數對比。
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Literal

from google import genai
from opencc import OpenCC
from pydantic import BaseModel, Field

from tw_doc_translator.cache import TranslationCache
from tw_doc_translator.formats import create_adapter
from tw_doc_translator.localizer import _MAINLAND_TO_TW_TERMS, localize_taiwan_text
from tw_doc_translator.markup import strip_placeholders
from tw_doc_translator.models import (
    DocumentInfo,
    Glossary,
    TokenUsage,
    TranslationConfig,
    TranslationMode,
    TranslationUnit,
)
from tw_doc_translator.opencc_converter import OpenCCLocalConverter
from tw_doc_translator.translator import (
    GeminiInteractionsTranslator,
    build_translation_batches,
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_PROTECTED_URL_CODE_RE = re.compile(r"(`[^`]+`|https?://\S+|[\w.+-]+@[\w-]+\.[\w.-]+)")
_CURLY_QUOTE_RE = re.compile(r"[“”]")

# 避免誤判的兩岸合法共用異體字（僅於 s2t 明顯轉變為繁體時才視為殘留簡體）
_OPENCC_S2T = OpenCC("s2t")


class LanguageDetectionResult(BaseModel):
    """文件語言偵測與最佳策略建議。"""

    path: str
    detected_language: str
    confidence: float = Field(ge=0.0, le=1.0)
    recommended_engine: Literal["gemini", "opencc"]
    recommended_source_lang: str
    cjk_ratio: float
    latin_ratio: float
    simplified_diff_ratio: float
    sample_preview: str
    document_info: DocumentInfo


class AuditIssue(BaseModel):
    """單筆品質健檢問題紀錄。"""

    uid: str
    section: str
    kind: str
    issue_type: Literal[
        "mainland_term",
        "simplified_residue",
        "untranslated_foreign",
        "glossary_mismatch",
        "punctuation_style",
    ]
    detail: str
    excerpt: str
    suggestion: str = ""


class AuditReport(BaseModel):
    """整份文件的臺灣正體中文品質健檢報告。"""

    path: str
    format: str
    total_units: int
    clean_units: int
    flagged_units: int
    issue_count: int
    quality_score: float = Field(ge=0.0, le=100.0)
    summary_by_type: dict[str, int] = Field(default_factory=dict)
    issues: list[AuditIssue] = Field(default_factory=list)


class RepairResult(BaseModel):
    """局部自動修復結果與前後品質對比。"""

    input_path: str
    output_path: str
    repaired_unit_count: int
    engine_used: str
    usage: TokenUsage
    before_score: float
    after_score: float
    before_issues: int
    after_issues: int
    after_report: AuditReport


def _clean_plain_for_check(text: str) -> str:
    plain = strip_placeholders(text)
    plain = _PROTECTED_URL_CODE_RE.sub(" ", plain)
    return plain.strip()


def detect_document_language(input_path: Path | str) -> LanguageDetectionResult:
    """分析文件主要語言並建議最適翻譯引擎（無需呼叫 API）。"""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到檔案：{path}")

    adapter = create_adapter(path)
    adapter.load(path)
    info = adapter.inspect()
    units = adapter.extract_units()

    # 均勻抽取最多 12,000 字元作為語系樣本
    step = max(1, len(units) // 80)
    samples: list[str] = []
    used = 0
    for u in units[::step]:
        plain = _clean_plain_for_check(u.text)
        if not plain:
            continue
        samples.append(plain)
        used += len(plain)
        if used >= 12000:
            break

    joined = "\n".join(samples)
    preview = joined[:240].replace("\n", " ").strip()

    cjk_chars = _CJK_RE.findall(joined)
    latin_chars = _LATIN_RE.findall(joined)
    kana_chars = _KANA_RE.findall(joined)
    hangul_chars = _HANGUL_RE.findall(joined)

    alpha_total = max(1, len(cjk_chars) + len(latin_chars) + len(kana_chars) + len(hangul_chars))
    cjk_ratio = len(cjk_chars) / alpha_total
    latin_ratio = len(latin_chars) / alpha_total
    kana_ratio = len(kana_chars) / alpha_total
    hangul_ratio = len(hangul_chars) / alpha_total

    simplified_diff_ratio = 0.0
    if len(cjk_chars) >= 4:
        cjk_str = "".join(cjk_chars[:4000])
        converted = _OPENCC_S2T.convert(cjk_str)
        diffs = sum(1 for a, b in zip(cjk_str, converted) if a != b)
        simplified_diff_ratio = diffs / max(1, len(cjk_str))

    if kana_ratio >= 0.12:
        detected = "Japanese"
        confidence = min(0.99, 0.7 + kana_ratio)
        rec_engine: Literal["gemini", "opencc"] = "gemini"
        rec_lang = "Japanese"
    elif hangul_ratio >= 0.15:
        detected = "Korean"
        confidence = min(0.99, 0.7 + hangul_ratio)
        rec_engine = "gemini"
        rec_lang = "Korean"
    elif cjk_ratio >= 0.45:
        if simplified_diff_ratio >= 0.018:
            detected = "Simplified Chinese"
            confidence = min(0.99, 0.75 + simplified_diff_ratio * 2.0)
            rec_engine = "opencc"
            rec_lang = "Simplified Chinese"
        else:
            detected = "Traditional Chinese"
            confidence = min(0.95, 0.7 + cjk_ratio * 0.25)
            rec_engine = "gemini"
            rec_lang = "auto"
    elif latin_ratio >= 0.5:
        detected = "English"
        confidence = min(0.95, 0.65 + latin_ratio * 0.3)
        rec_engine = "gemini"
        rec_lang = "English"
    else:
        detected = "Other"
        confidence = 0.5
        rec_engine = "gemini"
        rec_lang = "auto"

    return LanguageDetectionResult(
        path=str(path),
        detected_language=detected,
        confidence=round(confidence, 3),
        recommended_engine=rec_engine,
        recommended_source_lang=rec_lang,
        cjk_ratio=round(cjk_ratio, 3),
        latin_ratio=round(latin_ratio, 3),
        simplified_diff_ratio=round(simplified_diff_ratio, 4),
        sample_preview=preview,
        document_info=info,
    )


def _find_simplified_chars(plain: str) -> list[tuple[str, str]]:
    """找出字串中確定屬於簡體字（s2t 轉換後會變字）的字元對。"""
    cjk_only = "".join(_CJK_RE.findall(plain))
    if not cjk_only:
        return []
    conv = _OPENCC_S2T.convert(cjk_only)
    diffs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for a, b in zip(cjk_only, conv):
        if a != b and a not in seen:
            seen.add(a)
            diffs.append((a, b))
    return diffs


def audit_document(
    input_path: Path | str,
    *,
    glossary: Glossary | None = None,
    mode: TranslationMode = TranslationMode.ZH_TW,
    max_issues: int = 200,
) -> AuditReport:
    """全面健檢翻譯後文件的臺灣正體中文品質，回傳分數與逐段問題清單。"""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到檔案：{path}")

    adapter = create_adapter(path)
    adapter.load(path)
    info = adapter.inspect()
    units = adapter.extract_units()
    total_units = len(units)

    # 預先過濾有效術語對（原文 != 譯文，且原文長度 >= 3 避免短字誤報）
    glossary_checks: list[tuple[str, str]] = []
    if glossary and glossary.entries:
        for e in glossary.entries:
            s = e.source.strip()
            t = e.target.strip()
            if s and t and s.lower() != t.lower() and len(s) >= 3:
                glossary_checks.append((s, t))

    issues: list[AuditIssue] = []
    summary: dict[str, int] = {}
    flagged_uids: set[str] = set()

    def _record(
        u: TranslationUnit,
        issue_type: Literal[
            "mainland_term",
            "simplified_residue",
            "untranslated_foreign",
            "glossary_mismatch",
            "punctuation_style",
        ],
        detail: str,
        suggestion: str = "",
    ) -> None:
        flagged_uids.add(u.uid)
        summary[issue_type] = summary.get(issue_type, 0) + 1
        if len(issues) < max_issues:
            issues.append(
                AuditIssue(
                    uid=u.uid,
                    section=u.section,
                    kind=u.kind,
                    issue_type=issue_type,
                    detail=detail,
                    excerpt=strip_placeholders(u.text).strip()[:140],
                    suggestion=suggestion,
                )
            )

    for u in units:
        plain = _clean_plain_for_check(u.text)
        if not plain:
            continue

        cjk_n = len(_CJK_RE.findall(plain))
        latin_n = len(_LATIN_RE.findall(plain))
        kana_n = len(_KANA_RE.findall(plain))
        hangul_n = len(_HANGUL_RE.findall(plain))
        alpha_n = cjk_n + latin_n + kana_n + hangul_n

        # 1. 檢查疑似未譯外文（僅純臺灣正體模式下檢查，雙語對照本來就含原文段）
        if (
            mode == TranslationMode.ZH_TW
            and u.kind in {"body", "heading", "toc", "caption", "footnote"}
            and alpha_n >= 35
            and cjk_n <= 2
            and (latin_n + kana_n + hangul_n) / max(1, alpha_n) >= 0.85
        ):
            _record(
                u,
                "untranslated_foreign",
                f"段落含 {alpha_n} 個外文字元但幾乎無中文，疑似漏譯。",
                "建議使用 Gemini 重新翻譯此段。",
            )
            continue

        # 以下項目僅針對含中文的段落檢查
        if cjk_n == 0:
            continue

        # 2. 檢查殘留簡體字
        simp_pairs = _find_simplified_chars(plain)
        if simp_pairs:
            sample_str = "、".join(f"{a}→{b}" for a, b in simp_pairs[:5])
            _record(
                u,
                "simplified_residue",
                f"偵測到 {len(simp_pairs)} 個殘留簡體字（{sample_str}）。",
                "可透過 OpenCC 或重新本地化自動修正。",
            )

        # 3. 檢查殘留中國大陸慣用語
        found_terms: list[tuple[str, str]] = []
        for src_term, tw_term in _MAINLAND_TO_TW_TERMS:
            if src_term != tw_term and src_term in plain:
                found_terms.append((src_term, tw_term))
                if len(found_terms) >= 4:
                    break
        if found_terms:
            term_str = "、".join(f"{s}→{t}" for s, t in found_terms)
            _record(
                u,
                "mainland_term",
                f"偵測到中國大陸用語：{term_str}。",
                "建議轉換為臺灣標準慣用語。",
            )

        # 4. 檢查中文語境殘留彎引號（非臺灣全形「」）
        if _CURLY_QUOTE_RE.search(plain):
            _record(
                u,
                "punctuation_style",
                "中文語境殘留彎雙引號（“”），建議改用臺灣全形「」。",
                "套用臺灣標點在地化規則即可修正。",
            )

        # 5. 檢查術語表一致性
        for src_term, tgt_term in glossary_checks:
            if src_term in plain and tgt_term not in plain:
                _record(
                    u,
                    "glossary_mismatch",
                    f"出現術語表原文「{src_term}」，未使用統一譯名「{tgt_term}」。",
                    f"建議統一改為「{tgt_term}」。",
                )
                break

    flagged_count = len(flagged_uids)
    clean_units = max(0, total_units - flagged_count)
    score = 100.0 if total_units == 0 else round((clean_units / total_units) * 100.0, 2)

    return AuditReport(
        path=str(path),
        format=info.format.value,
        total_units=total_units,
        clean_units=clean_units,
        flagged_units=flagged_count,
        issue_count=sum(summary.values()),
        quality_score=score,
        summary_by_type=summary,
        issues=issues,
    )


async def repair_document_async(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    config: TranslationConfig | None = None,
    glossary: Glossary | None = None,
    target_uids: list[str] | None = None,
    max_units: int = 80,
    client: genai.Client | None = None,
) -> RepairResult:
    """只針對品質健檢揪出的異常段落進行局部自動修復，無損回寫並回傳前後品質分數。"""
    src_path = Path(input_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"找不到檔案：{src_path}")

    cfg = config or TranslationConfig()
    active_glossary = glossary or cfg.custom_glossary
    out_path = Path(output_path) if output_path else src_path.with_name(f"{src_path.stem}_repaired{src_path.suffix}")

    before_report = audit_document(src_path, glossary=active_glossary, mode=cfg.mode, max_issues=500)

    # 彙整要修復的 uid 集合
    issue_types_by_uid: dict[str, set[str]] = {}
    for iss in before_report.issues:
        issue_types_by_uid.setdefault(iss.uid, set()).add(iss.issue_type)

    if target_uids:
        selected_uids = list(dict.fromkeys(target_uids))[:max_units]
    else:
        selected_uids = list(issue_types_by_uid.keys())[:max_units]

    usage = TokenUsage()
    if not selected_uids:
        # 已經 100 分無問題，直接回傳
        return RepairResult(
            input_path=str(src_path),
            output_path=str(src_path),
            repaired_unit_count=0,
            engine_used="none",
            usage=usage,
            before_score=before_report.quality_score,
            after_score=before_report.quality_score,
            before_issues=before_report.issue_count,
            after_issues=before_report.issue_count,
            after_report=before_report,
        )

    adapter = create_adapter(src_path)
    adapter.load(src_path)
    units_by_uid = {u.uid: u for u in adapter.extract_units()}

    repaired_map: dict[str, str] = {}
    ai_units: list[TranslationUnit] = []
    local_units: list[TranslationUnit] = []

    for uid in selected_uids:
        u = units_by_uid.get(uid)
        if u is None:
            continue
        itypes = issue_types_by_uid.get(uid, set())
        # 若為未譯外文或術語不一致且引擎允許 Gemini，送交 AI 局部重譯；其餘簡體／大陸用語／標點用離線極速無損修正
        needs_ai = bool(itypes & {"untranslated_foreign", "glossary_mismatch"}) or (
            target_uids is not None and cfg.engine == "gemini"
        )
        if needs_ai and cfg.engine == "gemini":
            ai_units.append(u)
        else:
            local_units.append(u)

    # 1. 離線確定性修復（零成本、毫秒級）
    if local_units:
        conv = OpenCCLocalConverter(
            profile=cfg.opencc_profile,
            localization=cfg.localization,
            custom_glossary=active_glossary,
        )
        repaired_map.update(conv.convert_units(local_units))

    # 2. AI 局部重譯（僅針對漏譯外文或指定段落）
    if ai_units:
        translator = GeminiInteractionsTranslator(cfg, client=client)
        batches = build_translation_batches(
            ai_units,
            max_chars=cfg.batch_max_chars,
            max_units=cfg.batch_max_units,
        )
        cache: TranslationCache | None = (
            TranslationCache(cfg.cache_path) if (cfg.use_cache and cfg.cache_path) else None
        )
        try:
            g_fp = active_glossary.fingerprint() if active_glossary else Glossary().fingerprint()
            for batch in batches:
                batch_res, batch_usage, _ = await translator.translate_batch(
                    batch,
                    glossary=active_glossary,
                )
                usage.add(batch_usage)
                repaired_map.update(batch_res)
                if cache and batch_res:
                    pairs = [(u.text, batch_res[u.uid]) for u in batch if u.uid in batch_res]
                    cache.put_many(pairs, cfg.model, cfg.source_lang, g_fp)
        finally:
            if cache is not None:
                cache.close()

    # 確保所有修復譯文套用臺灣在地化規則並無損寫回原文件結構（以 ZH_TW 就地替換模式回寫修復段落）
    final_map = {
        uid: localize_taiwan_text(txt, cfg.localization)
        for uid, txt in repaired_map.items()
    }
    adapter.apply_translations(final_map, TranslationMode.ZH_TW, cfg)
    adapter.save(out_path)

    after_report = audit_document(out_path, glossary=active_glossary, mode=cfg.mode, max_issues=500)
    engine_label = (
        f"hybrid(opencc+{cfg.model})"
        if (local_units and ai_units)
        else (cfg.model if ai_units else f"opencc:{cfg.opencc_profile}")
    )

    return RepairResult(
        input_path=str(src_path),
        output_path=str(out_path),
        repaired_unit_count=len(final_map),
        engine_used=engine_label,
        usage=usage,
        before_score=before_report.quality_score,
        after_score=after_report.quality_score,
        before_issues=before_report.issue_count,
        after_issues=after_report.issue_count,
        after_report=after_report,
    )


def repair_document(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    config: TranslationConfig | None = None,
    glossary: Glossary | None = None,
    target_uids: list[str] | None = None,
    max_units: int = 80,
    client: genai.Client | None = None,
) -> RepairResult:
    """同步執行文件局部品質修復。"""
    return asyncio.run(
        repair_document_async(
            input_path,
            output_path,
            config=config,
            glossary=glossary,
            target_uids=target_uids,
            max_units=max_units,
            client=client,
        )
    )
