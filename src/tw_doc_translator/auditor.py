"""全書語系偵測、臺灣正體中文品質健檢（Audit）、局部自動修復（Repair）與模型升級閉環引擎。

功能：
1. `detect_document_language`：免呼叫 API 即時分析文件語言（簡體中文／繁體中文／英文／日文／韓文），
   並推薦最適引擎（離線 OpenCC 或 Gemini Interactions API）。
2. `audit_document`：全面掃描譯檔的每個文字單元，區分「輕微問題（`minor`：簡體殘留、大陸用語、標點）」
   與「嚴重問題（`severe`：外文漏譯、違反術語表）」，產出量化品質分數、門檻判定與建議動作。
3. `repair_document_async`：支援指定 `target_uids`、升級後的 `model`、來源原文檔（`source_file_path`）與
   所屬章節上下文局部重譯，並同步覆寫原快取與新模型快取後無損回寫檔案。
4. `run_audit_escalation_loop_async`：實作「Audit-Driven Model Escalation Loop」完整閉環：
   輕微問題先以 OpenCC 零成本秒修 → 嚴重問題依模型階梯逐階升級重譯 → 單段重試上限防護 → 產出結構化執行摘要。
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Literal

from google import genai
from opencc import OpenCC
from pydantic import BaseModel, Field

from tw_doc_translator.cache import TranslationCache
from tw_doc_translator.formats import create_adapter
from tw_doc_translator.localizer import _MAINLAND_TO_TW_TERMS, localize_taiwan_text
from tw_doc_translator.markup import strip_placeholders
from tw_doc_translator.models import (
    DEFAULT_ESCALATION_LADDER,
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

_OPENCC_S2T = OpenCC("s2t")

IssueType = Literal[
    "mainland_term",
    "simplified_residue",
    "untranslated_foreign",
    "glossary_mismatch",
    "punctuation_style",
]
IssueSeverity = Literal["minor", "severe"]

# 問題類型對應的嚴重程度分類
_ISSUE_SEVERITY_MAP: dict[str, IssueSeverity] = {
    "simplified_residue": "minor",
    "mainland_term": "minor",
    "punctuation_style": "minor",
    "untranslated_foreign": "severe",
    "glossary_mismatch": "severe",
}


def next_escalation_model(
    current_model: str,
    ladder: list[str] | None = None,
) -> str | None:
    """依據模型升級階梯回傳下一階高階模型名稱；若已達頂階則回傳 None。"""
    chain = [m.strip() for m in (ladder or DEFAULT_ESCALATION_LADDER) if m.strip()]
    if not chain:
        return None
    cur = (current_model or "").strip()
    if cur in chain:
        idx = chain.index(cur)
        return chain[idx + 1] if idx + 1 < len(chain) else None
    # 若前次為離線 opencc 或未知輕量模型，優先從階梯中階（或首階）啟動
    if cur.startswith("opencc:"):
        return chain[0]
    return chain[1] if len(chain) > 1 else chain[0]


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
    """單筆品質健檢問題紀錄（含嚴重程度分類）。"""

    uid: str
    section: str
    kind: str
    issue_type: IssueType
    severity: IssueSeverity = "minor"
    detail: str
    excerpt: str
    suggestion: str = ""


class AuditReport(BaseModel):
    """整份文件的臺灣正體中文品質健檢報告（含嚴重度分流與門檻評估）。"""

    path: str
    format: str
    total_units: int
    clean_units: int
    flagged_units: int
    issue_count: int
    quality_score: float = Field(ge=0.0, le=100.0)
    quality_threshold: float = 98.0
    passed_threshold: bool = True
    summary_by_type: dict[str, int] = Field(default_factory=dict)
    summary_by_severity: dict[str, int] = Field(default_factory=dict)
    minor_uids: list[str] = Field(default_factory=list)
    severe_uids: list[str] = Field(default_factory=list)
    severe_sections: list[str] = Field(default_factory=list)
    recommended_action: Literal[
        "pass",
        "opencc_repair",
        "escalate_model",
        "opencc_then_escalate",
    ] = "pass"
    issues: list[AuditIssue] = Field(default_factory=list)


class RepairResult(BaseModel):
    """局部自動修復結果與前後品質對比。"""

    input_path: str
    output_path: str
    repaired_unit_count: int
    repaired_uids: list[str] = Field(default_factory=list)
    opencc_repaired_count: int = 0
    ai_repaired_count: int = 0
    engine_used: str
    usage: TokenUsage
    before_score: float
    after_score: float
    before_issues: int
    after_issues: int
    after_report: AuditReport


class EscalationStepRecord(BaseModel):
    """單次模型升級局部重譯的執行紀錄。"""

    round_index: int
    from_model: str
    to_model: str
    attempted_uids: list[str] = Field(default_factory=list)
    repaired_count: int = 0
    before_score: float
    after_score: float
    remaining_severe_count: int
    usage: TokenUsage = Field(default_factory=TokenUsage)


class EscalationSummary(BaseModel):
    """健檢驅動模型升級閉環（Audit-Driven Model Escalation Loop）完整執行摘要。"""

    input_path: str
    output_path: str
    initial_model: str
    final_model: str
    ladder: list[str] = Field(default_factory=list)
    max_unit_escalations: int = 2
    initial_score: float
    final_score: float
    issues_found: int
    minor_issues_found: int
    severe_issues_found: int
    opencc_repaired_units: int = 0
    escalated_repaired_units: int = 0
    escalation_history: list[EscalationStepRecord] = Field(default_factory=list)
    skipped_max_retry_uids: list[str] = Field(default_factory=list)
    remaining_severe_uids: list[str] = Field(default_factory=list)
    final_status: Literal["passed", "passed_with_warnings", "needs_review"] = "passed"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    final_report: AuditReport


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
    quality_threshold: float = 98.0,
    max_issues: int = 200,
) -> AuditReport:
    """全面健檢翻譯後文件的臺灣正體中文品質，回傳嚴重度分類、問題 UID 與建議策略。"""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到檔案：{path}")

    adapter = create_adapter(path)
    adapter.load(path)
    info = adapter.inspect()
    units = adapter.extract_units()
    total_units = len(units)

    glossary_checks: list[tuple[str, str]] = []
    if glossary and glossary.entries:
        for e in glossary.entries:
            s = e.source.strip()
            t = e.target.strip()
            if s and t and s.lower() != t.lower() and len(s) >= 3:
                glossary_checks.append((s, t))

    issues: list[AuditIssue] = []
    summary_by_type: dict[str, int] = {}
    summary_by_severity: dict[str, int] = {}
    flagged_uids: set[str] = set()
    minor_uid_order: list[str] = []
    minor_uid_seen: set[str] = set()
    severe_uid_order: list[str] = []
    severe_uid_seen: set[str] = set()
    severe_sections_order: list[str] = []
    severe_sections_seen: set[str] = set()

    def _record(
        u: TranslationUnit,
        issue_type: IssueType,
        detail: str,
        suggestion: str = "",
    ) -> None:
        severity: IssueSeverity = _ISSUE_SEVERITY_MAP[issue_type]
        flagged_uids.add(u.uid)
        summary_by_type[issue_type] = summary_by_type.get(issue_type, 0) + 1
        summary_by_severity[severity] = summary_by_severity.get(severity, 0) + 1

        if severity == "severe":
            if u.uid not in severe_uid_seen:
                severe_uid_seen.add(u.uid)
                severe_uid_order.append(u.uid)
            if u.section and u.section not in severe_sections_seen:
                severe_sections_seen.add(u.section)
                severe_sections_order.append(u.section)
        else:
            if u.uid not in minor_uid_seen:
                minor_uid_seen.add(u.uid)
                minor_uid_order.append(u.uid)

        if len(issues) < max_issues:
            issues.append(
                AuditIssue(
                    uid=u.uid,
                    section=u.section,
                    kind=u.kind,
                    issue_type=issue_type,
                    severity=severity,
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

        # 1. [severe] 疑似未譯外文（僅純臺灣正體模式下檢查）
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
                "建議升級高階 Gemini 模型並帶入章節上下文重新翻譯此段。",
            )
            continue

        if cjk_n == 0:
            continue

        # 2. [minor] 殘留簡體字
        simp_pairs = _find_simplified_chars(plain)
        if simp_pairs:
            sample_str = "、".join(f"{a}→{b}" for a, b in simp_pairs[:5])
            _record(
                u,
                "simplified_residue",
                f"偵測到 {len(simp_pairs)} 個殘留簡體字（{sample_str}）。",
                "可透過離線 OpenCC（零成本）自動修正。",
            )

        # 3. [minor] 殘留中國大陸慣用語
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
                "可透過離線 OpenCC 與臺灣在地化後處理器自動修正。",
            )

        # 4. [minor] 中文語境殘留彎引號
        if _CURLY_QUOTE_RE.search(plain):
            _record(
                u,
                "punctuation_style",
                "中文語境殘留彎雙引號（“”），建議改用臺灣全形「」。",
                "套用臺灣標點在地化規則即可修正。",
            )

        # 5. [severe] 嚴重違反術語表一致性
        for src_term, tgt_term in glossary_checks:
            if src_term in plain and tgt_term not in plain:
                _record(
                    u,
                    "glossary_mismatch",
                    f"出現術語表原文「{src_term}」，未使用統一譯名「{tgt_term}」。",
                    f"建議升級模型並帶入術語表重譯，統一改為「{tgt_term}」。",
                )
                break

    # minor_uids 排除同時具有 severe 問題的段落（由高階模型重譯時一併處理）
    pure_minor_uids = [uid for uid in minor_uid_order if uid not in severe_uid_seen]
    flagged_count = len(flagged_uids)
    clean_units = max(0, total_units - flagged_count)
    score = 100.0 if total_units == 0 else round((clean_units / total_units) * 100.0, 2)
    passed_threshold = score >= quality_threshold and len(severe_uid_order) == 0

    if pure_minor_uids and severe_uid_order:
        rec_action: Literal["pass", "opencc_repair", "escalate_model", "opencc_then_escalate"] = "opencc_then_escalate"
    elif severe_uid_order:
        rec_action = "escalate_model"
    elif pure_minor_uids:
        rec_action = "opencc_repair"
    else:
        rec_action = "pass"

    return AuditReport(
        path=str(path),
        format=info.format.value,
        total_units=total_units,
        clean_units=clean_units,
        flagged_units=flagged_count,
        issue_count=sum(summary_by_type.values()),
        quality_score=score,
        quality_threshold=quality_threshold,
        passed_threshold=passed_threshold,
        summary_by_type=summary_by_type,
        summary_by_severity=summary_by_severity,
        minor_uids=pure_minor_uids,
        severe_uids=severe_uid_order,
        severe_sections=severe_sections_order,
        recommended_action=rec_action,
        issues=issues,
    )


def _build_section_context_notes(
    batch_units: list[TranslationUnit],
    all_units: list[TranslationUnit],
    issue_details_by_uid: dict[str, list[str]],
) -> str:
    """為升級模型局部重譯組裝所屬章節前後文脈絡與前次健檢失敗原因。"""
    index_by_uid = {u.uid: idx for idx, u in enumerate(all_units)}
    batch_uid_set = {u.uid for u in batch_units}
    lines: list[str] = []

    # 1. 列出本次重譯段落的前次健檢問題原因
    reasons: list[str] = []
    for u in batch_units:
        for d in issue_details_by_uid.get(u.uid, []):
            reasons.append(f"- [{u.uid}] {d}")
    if reasons:
        lines.append("前次初譯未通過健檢原因（務必徹底修正，絕不可再漏譯外文或違反術語表）：")
        lines.extend(reasons[:12])

    # 2. 摘取同章節相鄰乾淨段落作為文脈參考（最多 4 段，每段至多 160 字）
    neighbor_excerpts: list[str] = []
    seen_neighbor: set[str] = set()
    for u in batch_units:
        pos = index_by_uid.get(u.uid)
        if pos is None:
            continue
        cur_section = all_units[pos].section
        for offset in (-1, 1):
            npos = pos + offset
            if 0 <= npos < len(all_units):
                nb = all_units[npos]
                if nb.section == cur_section and nb.uid not in batch_uid_set and nb.uid not in seen_neighbor:
                    plain = strip_placeholders(nb.text).strip()
                    if plain:
                        seen_neighbor.add(nb.uid)
                        neighbor_excerpts.append(f"- ({nb.section}) {plain[:160]}")
            if len(neighbor_excerpts) >= 4:
                break
        if len(neighbor_excerpts) >= 4:
            break

    if neighbor_excerpts:
        lines.append("同章節相鄰段落語境參考：")
        lines.extend(neighbor_excerpts)

    return "\n".join(lines)


async def repair_document_async(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    config: TranslationConfig | None = None,
    glossary: Glossary | None = None,
    target_uids: list[str] | None = None,
    source_file_path: Path | str | None = None,
    cache_overwrite_models: list[str] | None = None,
    include_context: bool = True,
    max_units: int = 80,
    client: genai.Client | None = None,
) -> RepairResult:
    """只針對品質健檢揪出的異常段落（或指定 target_uids）進行局部自動修復，
    支援帶入來源原文與章節上下文以指定模型重譯、覆寫原快取，並無損回寫檔案。
    """
    src_path = Path(input_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"找不到檔案：{src_path}")

    cfg = config or TranslationConfig()
    active_glossary = glossary or cfg.custom_glossary
    out_path = Path(output_path) if output_path else src_path.with_name(f"{src_path.stem}_repaired{src_path.suffix}")

    before_report = audit_document(
        src_path,
        glossary=active_glossary,
        mode=cfg.mode,
        quality_threshold=cfg.audit_quality_threshold,
        max_issues=500,
    )

    issue_types_by_uid: dict[str, set[str]] = {}
    issue_details_by_uid: dict[str, list[str]] = {}
    for iss in before_report.issues:
        issue_types_by_uid.setdefault(iss.uid, set()).add(iss.issue_type)
        issue_details_by_uid.setdefault(iss.uid, []).append(iss.detail)

    if target_uids is not None:
        selected_uids = list(dict.fromkeys(target_uids))[:max_units]
    else:
        selected_uids = list(issue_types_by_uid.keys())[:max_units]

    usage = TokenUsage()
    if not selected_uids:
        return RepairResult(
            input_path=str(src_path),
            output_path=str(src_path),
            repaired_unit_count=0,
            repaired_uids=[],
            opencc_repaired_count=0,
            ai_repaired_count=0,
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
    all_units = adapter.extract_units()
    units_by_uid = {u.uid: u for u in all_units}

    # 若提供原始外文檔，讀入各 uid 對應的原文字串，供高階模型重譯與覆寫原模型 SQLite 快取
    orig_units_by_uid: dict[str, TranslationUnit] = {}
    if source_file_path:
        orig_p = Path(source_file_path)
        if orig_p.is_file() and orig_p.resolve() != src_path.resolve():
            try:
                orig_adapter = create_adapter(orig_p)
                orig_adapter.load(orig_p)
                orig_units_by_uid = {u.uid: u for u in orig_adapter.extract_units()}
            except Exception:
                orig_units_by_uid = {}

    repaired_map: dict[str, str] = {}
    ai_units: list[TranslationUnit] = []
    local_units: list[TranslationUnit] = []

    for uid in selected_uids:
        u = units_by_uid.get(uid)
        if u is None:
            continue
        itypes = issue_types_by_uid.get(uid, set())
        # 當指定 engine=gemini 且（屬嚴重語意／漏譯／術語違規 OR 呼叫端明確傳入 target_uids）時送交 AI 局部重譯
        needs_ai = bool(itypes & {"untranslated_foreign", "glossary_mismatch"}) or (
            target_uids is not None and cfg.engine == "gemini"
        )
        if needs_ai and cfg.engine == "gemini":
            # 優先以原檔對應 uid 的原文重譯（避免拿前次翻壞的譯文二次失真）
            src_u = orig_units_by_uid.get(uid)
            ai_units.append(src_u if src_u is not None else u)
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

    # 2. 高階 AI 模型局部重譯（帶章節上下文、術語表並覆寫 SQLite 快取）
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
        models_to_overwrite = list(
            dict.fromkeys([cfg.model] + [m for m in (cache_overwrite_models or []) if m])
        )
        try:
            g_fp = active_glossary.fingerprint() if active_glossary else Glossary().fingerprint()
            for batch in batches:
                ctx_notes = (
                    _build_section_context_notes(batch, all_units, issue_details_by_uid)
                    if include_context
                    else None
                )
                batch_res, batch_usage, _ = await translator.translate_batch(
                    batch,
                    glossary=active_glossary,
                    context_notes=ctx_notes,
                )
                usage.add(batch_usage)
                repaired_map.update(batch_res)
                if cache and batch_res:
                    pairs = [(u.text, batch_res[u.uid]) for u in batch if u.uid in batch_res]
                    for m_name in models_to_overwrite:
                        cache.put_many(pairs, m_name, cfg.source_lang, g_fp)
        finally:
            if cache is not None:
                cache.close()

    final_map = {
        uid: localize_taiwan_text(txt, cfg.localization)
        for uid, txt in repaired_map.items()
    }
    adapter.apply_translations(final_map, TranslationMode.ZH_TW, cfg)
    adapter.save(out_path)

    after_report = audit_document(
        out_path,
        glossary=active_glossary,
        mode=cfg.mode,
        quality_threshold=cfg.audit_quality_threshold,
        max_issues=500,
    )
    engine_label = (
        f"hybrid(opencc+{cfg.model})"
        if (local_units and ai_units)
        else (cfg.model if ai_units else f"opencc:{cfg.opencc_profile}")
    )

    return RepairResult(
        input_path=str(src_path),
        output_path=str(out_path),
        repaired_unit_count=len(final_map),
        repaired_uids=list(final_map.keys()),
        opencc_repaired_count=len(local_units),
        ai_repaired_count=len(ai_units),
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
    source_file_path: Path | str | None = None,
    cache_overwrite_models: list[str] | None = None,
    include_context: bool = True,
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
            source_file_path=source_file_path,
            cache_overwrite_models=cache_overwrite_models,
            include_context=include_context,
            max_units=max_units,
            client=client,
        )
    )


async def run_audit_escalation_loop_async(
    translated_path: Path | str,
    *,
    output_path: Path | str | None = None,
    initial_model: str = "gemini-3.5-flash-lite",
    source_file_path: Path | str | None = None,
    config: TranslationConfig | None = None,
    glossary: Glossary | None = None,
    ladder: list[str] | None = None,
    max_unit_escalations: int = 2,
    max_units_per_round: int = 80,
    client: genai.Client | None = None,
) -> EscalationSummary:
    """執行完整的「健檢不通過自動升級模型局部重譯（Audit-Driven Model Escalation Loop）」閉環：

    1. 進行初次全書品質健檢，將問題分流為 `minor`（輕微格式／簡轉繁）與 `severe`（語意／漏譯／術語違規）。
    2. 輕微問題先以離線 OpenCC + 在地化後處理器零成本修復。
    3. 嚴重問題依模型升級階梯（預設 `gemini-3.5-flash-lite -> gemini-4-hydrogen -> gemini-4-neon`）
       逐階升級重譯，帶入 `glossary` 與章節上下文，並覆寫原模型與升級模型的 SQLite 快取。
    4. 嚴格執行安全防護：單一段落最多只允許升級重譯 `max_unit_escalations`（1~2）次，避免亂碼陷入無窮迴圈。
    """
    work_in = Path(translated_path)
    if not work_in.is_file():
        raise FileNotFoundError(f"找不到譯檔：{work_in}")

    cfg = config or TranslationConfig()
    active_glossary = glossary or cfg.custom_glossary
    active_ladder = list(ladder or cfg.escalation_ladder or DEFAULT_ESCALATION_LADDER)
    cap_per_uid = max(1, min(2, int(max_unit_escalations)))
    out_path = Path(output_path) if output_path else work_in

    total_usage = TokenUsage()
    initial_report = audit_document(
        work_in,
        glossary=active_glossary,
        mode=cfg.mode,
        quality_threshold=cfg.audit_quality_threshold,
        max_issues=500,
    )
    current_report = initial_report
    current_file = work_in
    current_model = initial_model

    opencc_repaired_total = 0
    escalated_repaired_uids: set[str] = set()
    escalation_history: list[EscalationStepRecord] = []
    unit_attempts: dict[str, int] = {}
    skipped_max_retry: list[str] = []
    skipped_seen: set[str] = set()

    # 階段一：輕微問題（簡體殘留、大陸慣用語、標點）零成本 OpenCC 快速局部修復
    if current_report.minor_uids:
        opencc_cfg = cfg.model_copy(update={"engine": "opencc"})
        opencc_res = await repair_document_async(
            current_file,
            output_path=out_path,
            config=opencc_cfg,
            glossary=active_glossary,
            target_uids=current_report.minor_uids,
            max_units=max(len(current_report.minor_uids), max_units_per_round),
        )
        opencc_repaired_total += opencc_res.opencc_repaired_count
        current_file = Path(opencc_res.output_path)
        current_report = opencc_res.after_report

    # 階段二：嚴重問題（外文漏譯、違反術語表）依階梯自動升級模型局部重譯
    round_idx = 0
    while current_report.severe_uids and not current_report.passed_threshold:
        next_model = next_escalation_model(current_model, active_ladder)
        if next_model is None:
            break

        # 安全防護：過濾已達單段最大升級重譯次數上限的 UID
        eligible_uids: list[str] = []
        for uid in current_report.severe_uids:
            if unit_attempts.get(uid, 0) >= cap_per_uid:
                if uid not in skipped_seen:
                    skipped_seen.add(uid)
                    skipped_max_retry.append(uid)
                continue
            eligible_uids.append(uid)

        if not eligible_uids:
            break

        eligible_uids = eligible_uids[:max_units_per_round]
        round_idx += 1
        before_score = current_report.quality_score

        tl = "low" if next_model.startswith("gemini-4-") else (cfg.thinking_level or "low")
        esc_cfg = cfg.model_copy(
            update={
                "engine": "gemini",
                "model": next_model,
                "thinking_level": tl,
            }
        )
        rep = await repair_document_async(
            current_file,
            output_path=out_path,
            config=esc_cfg,
            glossary=active_glossary,
            target_uids=eligible_uids,
            source_file_path=source_file_path,
            cache_overwrite_models=[next_model, initial_model, current_model],
            include_context=True,
            max_units=len(eligible_uids),
            client=client,
        )
        total_usage.add(rep.usage)
        for uid in eligible_uids:
            unit_attempts[uid] = unit_attempts.get(uid, 0) + 1
        escalated_repaired_uids.update(rep.repaired_uids)

        escalation_history.append(
            EscalationStepRecord(
                round_index=round_idx,
                from_model=current_model,
                to_model=next_model,
                attempted_uids=eligible_uids,
                repaired_count=rep.repaired_unit_count,
                before_score=before_score,
                after_score=rep.after_score,
                remaining_severe_count=len(rep.after_report.severe_uids),
                usage=rep.usage,
            )
        )
        current_model = next_model
        current_file = Path(rep.output_path)
        current_report = rep.after_report

        # 若升級重譯後又殘留少量輕微標點／簡體問題，順手零成本清理一次
        if current_report.minor_uids:
            opencc_cfg = cfg.model_copy(update={"engine": "opencc"})
            post_opencc = await repair_document_async(
                current_file,
                output_path=out_path,
                config=opencc_cfg,
                glossary=active_glossary,
                target_uids=current_report.minor_uids,
                max_units=max(len(current_report.minor_uids), max_units_per_round),
            )
            opencc_repaired_total += post_opencc.opencc_repaired_count
            current_file = Path(post_opencc.output_path)
            current_report = post_opencc.after_report

    # 若最後仍有尚未達上限、但已達模型階梯頂點的嚴重問題，標記最終狀態
    if current_report.passed_threshold and current_report.issue_count == 0:
        final_status: Literal["passed", "passed_with_warnings", "needs_review"] = "passed"
    elif current_report.passed_threshold:
        final_status = "passed_with_warnings"
    else:
        final_status = "needs_review"

    return EscalationSummary(
        input_path=str(work_in),
        output_path=str(current_file),
        initial_model=initial_model,
        final_model=current_model,
        ladder=active_ladder,
        max_unit_escalations=cap_per_uid,
        initial_score=initial_report.quality_score,
        final_score=current_report.quality_score,
        issues_found=initial_report.issue_count,
        minor_issues_found=initial_report.summary_by_severity.get("minor", 0),
        severe_issues_found=initial_report.summary_by_severity.get("severe", 0),
        opencc_repaired_units=opencc_repaired_total,
        escalated_repaired_units=len(escalated_repaired_uids),
        escalation_history=escalation_history,
        skipped_max_retry_uids=skipped_max_retry,
        remaining_severe_uids=current_report.severe_uids,
        final_status=final_status,
        usage=total_usage,
        final_report=current_report,
    )
