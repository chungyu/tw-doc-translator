"""臺灣正體中文無損文件翻譯與自主出版 Agent 套件（基於 Google GenAI SDK >= 3.5.0 與 Interactions API）。"""

from tw_doc_translator.agent import AgentEvent, AgentRunResult, TranslationAgent
from tw_doc_translator.auditor import (
    AuditIssue,
    AuditReport,
    EscalationStepRecord,
    EscalationSummary,
    LanguageDetectionResult,
    RepairResult,
    audit_document,
    detect_document_language,
    next_escalation_model,
    repair_document,
    repair_document_async,
    run_audit_escalation_loop_async,
)
from tw_doc_translator.mcp_server import create_mcp_server
from tw_doc_translator.models import (
    DEFAULT_ESCALATION_LADDER,
    DocumentFormat,
    DocumentInfo,
    Glossary,
    GlossaryEntry,
    LocalizationOptions,
    ProgressEvent,
    TranslationConfig,
    TranslationMode,
    TranslationResult,
)
from tw_doc_translator.pipeline import (
    extract_document_glossary,
    inspect_document,
    translate_document,
)

__all__ = [
    "AgentEvent",
    "AgentRunResult",
    "AuditIssue",
    "AuditReport",
    "DEFAULT_ESCALATION_LADDER",
    "DocumentFormat",
    "DocumentInfo",
    "EscalationStepRecord",
    "EscalationSummary",
    "Glossary",
    "GlossaryEntry",
    "LanguageDetectionResult",
    "LocalizationOptions",
    "ProgressEvent",
    "RepairResult",
    "TranslationAgent",
    "TranslationConfig",
    "TranslationMode",
    "TranslationResult",
    "audit_document",
    "create_mcp_server",
    "detect_document_language",
    "extract_document_glossary",
    "inspect_document",
    "next_escalation_model",
    "repair_document",
    "repair_document_async",
    "run_audit_escalation_loop_async",
    "translate_document",
]

__version__ = "1.1.0"
