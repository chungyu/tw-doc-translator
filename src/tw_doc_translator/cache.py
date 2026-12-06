"""SQLite 翻譯快取與斷點續傳儲存層。

以 `(原文內容雜湊, 模型名稱, 來源語言, 術語表指紋)` 作為複合快取鍵，
支援長書籍中斷後無縫續傳，避免重複呼叫 API 浪費 Token。
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path

from tw_doc_translator.models import Glossary


class TranslationCache:
    """執行緒安全的 SQLite 翻譯快取管理器。"""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    cache_key TEXT PRIMARY KEY,
                    source_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    source_lang TEXT NOT NULL,
                    glossary_fp TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS glossaries (
                    doc_fingerprint TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    glossary_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    @staticmethod
    def make_key(
        source_text: str,
        model: str,
        source_lang: str,
        glossary_fp: str,
    ) -> tuple[str, str]:
        """計算單一待譯單元的雜湊與複合快取鍵。"""
        source_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
        raw = f"{source_hash}|{model}|{source_lang}|{glossary_fp}"
        cache_key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return cache_key, source_hash

    def get(
        self,
        source_text: str,
        model: str,
        source_lang: str,
        glossary_fp: str,
    ) -> str | None:
        """查詢快取譯文，未命中則回傳 None。"""
        cache_key, _ = self.make_key(source_text, model, source_lang, glossary_fp)
        with self._lock:
            row = self._conn.execute(
                "SELECT translated_text FROM translations WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        return str(row[0]) if row else None

    def put_many(
        self,
        items: list[tuple[str, str]],
        model: str,
        source_lang: str,
        glossary_fp: str,
    ) -> None:
        """批次寫入多筆翻譯快取，減少磁碟交易次數。"""
        if not items:
            return
        now = time.time()
        rows = []
        for source_text, translated_text in items:
            cache_key, source_hash = self.make_key(
                source_text, model, source_lang, glossary_fp
            )
            rows.append(
                (cache_key, source_hash, model, source_lang, glossary_fp, translated_text, now)
            )
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO translations
                    (cache_key, source_hash, model, source_lang, glossary_fp, translated_text, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def get_glossary(self, doc_fingerprint: str, model: str) -> Glossary | None:
        """查詢已快取的文件術語表。"""
        key = f"{doc_fingerprint}|{model}"
        with self._lock:
            row = self._conn.execute(
                "SELECT glossary_json FROM glossaries WHERE doc_fingerprint = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        return Glossary.model_validate_json(row[0])

    def put_glossary(self, doc_fingerprint: str, model: str, glossary: Glossary) -> None:
        """儲存文件術語表至快取。"""
        key = f"{doc_fingerprint}|{model}"
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO glossaries
                    (doc_fingerprint, model, glossary_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, model, glossary.model_dump_json(), time.time()),
            )
            self._conn.commit()

    def count_entries(self) -> int:
        """回傳快取中的翻譯段落總數。"""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM translations").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        """關閉資料庫連線。"""
        with self._lock:
            self._conn.close()
