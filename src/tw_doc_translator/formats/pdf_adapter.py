"""PDF 無損版面翻譯轉接器（基於 PyMuPDF）。

核心特色：
- 使用 `apply_redactions(images=PDF_REDACT_IMAGE_NONE, graphics=PDF_REDACT_LINE_ART_NONE)` 搭配透明遮罩，
  僅移除原文字元而不破壞底色、背景圖片、圖表、表格框線與向量繪圖。
- 透過 `insert_htmlbox` 與自動偵測的系統／Noto 臺灣正體中文字型（Noto Sans/Serif CJK TC），
  將譯文自動換行並微調字級回填至原文字區塊（Bounding Box），避免溢框與缺字豆腐塊。
- 完整翻譯並保留 PDF 書籤目錄（TOC）與所有內部／外部超連結（`LINK_GOTO` / `LINK_URI`）。
- 雙語對照模式支援「原頁與譯頁交錯（interleaved）」與「左右雙欄併頁（side_by_side）」，
  並自動重新對映 TOC 書籤與內部跳頁連結。
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from tw_doc_translator.formats.base import DocumentAdapter, is_translatable_text
from tw_doc_translator.markup import strip_placeholders
from tw_doc_translator.models import (
    DocumentFormat,
    DocumentInfo,
    TranslationConfig,
    TranslationMode,
    TranslationUnit,
)

# 跨平台優先尋找的臺灣正體中文字型路徑清單
_CANDIDATE_SANS_FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansTC-Regular.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msjh.ttc",
]
_CANDIDATE_SERIF_FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSerifTC-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "C:/Windows/Fonts/mingliu.ttc",
]


def _find_font_file(candidates: list[str]) -> Path | None:
    for p in candidates:
        fp = Path(p)
        if fp.is_file():
            return fp
    return None


def _rgb_int_to_hex(color_int: int) -> str:
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return f"#{r:02x}{g:02x}{b:02x}"


def _clean_block_lines(lines: list[dict[str, Any]]) -> str:
    """將單一 PDF 文字區塊內的換行合併為自然段落文字（處理英文行尾連字號）。"""
    line_texts: list[str] = []
    for line in lines:
        spans = line.get("spans", [])
        text = "".join(s.get("text", "") for s in spans).strip()
        if text:
            line_texts.append(text)

    if not line_texts:
        return ""

    merged = line_texts[0]
    for nxt in line_texts[1:]:
        if merged.endswith("-") and len(merged) >= 2 and merged[-2].isalpha() and nxt and nxt[0].islower():
            merged = merged[:-1] + nxt
        else:
            merged = f"{merged} {nxt}"
    return re.sub(r"\s{2,}", " ", merged).strip()


@dataclass
class _PdfBlockBinding:
    uid: str
    page_idx: int
    rect: pymupdf.Rect
    font_size: float
    color_hex: str
    is_bold: bool
    is_serif: bool
    kind: str


class PdfAdapter(DocumentAdapter):
    """PDF 文件版面保留翻譯轉接器。"""

    format = DocumentFormat.PDF

    def __init__(self) -> None:
        self._source_path: Path | None = None
        self._doc: pymupdf.Document | None = None
        self._output_doc: pymupdf.Document | None = None
        self._units: list[TranslationUnit] = []
        self._block_bindings: dict[str, _PdfBlockBinding] = {}
        self._toc_raw: list[list[Any]] = []
        self._toc_uid_map: dict[int, str] = {}
        self._meta_uid_map: dict[str, str] = {}
        self._image_count: int = 0
        self._font_count: int = 0
        self._link_count: int = 0
        self._metadata: dict[str, Any] = {}

    def load(self, path: Path) -> None:
        self._close_docs()
        self._source_path = path
        self._doc = pymupdf.open(str(path))
        self._units.clear()
        self._block_bindings.clear()
        self._toc_uid_map.clear()
        self._meta_uid_map.clear()
        self._image_count = 0
        self._link_count = 0

        # 1. 中繼資料
        raw_meta = self._doc.metadata or {}
        self._metadata = {k: v for k, v in raw_meta.items() if v}
        for field_name in ("title", "subject"):
            val = (raw_meta.get(field_name) or "").strip()
            if val and is_translatable_text(val):
                uid = f"pdf:meta:{field_name}"
                self._meta_uid_map[field_name] = uid
                self._units.append(
                    TranslationUnit(
                        uid=uid,
                        text=val,
                        section="metadata",
                        kind="metadata",
                        skip_bilingual=True,
                    )
                )

        # 2. 書籤目錄（TOC，保留完整 destination 資訊）
        self._toc_raw = self._doc.get_toc(simple=False)
        for idx, item in enumerate(self._toc_raw):
            title = str(item[1]).strip() if len(item) >= 2 else ""
            if title and is_translatable_text(title):
                uid = f"pdf:toc:{idx}"
                self._toc_uid_map[idx] = uid
                self._units.append(
                    TranslationUnit(
                        uid=uid,
                        text=title,
                        section="toc",
                        kind="toc",
                        skip_bilingual=True,
                    )
                )

        # 3. 逐頁解析文字區塊、圖片、字型與連結
        font_names: set[str] = set()
        for page_idx, page in enumerate(self._doc):
            self._image_count += len(page.get_images(full=True))
            self._link_count += len(page.get_links())
            for font_info in page.get_fonts(full=True):
                if len(font_info) >= 4 and font_info[3]:
                    font_names.add(str(font_info[3]))

            text_dict = page.get_text("dict")
            blocks = text_dict.get("blocks", [])
            block_seq = 0
            for block in blocks:
                if block.get("type") != 0:
                    continue
                lines = block.get("lines", [])
                merged_text = _clean_block_lines(lines)
                if not is_translatable_text(merged_text):
                    continue

                # 計算主要字級、顏色、粗體與襯線風格
                sizes: list[tuple[float, int]] = []
                colors: list[tuple[int, int]] = []
                bold_chars = 0
                serif_chars = 0
                total_chars = 0
                for line in lines:
                    for span in line.get("spans", []):
                        stxt = span.get("text", "")
                        n = len(stxt.strip())
                        if n == 0:
                            continue
                        total_chars += n
                        sizes.append((float(span.get("size", 11.0)), n))
                        colors.append((int(span.get("color", 0)), n))
                        flags = int(span.get("flags", 0))
                        fname = str(span.get("font", "")).lower()
                        if (flags & 16) or "bold" in fname:
                            bold_chars += n
                        if (flags & 4) or "serif" in fname or "times" in fname or "georgia" in fname:
                            serif_chars += n

                if total_chars == 0:
                    continue

                dom_size = max(sizes, key=lambda pair: pair[1])[0]
                dom_color = max(colors, key=lambda pair: pair[1])[0]
                is_bold = bold_chars > total_chars * 0.5
                is_serif = serif_chars > total_chars * 0.5

                rect = pymupdf.Rect(block["bbox"])
                if rect.is_empty or rect.width < 4 or rect.height < 4:
                    continue

                block_seq += 1
                kind = "heading" if dom_size >= 14.5 or (is_bold and len(merged_text) <= 80) else "body"
                uid = f"pdf:p{page_idx + 1}:b{block_seq}"
                self._units.append(
                    TranslationUnit(
                        uid=uid,
                        text=merged_text,
                        section=f"page-{page_idx + 1}",
                        kind=kind,
                        skip_bilingual=False,
                    )
                )
                self._block_bindings[uid] = _PdfBlockBinding(
                    uid=uid,
                    page_idx=page_idx,
                    rect=rect,
                    font_size=dom_size,
                    color_hex=_rgb_int_to_hex(dom_color),
                    is_bold=is_bold,
                    is_serif=is_serif,
                    kind=kind,
                )

        self._font_count = len(font_names)

    def inspect(self) -> DocumentInfo:
        char_count = sum(len(strip_placeholders(u.text)) for u in self._units)
        sections = list(dict.fromkeys(u.section for u in self._units))
        return DocumentInfo(
            path=str(self._source_path or ""),
            format=self.format,
            unit_count=len(self._units),
            char_count=char_count,
            image_count=self._image_count,
            font_count=self._font_count,
            toc_count=len(self._toc_raw),
            link_count=self._link_count,
            sections=sections,
            metadata=self._metadata,
        )

    def extract_units(self) -> list[TranslationUnit]:
        return list(self._units)

    def _build_font_css_and_archive(self) -> tuple[str, pymupdf.Archive | None]:
        """設定 insert_htmlbox 使用的臺灣正體中文字型 CSS 與字型封存目錄。"""
        sans_path = _find_font_file(_CANDIDATE_SANS_FONTS)
        serif_path = _find_font_file(_CANDIDATE_SERIF_FONTS)

        dirs: set[str] = set()
        css_parts: list[str] = []

        if sans_path:
            dirs.add(str(sans_path.parent))
            css_parts.append(
                f"@font-face {{ font-family: 'TwSans'; src: url('{sans_path.name}'); }}"
            )
            sans_family = "'TwSans', sans-serif"
        else:
            sans_family = "sans-serif"

        if serif_path:
            dirs.add(str(serif_path.parent))
            css_parts.append(
                f"@font-face {{ font-family: 'TwSerif'; src: url('{serif_path.name}'); }}"
            )
            serif_family = "'TwSerif', serif"
        else:
            serif_family = sans_family

        css_parts.append(
            f".tw-sans {{ font-family: {sans_family}; line-height: 1.32; margin: 0; padding: 0; }}"
        )
        css_parts.append(
            f".tw-serif {{ font-family: {serif_family}; line-height: 1.35; margin: 0; padding: 0; }}"
        )

        archive = pymupdf.Archive(list(dirs)) if dirs else None
        return "\n".join(css_parts), archive

    def _overlay_translations_on_doc(
        self,
        target_doc: pymupdf.Document,
        translations: dict[str, str],
    ) -> None:
        """對指定 PDF 文件執行無損遮罩與臺灣正體中文文字回填。"""
        css_base, archive = self._build_font_css_and_archive()

        # 依頁碼分組待替換區塊
        by_page: dict[int, list[tuple[_PdfBlockBinding, str]]] = {}
        for uid, binding in self._block_bindings.items():
            translated = translations.get(uid)
            if translated is None:
                continue
            by_page.setdefault(binding.page_idx, []).append(
                (binding, strip_placeholders(translated))
            )

        for page_idx, items in by_page.items():
            page = target_doc[page_idx]
            # 1. 以透明遮罩移除原文字，保留所有底圖、圖片、向量線條與表格框線
            for binding, _ in items:
                page.add_redact_annot(binding.rect, fill=False)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
            )

            # 2. 逐區塊將臺灣正體中文以 HTML Box 回填至原 Bounding Box（自動換行與微調縮放）
            for binding, zh_text in items:
                cls = "tw-serif" if binding.is_serif else "tw-sans"
                weight = "bold" if binding.is_bold else "normal"
                font_pt = max(6.5, min(binding.font_size * 0.96, 42.0))
                # 稍微放寬高度 4pt 容錯（不超出頁緣），避免單行標題被過度縮小
                box = pymupdf.Rect(binding.rect)
                box.y1 = min(page.rect.y1 - 2, box.y1 + max(3.0, font_pt * 0.25))
                box.x1 = min(page.rect.x1 - 2, box.x1 + 2.0)

                escaped = html.escape(zh_text).replace("\n", "<br/>")
                snippet = (
                    f'<div class="{cls}" style="font-size:{font_pt:.2f}pt;'
                    f'font-weight:{weight};color:{binding.color_hex};">{escaped}</div>'
                )
                page.insert_htmlbox(
                    box,
                    snippet,
                    css=css_base,
                    archive=archive,
                    scale_low=0.55,
                )

    def _build_translated_toc(
        self,
        translations: dict[str, str],
        page_mapper: Any,
    ) -> list[list[Any]]:
        new_toc: list[list[Any]] = []
        for idx, item in enumerate(self._toc_raw):
            entry = list(item)
            uid = self._toc_uid_map.get(idx)
            if uid and uid in translations:
                entry[1] = strip_placeholders(translations[uid])
            if len(entry) >= 3 and isinstance(entry[2], int) and entry[2] >= 1:
                entry[2] = page_mapper(entry[2])
            if len(entry) >= 4 and isinstance(entry[3], dict):
                dest = dict(entry[3])
                if isinstance(dest.get("page"), int) and dest["page"] >= 0:
                    dest["page"] = page_mapper(dest["page"] + 1) - 1
                entry[3] = dest
            new_toc.append(entry)
        return new_toc

    def apply_translations(
        self,
        translations: dict[str, str],
        mode: TranslationMode,
        config: TranslationConfig,
    ) -> None:
        if self._doc is None or self._source_path is None:
            raise RuntimeError("尚未載入 PDF 文件。")

        # 建立獨立的翻譯工作副本（避免修改原始開啟中的 _doc）
        zh_doc = pymupdf.open(str(self._source_path))
        self._overlay_translations_on_doc(zh_doc, translations)

        # 更新中繼資料
        new_meta = dict(zh_doc.metadata or {})
        for field_name, uid in self._meta_uid_map.items():
            if uid in translations:
                new_meta[field_name] = strip_placeholders(translations[uid])
        zh_doc.set_metadata(new_meta)

        if mode == TranslationMode.ZH_TW:
            if self._toc_raw:
                zh_doc.set_toc(self._build_translated_toc(translations, lambda p: p))
            self._output_doc = zh_doc
            return

        # 雙語對照模式
        if config.pdf_bilingual_layout == "side_by_side":
            out = pymupdf.open()
            out.set_metadata(new_meta)
            page_widths: list[float] = []
            # 第一輪：先建立所有併排頁面，確保後續插入跨頁 LINK_GOTO 連結時目標頁皆已存在
            for idx in range(len(self._doc)):
                orig_page = self._doc[idx]
                zh_page = zh_doc[idx]
                w = orig_page.rect.width
                h = max(orig_page.rect.height, zh_page.rect.height)
                page_widths.append(w)
                spread = out.new_page(width=w * 2, height=h)
                spread.show_pdf_page(pymupdf.Rect(0, 0, w, h), self._doc, idx)
                spread.show_pdf_page(pymupdf.Rect(w, 0, w * 2, h), zh_doc, idx)
            # 第二輪：複製左右兩側的內部與外部連結
            for idx in range(len(self._doc)):
                w = page_widths[idx]
                spread = out[idx]
                for link in self._doc[idx].get_links():
                    spread.insert_link(link)
                for link in zh_doc[idx].get_links():
                    shifted = dict(link)
                    if "from" in shifted:
                        r = pymupdf.Rect(shifted["from"])
                        shifted["from"] = pymupdf.Rect(r.x0 + w, r.y0, r.x1 + w, r.y1)
                    spread.insert_link(shifted)
            if self._toc_raw:
                out.set_toc(self._build_translated_toc(translations, lambda p: p))
            zh_doc.close()
            self._output_doc = out
            return

        # 預設雙語：原頁與譯頁交錯（interleaved），並完整複製與重新對映所有內部跳頁連結與目錄
        out = pymupdf.open()
        out.set_metadata(new_meta)
        page_count = len(self._doc)
        for idx in range(page_count):
            out.insert_pdf(self._doc, from_page=idx, to_page=idx, links=False)
            out.insert_pdf(zh_doc, from_page=idx, to_page=idx, links=False)

        # 所有頁面皆就位後，複製並重新對映每頁的內部 LINK_GOTO 與外部 LINK_URI 連結
        for orig_idx in range(page_count):
            for is_zh_page, src_page in ((False, self._doc[orig_idx]), (True, zh_doc[orig_idx])):
                dst_page = out[orig_idx * 2 + (1 if is_zh_page else 0)]
                for link in src_page.get_links():
                    copied = dict(link)
                    if copied.get("kind") == pymupdf.LINK_GOTO and isinstance(copied.get("page"), int):
                        orig_target = copied["page"]
                        if 0 <= orig_target < page_count:
                            copied["page"] = orig_target * 2 + (1 if is_zh_page else 0)
                    dst_page.insert_link(copied)

        if self._toc_raw:
            # 目錄直接指向對應的臺灣正體中文譯頁（偶數 1-based 頁碼）
            out.set_toc(self._build_translated_toc(translations, lambda p: p * 2))

        zh_doc.close()
        self._output_doc = out

    def save(self, output_path: Path) -> None:
        if self._output_doc is None:
            raise RuntimeError("尚未套用翻譯結果，無法儲存 PDF。")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._output_doc.subset_fonts()
        except Exception:
            pass
        self._output_doc.save(
            str(output_path),
            garbage=3,
            deflate=True,
        )
        self._close_docs()

    def _close_docs(self) -> None:
        if self._output_doc is not None and self._output_doc is not self._doc:
            try:
                self._output_doc.close()
            except Exception:
                pass
            self._output_doc = None
        if self._doc is not None:
            try:
                self._doc.close()
            except Exception:
                pass
            self._doc = None
