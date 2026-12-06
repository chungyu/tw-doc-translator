"""ODT（OpenDocument Text）無損解析與回寫轉接器。

直接操作 ODT ZIP 封裝與 ODF XML（`content.xml`、`styles.xml`、`meta.xml`）：
- 遵循 ODF 規範，將 `mimetype` 保持於 ZIP 首項且不壓縮（`ZIP_STORED`）。
- 完整保留 `Pictures/` 圖片、`Fonts/` 內嵌字型、自動樣式、頁首頁尾、目錄（`text:table-of-content`）、
  書籤（`text:bookmark*`）、註腳（`text:note`）與超連結（`text:a`）。
- 支援翻譯註腳內文（`text:note-body`）與文字方塊（`draw:text-box`），同時在外層段落以 `<x/>` 保護其結構。
"""

from __future__ import annotations

import copy
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lxml import etree

from tw_doc_translator.formats.base import DocumentAdapter, is_translatable_text
from tw_doc_translator.markup import (
    InlineMarkupMap,
    apply_translated_markup,
    serialize_inline_children,
    strip_placeholders,
)
from tw_doc_translator.models import (
    DocumentFormat,
    DocumentInfo,
    TranslationConfig,
    TranslationMode,
    TranslationUnit,
)

_TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
_DRAW_NS = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
_TABLE_NS = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_XLINK_NS = "http://www.w3.org/1999/xlink"

_TEXT_P = f"{{{_TEXT_NS}}}p"
_TEXT_H = f"{{{_TEXT_NS}}}h"
_TEXT_SPAN = f"{{{_TEXT_NS}}}span"
_TEXT_A = f"{{{_TEXT_NS}}}a"
_TEXT_NOTE = f"{{{_TEXT_NS}}}note"
_TEXT_TOC = f"{{{_TEXT_NS}}}table-of-content"
_DRAW_FRAME = f"{{{_DRAW_NS}}}frame"
_TABLE_CELL = f"{{{_TABLE_NS}}}table-cell"

# 可遞迴包裹翻譯文字的 ODF 行內元素
_ODT_INLINE_WRAPPERS = {
    _TEXT_SPAN,
    _TEXT_A,
    f"{{{_TEXT_NS}}}ruby-base",
}

# 不可重複複製到雙語譯文副本的結構性元素（圖片框架、書籤、註腳）
_ODT_STRIP_ON_CLONE = {
    _DRAW_FRAME,
    _TEXT_NOTE,
    f"{{{_TEXT_NS}}}bookmark",
    f"{{{_TEXT_NS}}}bookmark-start",
    f"{{{_TEXT_NS}}}bookmark-end",
}


def _strip_clone_voids(elem: etree._Element) -> None:
    """移除雙語副本中的圖片框架、書籤與註腳節點，避免圖片與錨點重複。"""
    for node in list(elem.iter()):
        if node is elem:
            continue
        if node.tag in _ODT_STRIP_ON_CLONE:
            parent = node.getparent()
            if parent is not None:
                # 保留 tail 文字以免文字遺失
                if node.tail:
                    prev = node.getprevious()
                    if prev is not None:
                        prev.tail = (prev.tail or "") + node.tail
                    else:
                        parent.text = (parent.text or "") + node.tail
                parent.remove(node)


def _has_ancestor_tag(elem: etree._Element, target_tag: str) -> bool:
    cur = elem.getparent()
    while cur is not None:
        if cur.tag == target_tag:
            return True
        cur = cur.getparent()
    return False


@dataclass
class _OdtBinding:
    uid: str
    xml_path: str
    element: etree._Element
    markup_map: InlineMarkupMap | None = None
    skip_bilingual: bool = False


class OdtAdapter(DocumentAdapter):
    """ODT OpenDocument 文件無損翻譯轉接器。"""

    format = DocumentFormat.ODT

    def __init__(self) -> None:
        self._source_path: Path | None = None
        self._entries: dict[str, bytes] = {}
        self._entry_order: list[str] = []
        self._parsed_docs: dict[str, etree._ElementTree] = {}
        self._units: list[TranslationUnit] = []
        self._bindings: dict[str, _OdtBinding] = {}
        self._image_count: int = 0
        self._font_count: int = 0
        self._toc_count: int = 0
        self._link_count: int = 0
        self._metadata: dict[str, Any] = {}

    def load(self, path: Path) -> None:
        self._source_path = path
        self._entries.clear()
        self._entry_order.clear()
        self._parsed_docs.clear()
        self._units.clear()
        self._bindings.clear()
        self._image_count = 0
        self._font_count = 0
        self._toc_count = 0
        self._link_count = 0
        self._metadata = {}

        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                self._entry_order.append(info.filename)
                self._entries[info.filename] = zf.read(info.filename)
                lower = info.filename.lower()
                if lower.startswith("pictures/"):
                    self._image_count += 1
                elif lower.startswith("fonts/"):
                    self._font_count += 1

        self._extract_meta()
        for xml_path in ("content.xml", "styles.xml"):
            if xml_path in self._entries:
                self._extract_odt_xml(xml_path)

    def _parse_xml(self, raw: bytes) -> etree._ElementTree:
        parser = etree.XMLParser(recover=True, remove_blank_text=False, resolve_entities=False)
        return etree.ElementTree(etree.fromstring(raw, parser=parser))

    def _extract_meta(self) -> None:
        if "meta.xml" not in self._entries:
            return
        tree = self._parse_xml(self._entries["meta.xml"])
        self._parsed_docs["meta.xml"] = tree
        idx = 0
        for elem in tree.getroot().iter():
            if elem.tag in {f"{{{_DC_NS}}}title", f"{{{_DC_NS}}}subject", f"{{{_DC_NS}}}description"}:
                if elem.text and elem.text.strip():
                    idx += 1
                    if elem.tag.endswith("title"):
                        self._metadata["title"] = elem.text.strip()
                    uid = f"odt:meta.xml:meta:{idx}"
                    self._units.append(
                        TranslationUnit(
                            uid=uid,
                            text=elem.text.strip(),
                            section="meta.xml",
                            kind="metadata",
                            skip_bilingual=True,
                        )
                    )
                    self._bindings[uid] = _OdtBinding(
                        uid=uid,
                        xml_path="meta.xml",
                        element=elem,
                        skip_bilingual=True,
                    )

    def _extract_odt_xml(self, xml_path: str) -> None:
        tree = self._parse_xml(self._entries[xml_path])
        self._parsed_docs[xml_path] = tree
        root = tree.getroot()

        self._link_count += len(root.findall(f".//{_TEXT_A}"))

        def _is_void(el: etree._Element) -> bool:
            return el.tag not in _ODT_INLINE_WRAPPERS

        # 先收集所有段落與標題；先處理深層（如註腳內文、文字方塊內文）再處理外層段落，
        # 確保外層段落將 <text:note> / <draw:frame> 複製成 void 佔位符時，
        # apply_translations 時按順序先更新內層、或是直接綁定原始節點引用。
        # 注意：若外層先 register_void(deepcopy(note))，後續更新原 note 內文不會同步到外層副本！
        # 因此我們在 apply_translations 裡直接以「先套用內層、再更新外層」或「外層 void 存原節點引用」處理！
        # 為徹底避免 deepcopy 脫鉤，這裡我們依文件順序抽取，並在 apply_translations 時對巢狀段落採由內而外寫回！
        all_blocks: list[etree._Element] = [
            el for el in root.iter() if el.tag in {_TEXT_P, _TEXT_H}
        ]

        idx = 0
        for el in all_blocks:
            serialized, mmap = serialize_inline_children(el, _is_void)
            if not is_translatable_text(serialized):
                continue

            idx += 1
            in_toc = _has_ancestor_tag(el, _TEXT_TOC)
            in_note = _has_ancestor_tag(el, _TEXT_NOTE)
            in_cell = _has_ancestor_tag(el, _TABLE_CELL)
            is_styles = xml_path == "styles.xml"

            if in_toc:
                self._toc_count += 1
                kind = "toc"
                skip_bi = True
            elif is_styles:
                kind = "metadata"
                skip_bi = True
            elif in_note:
                kind = "footnote"
                skip_bi = False
            elif el.tag == _TEXT_H:
                kind = "heading"
                skip_bi = False
            elif in_cell:
                kind = "table_cell"
                skip_bi = False
            else:
                kind = "body"
                skip_bi = False

            uid = f"odt:{xml_path}:b:{idx}"
            self._units.append(
                TranslationUnit(
                    uid=uid,
                    text=serialized,
                    section=xml_path,
                    kind=kind,
                    skip_bilingual=skip_bi,
                )
            )
            self._bindings[uid] = _OdtBinding(
                uid=uid,
                xml_path=xml_path,
                element=el,
                markup_map=mmap,
                skip_bilingual=skip_bi,
            )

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
            toc_count=self._toc_count,
            link_count=self._link_count,
            sections=sections,
            metadata=self._metadata,
        )

    def extract_units(self) -> list[TranslationUnit]:
        return list(self._units)

    def apply_translations(
        self,
        translations: dict[str, str],
        mode: TranslationMode,
        config: TranslationConfig,
    ) -> None:
        # 計算節點深度，由淺到深或由深到淺？
        # 若外層段落包含 <text:note>（其內部也有 <text:p>），在 serialize 時外層 mmap 已保存了原 note 的 deepcopy。
        # 因此我們先處理外層（會還原 note），接著針對尚未斷開的內層處理；或者更穩健：
        # 在寫回外層前，直接讓外層的 void 節點指向「已翻譯的內層」！
        # 做法：按深度「由深到淺」先更新內層 <text:p>，並同步重整外層 mmap 中對應的子樹！
        def _depth(el: etree._Element) -> int:
            d = 0
            cur = el.getparent()
            while cur is not None:
                d += 1
                cur = cur.getparent()
            return d

        def _is_void(el: etree._Element) -> bool:
            return el.tag not in _ODT_INLINE_WRAPPERS

        ordered = sorted(
            self._bindings.values(),
            key=lambda b: _depth(b.element),
            reverse=True,
        )

        for binding in ordered:
            translated = translations.get(binding.uid)
            if translated is None:
                continue

            if binding.markup_map is None:
                binding.element.text = strip_placeholders(translated)
                continue

            elem = binding.element
            # 重新擷取一次最新子樹（確保若內層註腳／文字方塊剛被翻譯，外層 void 節點能取得最新已譯子樹！）
            _, fresh_mmap = serialize_inline_children(elem, _is_void)
            active_mmap = fresh_mmap if set(fresh_mmap.nodes.keys()) == set(binding.markup_map.nodes.keys()) else binding.markup_map

            if mode == TranslationMode.BILINGUAL and not binding.skip_bilingual:
                parent = elem.getparent()
                if parent is not None:
                    clone = copy.deepcopy(elem)
                    apply_translated_markup(clone, translated, active_mmap)
                    _strip_clone_voids(clone)
                    insert_idx = list(parent).index(elem) + 1
                    parent.insert(insert_idx, clone)
                    continue

            apply_translated_markup(elem, translated, active_mmap)

    def save(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        updated_bytes: dict[str, bytes] = {}
        for xml_path, tree in self._parsed_docs.items():
            updated_bytes[xml_path] = etree.tostring(
                tree,
                encoding="utf-8",
                xml_declaration=True,
                pretty_print=False,
            )

        with zipfile.ZipFile(output_path, "w") as zf:
            # ODF 規範要求 mimetype 為第一個無壓縮檔案
            if "mimetype" in self._entries:
                zf.writestr("mimetype", self._entries["mimetype"], compress_type=zipfile.ZIP_STORED)
            else:
                zf.writestr(
                    "mimetype",
                    b"application/vnd.oasis.opendocument.text",
                    compress_type=zipfile.ZIP_STORED,
                )

            for name in self._entry_order:
                if name == "mimetype":
                    continue
                data = updated_bytes.get(name, self._entries[name])
                zf.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)
