"""DOCX（Microsoft Word OOXML）無損解析與回寫轉接器。

直接解析與操作 OOXML 封裝與 XML 節點：
- 原封不動保留所有圖片（`word/media/*`、`w:drawing`、`w:pict`）、內嵌字型（`word/fonts/*`）、
  樣式表、佈景主題、頁首／頁尾、註腳／尾註、表格、目錄欄位（TOC）與書籤／超連結（`w:hyperlink`）。
- 翻譯前自動合併相同樣式的碎裂 `<w:r>`（消除 Word 常見斷字問題），再以 `<g>` / `<x/>` 進行行內樣式與超連結無損保護。
- 寫回時為譯文補齊東亞字型提示（`w:eastAsia`），確保於 Word / LibreOffice 呈現美觀正體中文。
"""

from __future__ import annotations

import copy
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lxml import etree

from tw_doc_translator.formats.base import DocumentAdapter, is_translatable_text
from tw_doc_translator.markup import (
    InlineMarkupMap,
    escape_non_placeholder_xml,
    strip_placeholders,
)
from tw_doc_translator.models import (
    DocumentFormat,
    DocumentInfo,
    TranslationConfig,
    TranslationMode,
    TranslationUnit,
)

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

_W_P = f"{{{_W_NS}}}p"
_W_PPR = f"{{{_W_NS}}}pPr"
_W_R = f"{{{_W_NS}}}r"
_W_RPR = f"{{{_W_NS}}}rPr"
_W_RFONTS = f"{{{_W_NS}}}rFonts"
_W_T = f"{{{_W_NS}}}t"
_W_HYPERLINK = f"{{{_W_NS}}}hyperlink"
_W_PROOF_ERR = f"{{{_W_NS}}}proofErr"
_W_BOOKMARK_START = f"{{{_W_NS}}}bookmarkStart"
_W_BOOKMARK_END = f"{{{_W_NS}}}bookmarkEnd"
_W_DRAWING = f"{{{_W_NS}}}drawing"
_W_PICT = f"{{{_W_NS}}}pict"
_W_OBJECT = f"{{{_W_NS}}}object"
_W_FLD_CHAR = f"{{{_W_NS}}}fldChar"
_W_INSTR_TEXT = f"{{{_W_NS}}}instrText"
_W_FOOTNOTE_REF = f"{{{_W_NS}}}footnoteReference"
_W_ENDNOTE_REF = f"{{{_W_NS}}}endnoteReference"
_W_PSTYLE = f"{{{_W_NS}}}pStyle"
_W_VAL = f"{{{_W_NS}}}val"
_W_EAST_ASIA = f"{{{_W_NS}}}eastAsia"
_W_TC = f"{{{_W_NS}}}tc"

_NON_TEXT_RUN_CHILDREN = {
    _W_DRAWING,
    _W_PICT,
    _W_OBJECT,
    _W_FLD_CHAR,
    _W_INSTR_TEXT,
    _W_FOOTNOTE_REF,
    _W_ENDNOTE_REF,
    f"{{{_W_NS}}}br",
    f"{{{_W_NS}}}tab",
    f"{{{_W_NS}}}cr",
    f"{{{_W_NS}}}sym",
    f"{{{_W_NS}}}pgNum",
}

_XML_TARGET_RE = re.compile(
    r"^word/(document|header\d+|footer\d+|footnotes|endnotes)\.xml$"
)


def _rpr_signature(run: etree._Element) -> bytes:
    """取得 `<w:rPr>` 的正規化位元組指紋，供合併相同樣式相鄰 run 使用。"""
    rpr = run.find(_W_RPR)
    if rpr is None:
        return b""
    return etree.tostring(rpr, encoding="utf-8")


def _is_pure_text_run(run: etree._Element) -> bool:
    """檢查 `<w:r>` 是否僅包含可翻譯純文字（不含圖片、換行、欄位碼、註腳記號等）。"""
    if run.tag != _W_R:
        return False
    has_text = False
    for child in run:
        if child.tag == _W_RPR:
            continue
        if child.tag == _W_T:
            has_text = True
            continue
        if child.tag in _NON_TEXT_RUN_CHILDREN:
            return False
        return False
    return has_text


def _get_run_text(run: etree._Element) -> str:
    return "".join(t.text or "" for t in run.findall(_W_T))


def _merge_adjacent_runs(container: etree._Element) -> None:
    """在段落或超連結內部合併相鄰且樣式完全相同的純文字 `<w:r>`，避免英文單字被 Word 切碎。"""
    # 移除拼字檢查雜訊節點（不影響任何版面）
    for child in list(container):
        if child.tag == _W_PROOF_ERR:
            container.remove(child)

    children = list(container)
    idx = 0
    while idx < len(children) - 1:
        cur = children[idx]
        nxt = children[idx + 1]
        if (
            _is_pure_text_run(cur)
            and _is_pure_text_run(nxt)
            and _rpr_signature(cur) == _rpr_signature(nxt)
        ):
            combined = _get_run_text(cur) + _get_run_text(nxt)
            # 更新第一個 run 的 w:t 並移除第二個 run
            for t in list(cur.findall(_W_T)):
                cur.remove(t)
            new_t = etree.SubElement(cur, _W_T)
            new_t.set(_XML_SPACE, "preserve")
            new_t.text = combined
            container.remove(nxt)
            children.pop(idx + 1)
            continue
        idx += 1


def _set_run_text(run: etree._Element, text: str, east_asia_font: str = "Noto Sans TC") -> None:
    """將譯文寫入 `<w:r>`，保留原始 `<w:rPr>` 並補齊東亞字型設定。"""
    rpr = run.find(_W_RPR)
    for child in list(run):
        if child.tag != _W_RPR:
            run.remove(child)

    if rpr is None:
        rpr = etree.Element(_W_RPR)
        run.insert(0, rpr)
    rfonts = rpr.find(_W_RFONTS)
    if rfonts is None:
        rfonts = etree.SubElement(rpr, _W_RFONTS)
    if not rfonts.get(_W_EAST_ASIA):
        rfonts.set(_W_EAST_ASIA, east_asia_font)

    t_el = etree.SubElement(run, _W_T)
    t_el.set(_XML_SPACE, "preserve")
    t_el.text = text


def _serialize_docx_paragraph(para: etree._Element) -> tuple[str, InlineMarkupMap, list[etree._Element]]:
    """將 `<w:p>` 序列化為含 `<g>` / `<x/>` 的待譯字串，回傳同時記錄保留在前的 `<w:pPr>`。"""
    _merge_adjacent_runs(para)
    for child in para:
        if child.tag == _W_HYPERLINK:
            _merge_adjacent_runs(child)

    mmap = InlineMarkupMap()
    ppr_nodes: list[etree._Element] = []
    parts: list[str] = []

    def _serialize_children(node: etree._Element) -> str:
        buf: list[str] = []
        for child in node:
            if child.tag == _W_PPR:
                ppr_nodes.append(copy.deepcopy(child))
                continue
            if _is_pure_text_run(child):
                txt = _get_run_text(child)
                if txt == "":
                    vid = mmap.register_void(child)
                    buf.append(f'<x id="{vid}"/>')
                else:
                    gid = mmap.register_wrapper(child)
                    # 保存原始 rPr 於 shell 內部以便重建
                    rpr = child.find(_W_RPR)
                    if rpr is not None:
                        mmap.nodes[gid].append(copy.deepcopy(rpr))
                    buf.append(f'<g id="{gid}">{txt}</g>')
            elif child.tag == _W_HYPERLINK:
                inner = _serialize_children(child)
                if inner:
                    gid = mmap.register_wrapper(child)
                    buf.append(f'<g id="{gid}">{inner}</g>')
                else:
                    vid = mmap.register_void(child)
                    buf.append(f'<x id="{vid}"/>')
            else:
                vid = mmap.register_void(child)
                buf.append(f'<x id="{vid}"/>')
        return "".join(buf)

    parts.append(_serialize_children(para))
    return "".join(parts), mmap, ppr_nodes


def _apply_docx_paragraph(
    para: etree._Element,
    translated: str,
    mmap: InlineMarkupMap,
    ppr_nodes: list[etree._Element],
    strip_media_and_bookmarks: bool = False,
) -> None:
    """將含 `<g>` / `<x/>` 的譯文無損寫回 `<w:p>`。"""
    for child in list(para):
        para.remove(child)
    for ppr in ppr_nodes:
        para.append(copy.deepcopy(ppr))

    wrapped = f"<root>{escape_non_placeholder_xml(translated)}</root>"
    try:
        parsed_root = etree.fromstring(wrapped.encode("utf-8"))
    except etree.XMLSyntaxError:
        run = etree.SubElement(para, _W_R)
        _set_run_text(run, strip_placeholders(translated))
        if not strip_media_and_bookmarks:
            for vid in sorted(mmap.void_ids, key=int):
                para.append(copy.deepcopy(mmap.nodes[vid]))
        return

    used_voids: set[str] = set()

    def _should_skip_void(node: etree._Element) -> bool:
        if not strip_media_and_bookmarks:
            return False
        if node.tag in {_W_BOOKMARK_START, _W_BOOKMARK_END}:
            return True
        if node.find(f".//{_W_DRAWING}") is not None or node.find(f".//{_W_PICT}") is not None:
            return True
        if node.find(f".//{_W_FOOTNOTE_REF}") is not None or node.find(f".//{_W_ENDNOTE_REF}") is not None:
            return True
        return False

    def _emit_plain_run(parent_el: etree._Element, text: str | None) -> None:
        if not text:
            return
        run = etree.SubElement(parent_el, _W_R)
        _set_run_text(run, text)

    def _rebuild(src: etree._Element, dst: etree._Element) -> None:
        if src.text:
            if dst.tag == _W_R:
                _set_run_text(dst, src.text)
            else:
                _emit_plain_run(dst, src.text)
        for child in src:
            tag_id = child.get("id", "")
            if child.tag == "x" and tag_id in mmap.nodes:
                used_voids.add(tag_id)
                orig = copy.deepcopy(mmap.nodes[tag_id])
                if not _should_skip_void(orig):
                    dst.append(orig)
            elif child.tag == "g" and tag_id in mmap.nodes:
                shell = copy.deepcopy(mmap.nodes[tag_id])
                if shell.tag == _W_R:
                    inner_txt = "".join(child.itertext())
                    _set_run_text(shell, inner_txt)
                    dst.append(shell)
                elif shell.tag == _W_HYPERLINK:
                    _rebuild(child, shell)
                    dst.append(shell)
                else:
                    _emit_plain_run(dst, "".join(child.itertext()))
            else:
                _emit_plain_run(dst, "".join(child.itertext()))

            if child.tail:
                _emit_plain_run(dst, child.tail)

    _rebuild(parsed_root, para)

    if not strip_media_and_bookmarks:
        for vid in sorted(mmap.void_ids - used_voids, key=int):
            para.append(copy.deepcopy(mmap.nodes[vid]))


@dataclass
class _DocxBinding:
    uid: str
    xml_path: str
    element: etree._Element
    markup_map: InlineMarkupMap | None = None
    ppr_nodes: list[etree._Element] | None = None
    skip_bilingual: bool = False


class DocxAdapter(DocumentAdapter):
    """DOCX Word 文件無損翻譯轉接器。"""

    format = DocumentFormat.DOCX

    def __init__(self) -> None:
        self._source_path: Path | None = None
        self._entries: dict[str, bytes] = {}
        self._entry_order: list[str] = []
        self._parsed_docs: dict[str, etree._ElementTree] = {}
        self._units: list[TranslationUnit] = []
        self._bindings: dict[str, _DocxBinding] = {}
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
                if lower.startswith("word/media/"):
                    self._image_count += 1
                elif lower.startswith("word/fonts/"):
                    self._font_count += 1

        self._extract_core_props()
        self._extract_word_xmls()

    def _parse_xml(self, raw: bytes) -> etree._ElementTree:
        parser = etree.XMLParser(recover=True, remove_blank_text=False, resolve_entities=False)
        return etree.ElementTree(etree.fromstring(raw, parser=parser))

    def _extract_core_props(self) -> None:
        core_path = "docProps/core.xml"
        if core_path not in self._entries:
            return
        tree = self._parse_xml(self._entries[core_path])
        self._parsed_docs[core_path] = tree
        idx = 0
        for elem in tree.getroot().iter():
            tag = elem.tag
            if tag in {f"{{{_DC_NS}}}title", f"{{{_DC_NS}}}subject", f"{{{_DC_NS}}}description"}:
                if elem.text and elem.text.strip():
                    idx += 1
                    if tag.endswith("title"):
                        self._metadata["title"] = elem.text.strip()
                    uid = f"docx:{core_path}:meta:{idx}"
                    self._units.append(
                        TranslationUnit(
                            uid=uid,
                            text=elem.text.strip(),
                            section=core_path,
                            kind="metadata",
                            skip_bilingual=True,
                        )
                    )
                    self._bindings[uid] = _DocxBinding(
                        uid=uid,
                        xml_path=core_path,
                        element=elem,
                        skip_bilingual=True,
                    )

    def _detect_paragraph_kind(self, para: etree._Element) -> tuple[str, bool]:
        ppr = para.find(_W_PPR)
        style_id = ""
        if ppr is not None:
            pstyle = ppr.find(_W_PSTYLE)
            if pstyle is not None:
                style_id = (pstyle.get(_W_VAL) or "").lower()

        if style_id.startswith("toc"):
            self._toc_count += 1
            return "toc", True
        if style_id.startswith("heading") or style_id in {"title", "subtitle"}:
            return "heading", False

        parent = para.getparent()
        if parent is not None and parent.tag == _W_TC:
            return "table_cell", False

        return "body", False

    def _extract_word_xmls(self) -> None:
        target_paths = [
            name for name in self._entry_order if _XML_TARGET_RE.match(name)
        ]
        # 確保主文件排在最前面
        target_paths.sort(key=lambda p: (0 if p == "word/document.xml" else 1, p))

        for xml_path in target_paths:
            tree = self._parse_xml(self._entries[xml_path])
            self._parsed_docs[xml_path] = tree
            root = tree.getroot()

            # 統計超連結數量
            self._link_count += len(root.findall(f".//{_W_HYPERLINK}"))

            is_header_footer = xml_path.startswith(("word/header", "word/footer"))
            is_note = xml_path in {"word/footnotes.xml", "word/endnotes.xml"}

            p_idx = 0
            for para in root.iter(_W_P):
                # 跳過文字方塊外層重複掃描仍安全，因為每個 w:p 僅包含自己的直接 runs
                serialized, mmap, ppr_nodes = _serialize_docx_paragraph(para)
                if not is_translatable_text(serialized):
                    continue
                p_idx += 1
                kind, skip_bi = self._detect_paragraph_kind(para)
                if is_header_footer:
                    kind = "metadata"
                    skip_bi = True
                elif is_note:
                    kind = "footnote"

                uid = f"docx:{xml_path}:p:{p_idx}"
                self._units.append(
                    TranslationUnit(
                        uid=uid,
                        text=serialized,
                        section=xml_path,
                        kind=kind,
                        skip_bilingual=skip_bi,
                    )
                )
                self._bindings[uid] = _DocxBinding(
                    uid=uid,
                    xml_path=xml_path,
                    element=para,
                    markup_map=mmap,
                    ppr_nodes=ppr_nodes,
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
        for uid, binding in self._bindings.items():
            translated = translations.get(uid)
            if translated is None:
                continue

            if binding.markup_map is None:
                binding.element.text = strip_placeholders(translated)
                continue

            para = binding.element
            ppr_nodes = binding.ppr_nodes or []

            if mode == TranslationMode.BILINGUAL and not binding.skip_bilingual:
                parent = para.getparent()
                if parent is not None:
                    clone = copy.deepcopy(para)
                    _apply_docx_paragraph(
                        clone,
                        translated,
                        binding.markup_map,
                        ppr_nodes,
                        strip_media_and_bookmarks=True,
                    )
                    insert_idx = list(parent).index(para) + 1
                    parent.insert(insert_idx, clone)
                    continue

            _apply_docx_paragraph(
                para,
                translated,
                binding.markup_map,
                ppr_nodes,
                strip_media_and_bookmarks=False,
            )

    def save(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        updated_bytes: dict[str, bytes] = {}
        for xml_path, tree in self._parsed_docs.items():
            updated_bytes[xml_path] = etree.tostring(
                tree,
                encoding="utf-8",
                xml_declaration=True,
                standalone=True,
                pretty_print=False,
            )

        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in self._entry_order:
                data = updated_bytes.get(name, self._entries[name])
                zf.writestr(name, data)
