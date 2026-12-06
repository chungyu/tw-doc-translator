"""EPUB 無損解析與回寫轉接器。

直接操作 EPUB ZIP 封裝與 XML/XHTML 樹：
- 完整原樣保留所有圖片、內嵌字型、CSS 樣式表、SVG、影音、容器描述與 `mimetype` 無壓縮首項。
- 精準翻譯 OPF 中繼資料（書名、簡介並更新語系為 `zh-TW`）、NCX 目錄（`toc.ncx`）、
  EPUB 3 導覽目錄（`nav.xhtml`）以及各章節 XHTML 內文與圖片 `alt` 屬性。
- 透過 `<g>` / `<x/>` 行內標籤編解碼，100% 保留所有內部超連結（`href` / `id`）、註腳與行內樣式。
- 支援「純臺灣正體中文」與「雙語對照（自動去除重複 id 並注入輕量樣式）」模式。
"""

from __future__ import annotations

import copy
import posixpath
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from lxml import etree, html as lxml_html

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

_XHTML_NS = "http://www.w3.org/1999/xhtml"
_CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"
_OPF_NS = "http://www.idpf.org/2007/opf"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_NCX_NS = "http://www.daisy.org/z3986/2005/ncx/"
_EPUB_NS = "http://www.idpf.org/2007/ops"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"

# 葉節點區塊標籤
_BLOCK_TAGS = {
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "td",
    "th",
    "dt",
    "dd",
    "figcaption",
    "caption",
    "blockquote",
    "div",
}
# 不可翻譯區塊（程式碼、樣式、腳本、向量圖與數學公式）
_SKIP_SUBTREE_TAGS = {"pre", "code", "script", "style", "svg", "math", "noscript"}
# 行內不可展開的原子標籤
_INLINE_VOID_TAGS = {
    "img",
    "br",
    "hr",
    "wbr",
    "svg",
    "math",
    "code",
    "kbd",
    "samp",
    "var",
    "script",
    "style",
    "audio",
    "video",
    "iframe",
    "object",
    "embed",
    "input",
    "source",
}

_BILINGUAL_STYLE_CSS = """
.{cls} {{
  margin-top: 0.25em;
  margin-bottom: 0.85em;
  padding-left: 0.65em;
  border-left: 2px solid rgba(120, 120, 120, 0.45);
  line-height: 1.75;
}}
"""


def _local_name(tag: Any) -> str:
    """取得 XML 標籤去除命名空間後的本地名稱（小寫）。"""
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _has_block_descendant(elem: etree._Element) -> bool:
    """檢查元素內部是否包含其他區塊子元素，避免父子重複翻譯。"""
    for child in elem:
        lname = _local_name(child.tag)
        if lname in _BLOCK_TAGS or lname in {"ul", "ol", "table", "section", "article", "nav", "aside", "header", "footer", "figure", "dl", "pre"}:
            return True
        if _has_block_descendant(child):
            return True
    return False


def _strip_duplicate_ids(elem: etree._Element) -> None:
    """移除雙語複製節點及其子樹中的所有 id / name 屬性，避免破壞內部錨點連結唯一性。"""
    for node in elem.iter():
        if not isinstance(node.tag, str):
            continue
        if "id" in node.attrib:
            del node.attrib["id"]
        if "name" in node.attrib and _local_name(node.tag) == "a":
            del node.attrib["name"]


@dataclass
class _EpubBinding:
    """記錄單一翻譯單元對應的 XML 元素與寫回方式。"""

    uid: str
    file_path: str
    element: etree._Element
    kind: str
    markup_map: InlineMarkupMap | None = None
    attr_name: str | None = None
    skip_bilingual: bool = False


class EpubAdapter(DocumentAdapter):
    """EPUB 電子書無損翻譯轉接器。"""

    format = DocumentFormat.EPUB

    def __init__(self) -> None:
        self._source_path: Path | None = None
        self._entries: dict[str, bytes] = {}
        self._entry_order: list[str] = []
        self._parsed_docs: dict[str, etree._ElementTree] = {}
        self._opf_path: str = ""
        self._ncx_paths: list[str] = []
        self._nav_paths: list[str] = []
        self._spine_paths: list[str] = []
        self._units: list[TranslationUnit] = []
        self._bindings: dict[str, _EpubBinding] = {}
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
        self._ncx_paths.clear()
        self._nav_paths.clear()
        self._spine_paths.clear()
        self._image_count = 0
        self._font_count = 0
        self._toc_count = 0
        self._link_count = 0
        self._metadata = {}

        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                self._entry_order.append(info.filename)
                self._entries[info.filename] = zf.read(info.filename)

        self._parse_container_and_opf()
        self._extract_all_units()

    def _parse_xml(self, raw: bytes) -> etree._ElementTree:
        parser = etree.XMLParser(recover=True, remove_blank_text=False, resolve_entities=False)
        root = None
        try:
            root = etree.fromstring(raw, parser=parser)
        except Exception:
            root = None
        if root is None:
            html_parser = lxml_html.HTMLParser(encoding="utf-8", remove_blank_text=False)
            root = lxml_html.fromstring(raw, parser=html_parser)
        return etree.ElementTree(root)

    def _resolve_relative(self, base_file: str, href: str) -> str:
        base_dir = posixpath.dirname(base_file)
        clean_href = href.split("#", 1)[0]
        joined = posixpath.normpath(posixpath.join(base_dir, clean_href)) if base_dir else posixpath.normpath(clean_href)
        candidate = joined.lstrip("/")
        if candidate in self._entries:
            return candidate
        unquoted = unquote(candidate)
        return unquoted if unquoted in self._entries else candidate

    def _parse_container_and_opf(self) -> None:
        container_raw = self._entries.get("META-INF/container.xml")
        if container_raw:
            ctree = self._parse_xml(container_raw)
            rootfile = ctree.getroot().find(f".//{{{_CONTAINER_NS}}}rootfile")
            if rootfile is None:
                rootfile = ctree.getroot().find(".//rootfile")
            if rootfile is not None and rootfile.get("full-path"):
                self._opf_path = rootfile.get("full-path", "").lstrip("/")

        if not self._opf_path:
            for name in self._entry_order:
                if name.lower().endswith(".opf"):
                    self._opf_path = name
                    break

        if not self._opf_path or self._opf_path not in self._entries:
            raise ValueError("無效的 EPUB 檔案：找不到 OPF 封裝描述檔。")

        opf_tree = self._parse_xml(self._entries[self._opf_path])
        self._parsed_docs[self._opf_path] = opf_tree
        opf_root = opf_tree.getroot()

        # 解析 manifest
        manifest_by_id: dict[str, tuple[str, str, str]] = {}
        for item in opf_root.iter():
            if _local_name(item.tag) != "item":
                continue
            item_id = item.get("id", "")
            href = item.get("href", "")
            media_type = (item.get("media-type") or "").lower()
            props = (item.get("properties") or "").lower()
            if not href:
                continue
            full_path = self._resolve_relative(self._opf_path, href)
            manifest_by_id[item_id] = (full_path, media_type, props)

            if media_type.startswith("image/"):
                self._image_count += 1
            elif (
                media_type.startswith("font/")
                or "font" in media_type
                or full_path.lower().endswith((".ttf", ".otf", ".woff", ".woff2"))
            ):
                self._font_count += 1

            if media_type == "application/x-dtbncx+xml" or full_path.lower().endswith(".ncx"):
                if full_path in self._entries and full_path not in self._ncx_paths:
                    self._ncx_paths.append(full_path)

            if "nav" in props.split() and full_path in self._entries:
                if full_path not in self._nav_paths:
                    self._nav_paths.append(full_path)

        # 解析 spine 閱讀順序
        for itemref in opf_root.iter():
            if _local_name(itemref.tag) != "itemref":
                continue
            idref = itemref.get("idref", "")
            if idref in manifest_by_id:
                full_path, media_type, _ = manifest_by_id[idref]
                if full_path in self._entries and (
                    "html" in media_type or full_path.lower().endswith((".xhtml", ".html", ".htm"))
                ):
                    if full_path not in self._spine_paths:
                        self._spine_paths.append(full_path)

        # 補收不在 spine 但屬於 manifest XHTML 的檔案（避免漏譯獨立 nav 或附錄）
        for full_path, media_type, _ in manifest_by_id.values():
            if full_path in self._entries and full_path not in self._spine_paths:
                if media_type == "application/xhtml+xml" and full_path not in self._nav_paths:
                    self._spine_paths.append(full_path)

    def _register_unit(
        self,
        uid: str,
        file_path: str,
        text: str,
        element: etree._Element,
        kind: str,
        markup_map: InlineMarkupMap | None = None,
        attr_name: str | None = None,
        skip_bilingual: bool = False,
    ) -> None:
        if not is_translatable_text(text):
            return
        self._units.append(
            TranslationUnit(
                uid=uid,
                text=text,
                section=file_path,
                kind=kind,
                skip_bilingual=skip_bilingual,
            )
        )
        self._bindings[uid] = _EpubBinding(
            uid=uid,
            file_path=file_path,
            element=element,
            kind=kind,
            markup_map=markup_map,
            attr_name=attr_name,
            skip_bilingual=skip_bilingual,
        )

    def _extract_all_units(self) -> None:
        # 1. OPF metadata (dc:title, dc:description)
        opf_tree = self._parsed_docs[self._opf_path]
        meta_idx = 0
        for elem in opf_tree.getroot().iter():
            lname = _local_name(elem.tag)
            if lname in {"title", "description"} and elem.text and elem.text.strip():
                meta_idx += 1
                if lname == "title" and "title" not in self._metadata:
                    self._metadata["title"] = elem.text.strip()
                self._register_unit(
                    uid=f"epub:{self._opf_path}:meta:{lname}:{meta_idx}",
                    file_path=self._opf_path,
                    text=elem.text.strip(),
                    element=elem,
                    kind="metadata",
                    skip_bilingual=True,
                )
            elif lname == "creator" and elem.text and elem.text.strip():
                self._metadata.setdefault("author", elem.text.strip())

        # 2. NCX 目錄 (toc.ncx)
        for ncx_path in self._ncx_paths:
            tree = self._parse_xml(self._entries[ncx_path])
            self._parsed_docs[ncx_path] = tree
            idx = 0
            for elem in tree.getroot().iter():
                if _local_name(elem.tag) == "text" and elem.text and elem.text.strip():
                    idx += 1
                    self._toc_count += 1
                    self._register_unit(
                        uid=f"epub:{ncx_path}:ncx:{idx}",
                        file_path=ncx_path,
                        text=elem.text.strip(),
                        element=elem,
                        kind="toc",
                        skip_bilingual=True,
                    )

        # 3. EPUB 3 Nav 與所有 Spine XHTML 章節
        xhtml_paths: list[str] = []
        for p in self._nav_paths + self._spine_paths:
            if p not in xhtml_paths:
                xhtml_paths.append(p)

        for xhtml_path in xhtml_paths:
            tree = self._parse_xml(self._entries[xhtml_path])
            self._parsed_docs[xhtml_path] = tree
            is_nav_doc = xhtml_path in self._nav_paths
            self._extract_xhtml_file(xhtml_path, tree.getroot(), is_nav_doc=is_nav_doc)

    def _extract_xhtml_file(
        self,
        file_path: str,
        root: etree._Element,
        is_nav_doc: bool,
    ) -> None:
        counter = 0

        # 統計內部／外部連結數量
        for a_el in root.iter():
            if _local_name(a_el.tag) == "a" and a_el.get("href"):
                self._link_count += 1

        # 翻譯 <head><title>
        for title_el in root.iter():
            if _local_name(title_el.tag) == "title" and title_el.text and title_el.text.strip():
                counter += 1
                self._register_unit(
                    uid=f"epub:{file_path}:title:{counter}",
                    file_path=file_path,
                    text=title_el.text.strip(),
                    element=title_el,
                    kind="title",
                    skip_bilingual=True,
                )
                break

        # 尋找 <body>
        body = None
        for elem in root.iter():
            if _local_name(elem.tag) == "body":
                body = elem
                break
        if body is None:
            return

        def _is_void(el: etree._Element) -> bool:
            return _local_name(el.tag) in _INLINE_VOID_TAGS

        def _walk_body(node: etree._Element, in_nav: bool) -> None:
            nonlocal counter
            lname = _local_name(node.tag)
            if lname in _SKIP_SUBTREE_TAGS:
                return

            now_in_nav = in_nav or (lname == "nav")

            # 抽取圖片 alt 屬性（若為有意義描述文字）
            if lname == "img":
                alt = (node.get("alt") or "").strip()
                if alt and len(alt) >= 2 and is_translatable_text(alt):
                    counter += 1
                    self._register_unit(
                        uid=f"epub:{file_path}:alt:{counter}",
                        file_path=file_path,
                        text=alt,
                        element=node,
                        kind="alt",
                        attr_name="alt",
                        skip_bilingual=True,
                    )
                return

            # 若為 nav 目錄連結，直接抽取每個葉節點 <li> 或 <a> 並標記 toc
            if now_in_nav and lname == "a" and not _has_block_descendant(node):
                serialized, mmap = serialize_inline_children(node, _is_void)
                if is_translatable_text(serialized):
                    counter += 1
                    self._toc_count += 1
                    self._register_unit(
                        uid=f"epub:{file_path}:nav:{counter}",
                        file_path=file_path,
                        text=serialized,
                        element=node,
                        kind="toc",
                        markup_map=mmap,
                        skip_bilingual=True,
                    )
                return

            # 葉區塊節點判斷
            if lname in _BLOCK_TAGS and not _has_block_descendant(node):
                serialized, mmap = serialize_inline_children(node, _is_void)
                if is_translatable_text(serialized):
                    counter += 1
                    kind = (
                        "heading"
                        if lname in {"h1", "h2", "h3", "h4", "h5", "h6"}
                        else ("table_cell" if lname in {"td", "th"} else ("caption" if lname in {"figcaption", "caption"} else "body"))
                    )
                    if is_nav_doc and now_in_nav:
                        self._toc_count += 1
                    self._register_unit(
                        uid=f"epub:{file_path}:{lname}:{counter}",
                        file_path=file_path,
                        text=serialized,
                        element=node,
                        kind="toc" if (is_nav_doc and now_in_nav) else kind,
                        markup_map=mmap,
                        skip_bilingual=(is_nav_doc and now_in_nav),
                    )
                # 區塊內的 <img> alt 也一併檢查
                for img_el in node.iter():
                    if _local_name(img_el.tag) == "img":
                        alt = (img_el.get("alt") or "").strip()
                        if alt and len(alt) >= 2 and is_translatable_text(alt):
                            counter += 1
                            self._register_unit(
                                uid=f"epub:{file_path}:alt:{counter}",
                                file_path=file_path,
                                text=alt,
                                element=img_el,
                                kind="alt",
                                attr_name="alt",
                                skip_bilingual=True,
                            )
                return

            for child in node:
                if isinstance(child.tag, str):
                    _walk_body(child, now_in_nav)

        _walk_body(body, in_nav=False)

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
        # 更新 OPF 語系為 zh-TW
        opf_tree = self._parsed_docs[self._opf_path]
        lang_updated = False
        for elem in opf_tree.getroot().iter():
            if _local_name(elem.tag) == "language":
                elem.text = "zh-TW"
                lang_updated = True
                break
        if not lang_updated:
            for elem in opf_tree.getroot().iter():
                if _local_name(elem.tag) == "metadata":
                    lang_el = etree.SubElement(elem, f"{{{_DC_NS}}}language")
                    lang_el.text = "zh-TW"
                    break

        bilingual_files_used: set[str] = set()

        for uid, binding in self._bindings.items():
            translated = translations.get(uid)
            if translated is None:
                continue

            elem = binding.element

            # 屬性翻譯（如 img alt）
            if binding.attr_name:
                elem.set(binding.attr_name, strip_placeholders(translated))
                continue

            # 純文字元素（OPF metadata、NCX label、HTML title）
            if binding.markup_map is None:
                elem.text = strip_placeholders(translated)
                continue

            # 雙語對照模式：於原區塊後方插入無重複 ID 的譯文區塊
            if mode == TranslationMode.BILINGUAL and not binding.skip_bilingual:
                parent = elem.getparent()
                if parent is not None:
                    clone = copy.deepcopy(elem)
                    apply_translated_markup(clone, translated, binding.markup_map)
                    _strip_duplicate_ids(clone)
                    existing_cls = (clone.get("class") or "").strip()
                    clone.set(
                        "class",
                        f"{existing_cls} {config.bilingual_css_class}".strip(),
                    )
                    insert_idx = list(parent).index(elem) + 1
                    parent.insert(insert_idx, clone)
                    bilingual_files_used.add(binding.file_path)
                    continue

            # 純臺灣正體中文模式（或 skip_bilingual 項目）直接就地無損回寫
            apply_translated_markup(elem, translated, binding.markup_map)

        # 設定 XHTML 語系並於雙語檔案注入輕量樣式
        for file_path, tree in self._parsed_docs.items():
            if file_path == self._opf_path or file_path in self._ncx_paths:
                continue
            root = tree.getroot()
            if _local_name(root.tag) == "html":
                root.set(_XML_LANG, "zh-TW")
                root.set("lang", "zh-TW")

            if file_path in bilingual_files_used:
                head = None
                for child in root:
                    if _local_name(child.tag) == "head":
                        head = child
                        break
                if head is not None:
                    ns_prefix = f"{{{_XHTML_NS}}}" if root.tag.startswith(f"{{{_XHTML_NS}}}") else ""
                    style_el = etree.SubElement(head, f"{ns_prefix}style")
                    style_el.set("type", "text/css")
                    style_el.set("data-tw-translator", "1")
                    style_el.text = _BILINGUAL_STYLE_CSS.format(cls=config.bilingual_css_class)

    def save(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        updated_bytes: dict[str, bytes] = {}
        for file_path, tree in self._parsed_docs.items():
            updated_bytes[file_path] = etree.tostring(
                tree,
                encoding="utf-8",
                xml_declaration=True,
                pretty_print=False,
            )

        with zipfile.ZipFile(output_path, "w") as zf:
            # EPUB 規範要求 mimetype 必須為第一個未壓縮條目
            if "mimetype" in self._entries:
                zf.writestr("mimetype", self._entries["mimetype"], compress_type=zipfile.ZIP_STORED)
            else:
                zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)

            for name in self._entry_order:
                if name == "mimetype":
                    continue
                data = updated_bytes.get(name, self._entries[name])
                zf.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)
