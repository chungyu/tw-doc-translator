"""HTML 與 Markdown 技術文件無損解析與回寫轉接器。

- `HtmlAdapter`：完整保留 `<head>`、CSS、JavaScript、圖片、SVG、內嵌字型、`<pre>/<code>` 程式碼區塊、
  `<nav>` 目錄、所有 `id` 錨點與內部超連結。
- `MarkdownAdapter`：精準保護 YAML Frontmatter、圍欄程式碼區塊（``` / ~~~）、行內程式碼（`...`）、
  LaTeX 數學公式（`$$...$$` / `$...$`）、原始 HTML 標籤、圖片／連結 URL 與註腳參考，
  僅翻譯自然語言敘述、標題、清單、引言、表格儲存格與圖片替代文字，並支援雙語對照輸出。
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

_HTML_BLOCK_TAGS = {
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
_HTML_SKIP_TAGS = {"pre", "code", "script", "style", "svg", "math", "noscript", "textarea"}
_HTML_VOID_INLINE_TAGS = {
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
}
_BILINGUAL_STYLE_CSS = """
.{cls} {{
  margin-top: 0.25em;
  margin-bottom: 0.9em;
  padding-left: 0.7em;
  border-left: 3px solid rgba(99, 102, 241, 0.45);
  line-height: 1.75;
}}
"""


def _local_name(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _has_block_descendant(elem: etree._Element) -> bool:
    for child in elem:
        lname = _local_name(child.tag)
        if lname in _HTML_BLOCK_TAGS or lname in {"ul", "ol", "table", "section", "article", "nav", "aside", "header", "footer", "figure", "dl", "pre"}:
            return True
        if _has_block_descendant(child):
            return True
    return False


def _strip_ids(elem: etree._Element) -> None:
    for node in elem.iter():
        if isinstance(node.tag, str) and "id" in node.attrib:
            del node.attrib["id"]


@dataclass
class _HtmlBinding:
    uid: str
    element: etree._Element
    markup_map: InlineMarkupMap | None = None
    attr_name: str | None = None
    skip_bilingual: bool = False


class HtmlAdapter(DocumentAdapter):
    """HTML / XHTML 文件無損翻譯轉接器。"""

    format = DocumentFormat.HTML

    def __init__(self) -> None:
        self._source_path: Path | None = None
        self._doc: etree._Element | None = None
        self._doctype: str = "<!DOCTYPE html>"
        self._units: list[TranslationUnit] = []
        self._bindings: dict[str, _HtmlBinding] = {}
        self._image_count: int = 0
        self._font_count: int = 0
        self._toc_count: int = 0
        self._link_count: int = 0
        self._metadata: dict[str, Any] = {}

    def load(self, path: Path) -> None:
        self._source_path = path
        self._units.clear()
        self._bindings.clear()
        self._image_count = 0
        self._font_count = 0
        self._toc_count = 0
        self._link_count = 0
        self._metadata = {}

        raw_text = path.read_text(encoding="utf-8", errors="replace")
        doctype_match = re.match(r"\s*(<!DOCTYPE[^>]+>)", raw_text, re.IGNORECASE)
        self._doctype = doctype_match.group(1) if doctype_match else "<!DOCTYPE html>"

        parser = lxml_html.HTMLParser(encoding="utf-8", remove_blank_text=False)
        self._doc = lxml_html.fromstring(raw_text.encode("utf-8"), parser=parser)

        self._font_count = len(re.findall(r"@font-face", raw_text, re.IGNORECASE))
        counter = 0

        # 統計圖片與連結
        for el in self._doc.iter():
            lname = _local_name(el.tag)
            if lname == "img":
                self._image_count += 1
            elif lname == "a" and el.get("href"):
                self._link_count += 1
            elif lname == "title" and el.text and el.text.strip():
                self._metadata["title"] = el.text.strip()
                counter += 1
                uid = f"html:title:{counter}"
                self._units.append(
                    TranslationUnit(
                        uid=uid,
                        text=el.text.strip(),
                        section="head",
                        kind="title",
                        skip_bilingual=True,
                    )
                )
                self._bindings[uid] = _HtmlBinding(uid=uid, element=el, skip_bilingual=True)

        body = self._doc.find(".//body")
        target_root = body if body is not None else self._doc

        def _is_void(el: etree._Element) -> bool:
            return _local_name(el.tag) in _HTML_VOID_INLINE_TAGS

        def _walk(node: etree._Element, in_nav: bool) -> None:
            nonlocal counter
            lname = _local_name(node.tag)
            if lname in _HTML_SKIP_TAGS:
                return
            now_nav = in_nav or (lname == "nav")

            if lname == "img":
                alt = (node.get("alt") or "").strip()
                if alt and is_translatable_text(alt):
                    counter += 1
                    uid = f"html:alt:{counter}"
                    self._units.append(
                        TranslationUnit(
                            uid=uid,
                            text=alt,
                            section="body",
                            kind="alt",
                            skip_bilingual=True,
                        )
                    )
                    self._bindings[uid] = _HtmlBinding(
                        uid=uid, element=node, attr_name="alt", skip_bilingual=True
                    )
                return

            if now_nav and lname == "a" and not _has_block_descendant(node):
                serialized, mmap = serialize_inline_children(node, _is_void)
                if is_translatable_text(serialized):
                    counter += 1
                    self._toc_count += 1
                    uid = f"html:nav:{counter}"
                    self._units.append(
                        TranslationUnit(
                            uid=uid,
                            text=serialized,
                            section="nav",
                            kind="toc",
                            skip_bilingual=True,
                        )
                    )
                    self._bindings[uid] = _HtmlBinding(
                        uid=uid, element=node, markup_map=mmap, skip_bilingual=True
                    )
                return

            if lname in _HTML_BLOCK_TAGS and not _has_block_descendant(node):
                serialized, mmap = serialize_inline_children(node, _is_void)
                if is_translatable_text(serialized):
                    counter += 1
                    kind = "heading" if lname in {"h1", "h2", "h3", "h4", "h5", "h6"} else "body"
                    uid = f"html:{lname}:{counter}"
                    self._units.append(
                        TranslationUnit(
                            uid=uid,
                            text=serialized,
                            section="body",
                            kind="toc" if now_nav else kind,
                            skip_bilingual=now_nav,
                        )
                    )
                    self._bindings[uid] = _HtmlBinding(
                        uid=uid, element=node, markup_map=mmap, skip_bilingual=now_nav
                    )
                for img_el in node.iter():
                    if _local_name(img_el.tag) == "img":
                        alt = (img_el.get("alt") or "").strip()
                        if alt and is_translatable_text(alt):
                            counter += 1
                            uid = f"html:alt:{counter}"
                            self._units.append(
                                TranslationUnit(
                                    uid=uid,
                                    text=alt,
                                    section="body",
                                    kind="alt",
                                    skip_bilingual=True,
                                )
                            )
                            self._bindings[uid] = _HtmlBinding(
                                uid=uid, element=img_el, attr_name="alt", skip_bilingual=True
                            )
                return

            for child in node:
                if isinstance(child.tag, str):
                    _walk(child, now_nav)

        _walk(target_root, in_nav=False)

    def inspect(self) -> DocumentInfo:
        char_count = sum(len(strip_placeholders(u.text)) for u in self._units)
        return DocumentInfo(
            path=str(self._source_path or ""),
            format=self.format,
            unit_count=len(self._units),
            char_count=char_count,
            image_count=self._image_count,
            font_count=self._font_count,
            toc_count=self._toc_count,
            link_count=self._link_count,
            sections=list(dict.fromkeys(u.section for u in self._units)),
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
        if self._doc is None:
            return
        if _local_name(self._doc.tag) == "html":
            self._doc.set("lang", "zh-TW")

        used_bilingual = False
        for uid, binding in self._bindings.items():
            translated = translations.get(uid)
            if translated is None:
                continue
            if binding.attr_name:
                binding.element.set(binding.attr_name, strip_placeholders(translated))
                continue
            if binding.markup_map is None:
                binding.element.text = strip_placeholders(translated)
                continue

            if mode == TranslationMode.BILINGUAL and not binding.skip_bilingual:
                parent = binding.element.getparent()
                if parent is not None:
                    clone = copy.deepcopy(binding.element)
                    apply_translated_markup(clone, translated, binding.markup_map)
                    _strip_ids(clone)
                    cls = (clone.get("class") or "").strip()
                    clone.set("class", f"{cls} {config.bilingual_css_class}".strip())
                    parent.insert(list(parent).index(binding.element) + 1, clone)
                    used_bilingual = True
                    continue

            apply_translated_markup(binding.element, translated, binding.markup_map)

        if used_bilingual:
            head = self._doc.find(".//head")
            if head is not None:
                style_el = etree.SubElement(head, "style")
                style_el.set("data-tw-translator", "1")
                style_el.text = _BILINGUAL_STYLE_CSS.format(cls=config.bilingual_css_class)

    def save(self, output_path: Path) -> None:
        if self._doc is None:
            raise RuntimeError("尚未載入 HTML 文件。")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        body_bytes = lxml_html.tostring(self._doc, encoding="utf-8", method="html")
        output_path.write_text(
            f"{self._doctype}\n{body_bytes.decode('utf-8')}",
            encoding="utf-8",
        )


# ==================== Markdown 無損轉接器 ====================

_MD_HEADING_RE = re.compile(r"^(\s{0,3}#{1,6}\s+)(.+?)(\s*\{#[^}]+\}\s*|\s*#+\s*)?$")
_MD_LIST_RE = re.compile(r"^(\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?)(.+)$")
_MD_QUOTE_RE = re.compile(r"^(\s*(?:>\s*)+)(.+)$")
_MD_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_MD_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_MD_REF_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s+\S+")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")

# 行內不可翻譯語法（行內程式碼、圖片、連結 URL、數學公式、HTML 標籤、註腳參照）
_MD_INLINE_PROTECT_RE = re.compile(
    r"(`+[^`]+`+|!\[[^\]]*\]\([^)]+\)|\[[^\]]+\]\([^)]+\)|\$\$[^$]+\$\$|\$[^$\n]+\$|<[^>]+>|\[\^[^\]]+\])"
)


def _protect_md_inline(text: str) -> tuple[str, dict[str, str]]:
    """將 Markdown 行內語法（URL、行內碼、數學式、HTML 標籤）轉為 `<g>` / `<x/>` 保護。"""
    store: dict[str, str] = {}
    counter = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal counter
        token = match.group(0)
        # 若是一般連結 [文字](url)，用 <g id="N">文字</g> 讓連結文字可翻譯、URL 100% 鎖定！
        link_m = _MD_LINK_RE.fullmatch(token)
        if link_m and is_translatable_text(link_m.group(1)):
            counter += 1
            tid = str(counter)
            store[f"link:{tid}"] = link_m.group(2)
            return f'<g id="{tid}">{link_m.group(1)}</g>'

        # 若是圖片 ![alt](url)，有 alt 文字就用 <g id="N">alt</g> 翻譯 alt、鎖定 url！
        img_m = _MD_IMAGE_RE.fullmatch(token)
        if img_m and is_translatable_text(img_m.group(1)):
            counter += 1
            tid = str(counter)
            store[f"img:{tid}"] = img_m.group(2)
            return f'<g id="{tid}">{img_m.group(1)}</g>'

        # 其餘（行內程式碼、數學公式、HTML 標籤、註腳、無字圖片）以 <x id="N"/> 鎖定
        counter += 1
        tid = str(counter)
        store[f"void:{tid}"] = token
        return f'<x id="{tid}"/>'

    protected = _MD_INLINE_PROTECT_RE.sub(_repl, text)
    return protected, store


def _restore_md_inline(translated: str, store: dict[str, str]) -> str:
    """還原 Markdown 行內佔位符為合法的原始 Markdown 語法。"""
    result = translated
    # 先還原 <g id="N">...</g>（連結與圖片 alt）
    def _restore_g(match: re.Match[str]) -> str:
        tid = match.group(1)
        inner = match.group(2)
        if f"link:{tid}" in store:
            return f"[{inner}]({store[f'link:{tid}']})"
        if f"img:{tid}" in store:
            return f"![{inner}]({store[f'img:{tid}']})"
        return inner

    result = re.sub(r'<g\s+id="(\d+)">(.*?)</g>', _restore_g, result, flags=re.DOTALL)

    # 再還原 <x id="N"/>
    used_voids: set[str] = set()

    def _restore_x(match: re.Match[str]) -> str:
        tid = match.group(1)
        key = f"void:{tid}"
        if key in store:
            used_voids.add(key)
            return store[key]
        return ""

    result = re.sub(r'<x\s+id="(\d+)"\s*/>', _restore_x, result)

    # 容錯：補回遺漏的 void 語法
    for key, val in store.items():
        if key.startswith("void:") and key not in used_voids:
            result = f"{result} {val}".strip()
    return result


@dataclass
class _MdSegment:
    """Markdown 檔案切分後的單一區塊（可翻譯或原樣保留）。"""

    raw: str
    translatable: bool = False
    uid: str = ""
    prefix: str = ""
    suffix: str = ""
    kind: str = "body"
    skip_bilingual: bool = False
    inline_store: dict[str, str] | None = None
    table_cells: list[tuple[str, dict[str, str]]] | None = None


class MarkdownAdapter(DocumentAdapter):
    """Markdown 技術文件無損翻譯轉接器。"""

    format = DocumentFormat.MARKDOWN

    def __init__(self) -> None:
        self._source_path: Path | None = None
        self._segments: list[_MdSegment] = []
        self._units: list[TranslationUnit] = []
        self._output_text: str = ""
        self._image_count: int = 0
        self._toc_count: int = 0
        self._link_count: int = 0
        self._metadata: dict[str, Any] = {}

    def load(self, path: Path) -> None:
        self._source_path = path
        self._segments.clear()
        self._units.clear()
        self._image_count = 0
        self._toc_count = 0
        self._link_count = 0
        self._metadata = {}

        content = path.read_text(encoding="utf-8", errors="replace")
        self._image_count = len(_MD_IMAGE_RE.findall(content))
        self._link_count = len(_MD_LINK_RE.findall(content))

        lines = content.splitlines(keepends=True)
        idx = 0
        total = len(lines)
        unit_seq = 0
        current_section = "root"

        # 1. YAML Frontmatter 原樣保留
        if total >= 2 and lines[0].strip() == "---":
            end_fm = -1
            for j in range(1, total):
                if lines[j].strip() in {"---", "..."}:
                    end_fm = j
                    break
            if end_fm != -1:
                fm_block = "".join(lines[: end_fm + 1])
                self._segments.append(_MdSegment(raw=fm_block, translatable=False))
                idx = end_fm + 1

        in_fence = False
        fence_marker = ""
        in_math_block = False

        while idx < total:
            line = lines[idx]
            stripped = line.strip()

            # 圍欄程式碼區塊（``` 或 ~~~）
            fence_m = _MD_FENCE_RE.match(line)
            if fence_m and not in_math_block:
                marker = fence_m.group(1)[0]
                if not in_fence:
                    in_fence = True
                    fence_marker = marker
                elif marker == fence_marker:
                    in_fence = False
                    fence_marker = ""
                self._segments.append(_MdSegment(raw=line, translatable=False))
                idx += 1
                continue

            if in_fence:
                self._segments.append(_MdSegment(raw=line, translatable=False))
                idx += 1
                continue

            # 區塊數學公式 $$ ... $$
            if stripped.startswith("$$"):
                if stripped == "$$" or not stripped.endswith("$$") or len(stripped) == 2:
                    in_math_block = not in_math_block
                self._segments.append(_MdSegment(raw=line, translatable=False))
                idx += 1
                continue

            if in_math_block:
                self._segments.append(_MdSegment(raw=line, translatable=False))
                idx += 1
                continue

            # 空行、分隔線、參考連結定義、純 HTML 行
            if (
                not stripped
                or _MD_HR_RE.match(line)
                or _MD_REF_DEF_RE.match(line)
                or _MD_TABLE_SEP_RE.match(line)
                or (stripped.startswith("<") and stripped.endswith(">"))
            ):
                self._segments.append(_MdSegment(raw=line, translatable=False))
                idx += 1
                continue

            newline = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
            body_line = line[:-len(newline)] if newline else line

            # 標題行
            h_m = _MD_HEADING_RE.match(body_line)
            if h_m:
                prefix = h_m.group(1)
                core = h_m.group(2)
                suffix = (h_m.group(3) or "") + newline
                protected, store = _protect_md_inline(core)
                if is_translatable_text(protected):
                    unit_seq += 1
                    self._toc_count += 1
                    current_section = strip_placeholders(protected)[:40]
                    if "title" not in self._metadata and prefix.strip() == "#":
                        self._metadata["title"] = strip_placeholders(protected)
                    uid = f"md:h:{unit_seq}"
                    self._units.append(
                        TranslationUnit(
                            uid=uid,
                            text=protected,
                            section=current_section,
                            kind="heading",
                            skip_bilingual=False,
                        )
                    )
                    self._segments.append(
                        _MdSegment(
                            raw=line,
                            translatable=True,
                            uid=uid,
                            prefix=prefix,
                            suffix=suffix,
                            kind="heading",
                            inline_store=store,
                        )
                    )
                else:
                    self._segments.append(_MdSegment(raw=line, translatable=False))
                idx += 1
                continue

            # Markdown 表格資料列（| a | b |）
            if "|" in body_line and (body_line.lstrip().startswith("|") or (idx + 1 < total and _MD_TABLE_SEP_RE.match(lines[idx + 1]))):
                has_outer_pipes = body_line.strip().startswith("|") and body_line.strip().endswith("|")
                raw_cells = body_line.strip().strip("|").split("|") if has_outer_pipes else body_line.split("|")
                cell_entries: list[tuple[str, dict[str, str]]] = []
                any_trans = False
                for cell in raw_cells:
                    c_stripped = cell.strip()
                    protected, store = _protect_md_inline(c_stripped)
                    if is_translatable_text(protected):
                        unit_seq += 1
                        uid = f"md:cell:{unit_seq}"
                        self._units.append(
                            TranslationUnit(
                                uid=uid,
                                text=protected,
                                section=current_section,
                                kind="table_cell",
                                skip_bilingual=True,
                            )
                        )
                        cell_entries.append((uid, store))
                        any_trans = True
                    else:
                        cell_entries.append((f"RAW:{c_stripped}", {}))
                if any_trans:
                    self._segments.append(
                        _MdSegment(
                            raw=line,
                            translatable=True,
                            prefix="|" if has_outer_pipes else "",
                            suffix=("|" if has_outer_pipes else "") + newline,
                            kind="table_cell",
                            skip_bilingual=True,
                            table_cells=cell_entries,
                        )
                    )
                else:
                    self._segments.append(_MdSegment(raw=line, translatable=False))
                idx += 1
                continue

            # 清單項目或引言
            l_m = _MD_LIST_RE.match(body_line)
            q_m = _MD_QUOTE_RE.match(body_line) if not l_m else None
            if l_m or q_m:
                m = l_m or q_m
                assert m is not None
                prefix = m.group(1)
                core = m.group(2)
                protected, store = _protect_md_inline(core)
                if is_translatable_text(protected):
                    unit_seq += 1
                    uid = f"md:item:{unit_seq}"
                    self._units.append(
                        TranslationUnit(
                            uid=uid,
                            text=protected,
                            section=current_section,
                            kind="body",
                            skip_bilingual=False,
                        )
                    )
                    self._segments.append(
                        _MdSegment(
                            raw=line,
                            translatable=True,
                            uid=uid,
                            prefix=prefix,
                            suffix=newline,
                            kind="body",
                            inline_store=store,
                        )
                    )
                else:
                    self._segments.append(_MdSegment(raw=line, translatable=False))
                idx += 1
                continue

            # 一般文字段落（合併連續普通文字行，保留換行結尾）
            para_lines = [body_line]
            last_nl = newline
            idx += 1
            while idx < total:
                nxt = lines[idx]
                ns = nxt.strip()
                if (
                    not ns
                    or _MD_FENCE_RE.match(nxt)
                    or ns.startswith("$$")
                    or _MD_HEADING_RE.match(ns)
                    or _MD_LIST_RE.match(nxt)
                    or _MD_QUOTE_RE.match(nxt)
                    or _MD_HR_RE.match(nxt)
                    or _MD_REF_DEF_RE.match(nxt)
                    or ns.startswith("|")
                    or (ns.startswith("<") and ns.endswith(">"))
                ):
                    break
                nl = "\r\n" if nxt.endswith("\r\n") else ("\n" if nxt.endswith("\n") else "")
                para_lines.append(nxt[:-len(nl)] if nl else nxt)
                last_nl = nl
                idx += 1

            raw_para = "\n".join(para_lines) + last_nl
            joined = " ".join(p.strip() for p in para_lines)
            protected, store = _protect_md_inline(joined)
            if is_translatable_text(protected):
                unit_seq += 1
                uid = f"md:p:{unit_seq}"
                self._units.append(
                    TranslationUnit(
                        uid=uid,
                        text=protected,
                        section=current_section,
                        kind="body",
                        skip_bilingual=False,
                    )
                )
                self._segments.append(
                    _MdSegment(
                        raw=raw_para,
                        translatable=True,
                        uid=uid,
                        prefix="",
                        suffix=last_nl,
                        kind="body",
                        inline_store=store,
                    )
                )
            else:
                self._segments.append(_MdSegment(raw=raw_para, translatable=False))

    def inspect(self) -> DocumentInfo:
        char_count = sum(len(strip_placeholders(u.text)) for u in self._units)
        return DocumentInfo(
            path=str(self._source_path or ""),
            format=self.format,
            unit_count=len(self._units),
            char_count=char_count,
            image_count=self._image_count,
            font_count=0,
            toc_count=self._toc_count,
            link_count=self._link_count,
            sections=list(dict.fromkeys(u.section for u in self._units)),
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
        out_parts: list[str] = []
        for seg in self._segments:
            if not seg.translatable:
                out_parts.append(seg.raw)
                continue

            if seg.table_cells is not None:
                rendered_cells: list[str] = []
                for cell_uid, store in seg.table_cells:
                    if cell_uid.startswith("RAW:"):
                        rendered_cells.append(cell_uid[4:])
                    else:
                        tr = translations.get(cell_uid, "")
                        rendered_cells.append(_restore_md_inline(tr, store))
                line_body = " | ".join(rendered_cells)
                if seg.prefix == "|":
                    out_parts.append(f"| {line_body} {seg.suffix}")
                else:
                    out_parts.append(f"{line_body}{seg.suffix}")
                continue

            tr = translations.get(seg.uid)
            if tr is None:
                out_parts.append(seg.raw)
                continue

            restored = _restore_md_inline(tr, seg.inline_store or {})
            zh_line = f"{seg.prefix}{restored}{seg.suffix}"

            if mode == TranslationMode.BILINGUAL and not seg.skip_bilingual:
                # 雙語模式下保留原文並在下方補上譯文
                orig_raw = seg.raw if seg.raw.endswith("\n") else f"{seg.raw}\n"
                if seg.kind == "heading":
                    # 標題雙語：於標題下方接續譯文（避免破壞標題層級錨點）
                    out_parts.append(f"{orig_raw}\n{zh_line}")
                elif seg.prefix.strip().startswith((">", "-", "*", "+")) or re.match(r"^\s*\d+[.)]", seg.prefix):
                    # 清單與引言保持相同縮排／前綴
                    out_parts.append(f"{orig_raw}{zh_line}")
                else:
                    out_parts.append(f"{orig_raw}\n{zh_line}")
            else:
                out_parts.append(zh_line)

        self._output_text = "".join(out_parts)

    def save(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(self._output_text, encoding="utf-8")
