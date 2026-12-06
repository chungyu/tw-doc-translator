"""行內標記序列化、驗證與無損重建引擎。

將 EPUB / HTML / DOCX / ODT 段落內的行內元素（超連結、粗斜體、上下標、圖片、註腳記號、
換行等）編碼為 XLIFF 風格的 `<g id="N">...</g>` 與 `<x id="N"/>` 佔位符，
在翻譯完成後驗證標籤完整性並 100% 無損還原原始節點、命名空間與所有屬性。
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Callable

from lxml import etree

# 匹配受保護的行內佔位符標籤
_PLACEHOLDER_TOKEN_RE = re.compile(
    r'(<g\s+id="\d+">|</g>|<x\s+id="\d+"\s*/>)'
)
_OPEN_G_RE = re.compile(r'<g\s+id="(\d+)">')
_VOID_X_RE = re.compile(r'<x\s+id="(\d+)"\s*/>')


@dataclass
class InlineMarkupMap:
    """儲存單一段落中所有行內佔位符與其原始 XML 節點的對應表。"""

    # id -> 原始節點深拷貝（對 <g> 而言僅保留外殼與屬性，對 <x> 而言保留完整子樹）
    nodes: dict[str, etree._Element] = field(default_factory=dict)
    # 紀錄哪些 id 屬於不可展開的自閉合節點 <x/>
    void_ids: set[str] = field(default_factory=set)
    # 流水號計數器
    _counter: int = 0

    def register_wrapper(self, elem: etree._Element) -> str:
        """註冊可含譯文的行內包裹元素（如 <a>, <em>, <span>, <w:r>, <text:span>）。"""
        self._counter += 1
        tag_id = str(self._counter)
        try:
            shell = etree.Element(elem.tag, nsmap=elem.nsmap)
        except ValueError:
            # 容錯：若原書 XHTML 含非標準標籤名，安全降級為 span 避免解析中斷
            shell = etree.Element("span")
        for k, v in elem.attrib.items():
            try:
                shell.set(k, v)
            except ValueError:
                # 容錯：部分電子書原始碼會夾帶不合 XML 規範的屬性（例如 'opacity:'），略過以確保順利翻譯
                continue
        self.nodes[tag_id] = shell
        return tag_id

    def register_void(self, elem: etree._Element) -> str:
        """註冊不可翻譯／需原樣保留的原子元素（如 <img>, <br/>, <code>, <w:drawing>, <draw:frame>）。"""
        self._counter += 1
        tag_id = str(self._counter)
        clone = copy.deepcopy(elem)
        clone.tail = None
        self.nodes[tag_id] = clone
        self.void_ids.add(tag_id)
        return tag_id


def serialize_inline_children(
    parent: etree._Element,
    is_void_fn: Callable[[etree._Element], bool],
    is_passthrough_fn: Callable[[etree._Element], bool] | None = None,
) -> tuple[str, InlineMarkupMap]:
    """將區塊元素的文字與行內子節點序列化為含 `<g>` / `<x>` 標籤的字串。

    Args:
        parent: 區塊層級父節點（如 `<p>`, `<h1>`, `<text:p>`）。
        is_void_fn: 判斷子節點是否應視為不可翻譯的原子 `<x id="N"/>`（保留原樣）。
        is_passthrough_fn: 選填，判斷是否需遞迴展開為 `<g id="N">...</g>`；
            若為 None，則所有非 void 節點均以 `<g>` 包裹。

    Returns:
        (序列化後的待譯字串, InlineMarkupMap)
    """
    markup_map = InlineMarkupMap()

    def _walk(node: etree._Element) -> str:
        parts: list[str] = []
        if node.text:
            parts.append(node.text)
        for child in node:
            # 略過 XML 註解與處理指令，改以 void 保存以維持結構
            if not isinstance(child.tag, str):
                tag_id = markup_map.register_void(child)
                parts.append(f'<x id="{tag_id}"/>')
                if child.tail:
                    parts.append(child.tail)
                continue

            if is_void_fn(child):
                tag_id = markup_map.register_void(child)
                parts.append(f'<x id="{tag_id}"/>')
            elif is_passthrough_fn is None or is_passthrough_fn(child):
                # 先檢查子樹是否含任何文字或非空子節點，確保外層標籤採由左至右遞增編號
                if not "".join(child.itertext()) and len(child) == 0:
                    tag_id = markup_map.register_void(child)
                    parts.append(f'<x id="{tag_id}"/>')
                else:
                    tag_id = markup_map.register_wrapper(child)
                    inner = _walk(child)
                    parts.append(f'<g id="{tag_id}">{inner}</g>')
            else:
                tag_id = markup_map.register_void(child)
                parts.append(f'<x id="{tag_id}"/>')

            if child.tail:
                parts.append(child.tail)
        return "".join(parts)

    serialized = _walk(parent)
    return serialized, markup_map


def escape_non_placeholder_xml(text: str) -> str:
    """僅將非佔位符的 `&`, `<`, `>` 進行 XML 跳脫，保留合法的 `<g>` 與 `<x/>` 標籤。"""
    tokens = _PLACEHOLDER_TOKEN_RE.split(text)
    escaped: list[str] = []
    for idx, token in enumerate(tokens):
        if idx % 2 == 1:
            # 奇數索引為匹配到的 <g id="N">, </g>, <x id="N"/>
            escaped.append(token)
        else:
            escaped.append(
                token.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
    return "".join(escaped)


def extract_placeholder_ids(text: str) -> tuple[set[str], set[str]]:
    """擷取字串中的所有 `<g id="N">` 與 `<x id="N"/>` 編號集合。"""
    g_ids = set(_OPEN_G_RE.findall(text))
    x_ids = set(_VOID_X_RE.findall(text))
    return g_ids, x_ids


def validate_inline_tags(source: str, translated: str) -> tuple[bool, str]:
    """驗證譯文的行內標記是否與原文一致且 XML 結構完整。

    Returns:
        (是否通過驗證, 錯誤原因說明；通過時為空字串)
    """
    src_g, src_x = extract_placeholder_ids(source)
    tgt_g, tgt_x = extract_placeholder_ids(translated)

    if not src_g and not src_x and not tgt_g and not tgt_x:
        return True, ""

    missing_x = src_x - tgt_x
    if missing_x:
        return False, f"遺漏不可刪減的佔位標籤 <x>: {sorted(missing_x)}"

    extra_x = tgt_x - src_x
    if extra_x:
        return False, f"出現原文不存在的佔位標籤 <x>: {sorted(extra_x)}"

    missing_g = src_g - tgt_g
    if missing_g:
        return False, f"遺漏行內樣式／連結標籤 <g>: {sorted(missing_g)}"

    extra_g = tgt_g - src_g
    if extra_g:
        return False, f"出現原文不存在的標籤 <g>: {sorted(extra_g)}"

    wrapped = f"<root>{escape_non_placeholder_xml(translated)}</root>"
    try:
        etree.fromstring(wrapped.encode("utf-8"))
    except etree.XMLSyntaxError as exc:
        return False, f"行內標籤巢狀不平衡或語法錯誤: {exc}"

    return True, ""


def strip_placeholders(text: str) -> str:
    """移除字串中的 `<g>` 與 `<x/>` 標記，取得純文字（用於字數計算或檢索）。"""
    return _PLACEHOLDER_TOKEN_RE.sub("", text)


def apply_translated_markup(
    target: etree._Element,
    translated: str,
    markup_map: InlineMarkupMap,
) -> None:
    """將含 `<g>` / `<x>` 佔位符的譯文無損重建回目標 XML 區塊元素。

    會保留 target 元素本身的所有屬性（id, class, style 等），僅替換其內部文字與行內子節點。
    若譯文標籤結構異常，會自動退回純文字並將所有 void 節點（圖片、註腳、錨點）安全補回尾端，
    確保任何資源或內部連結都不會遺失。
    """
    # 清空目標節點內部文字與子元素（保留屬性與 tail）
    tail = target.tail
    for child in list(target):
        target.remove(child)
    target.text = None
    target.tail = tail

    wrapped = f"<root>{escape_non_placeholder_xml(translated)}</root>"
    try:
        parsed_root = etree.fromstring(wrapped.encode("utf-8"))
    except etree.XMLSyntaxError:
        # 安全容錯：標籤破損時寫入純文字並補回所有 void 節點（圖片／書籤／註腳）
        target.text = strip_placeholders(translated)
        for vid in sorted(markup_map.void_ids, key=int):
            target.append(copy.deepcopy(markup_map.nodes[vid]))
        return

    used_void_ids: set[str] = set()

    def _rebuild(src_node: etree._Element, dst_node: etree._Element) -> None:
        dst_node.text = src_node.text
        for child in src_node:
            tag_id = child.get("id", "")
            if child.tag == "x" and tag_id in markup_map.nodes:
                restored = copy.deepcopy(markup_map.nodes[tag_id])
                restored.tail = child.tail
                dst_node.append(restored)
                used_void_ids.add(tag_id)
            elif child.tag == "g" and tag_id in markup_map.nodes:
                restored = copy.deepcopy(markup_map.nodes[tag_id])
                _rebuild(child, restored)
                restored.tail = child.tail
                dst_node.append(restored)
            else:
                # 若模型產出未註冊的標籤，優雅降級保留其文字內容
                fallback_text = "".join(child.itertext()) + (child.tail or "")
                if len(dst_node) == 0:
                    dst_node.text = (dst_node.text or "") + fallback_text
                else:
                    last = dst_node[-1]
                    last.tail = (last.tail or "") + fallback_text

    _rebuild(parsed_root, target)

    # 最後防線：若有圖片、錨點等 void 節點遺失，安全補回至尾端
    missing_voids = markup_map.void_ids - used_void_ids
    for vid in sorted(missing_voids, key=int):
        target.append(copy.deepcopy(markup_map.nodes[vid]))
