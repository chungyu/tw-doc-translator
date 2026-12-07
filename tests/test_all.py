"""全模組與六種文件格式無損保留自動化測試套件。"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient
from lxml import etree
from typer.testing import CliRunner

from tw_doc_translator.cache import TranslationCache
from tw_doc_translator.cli import app as cli_app
from tw_doc_translator.localizer import localize_taiwan_text
from tw_doc_translator.markup import (
    apply_translated_markup,
    serialize_inline_children,
    validate_inline_tags,
)
from tw_doc_translator.models import (
    Glossary,
    GlossaryEntry,
    LocalizationOptions,
    TranslationConfig,
    TranslationMode,
)
from tw_doc_translator.pipeline import inspect_document, translate_document
from tw_doc_translator.web.app import app as web_app

# 最小合法 1x1 PNG 圖片位元組
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)
_DUMMY_FONT = b"OTTO\x00\x01\x00\x00FAKE_EMBEDDED_FONT_BYTES"


# ==================== 模擬官方 google-genai Interactions API Client ====================


class FakeAsyncInteractions:
    """模擬 `client.aio.interactions.create`，驗證請求參數並回傳合法結構化譯文。"""

    def __init__(self, fail_once_on_tag: bool = False, fail_once_429: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self._fail_once_on_tag = fail_once_on_tag
        self._fail_once_429 = fail_once_429
        self._call_seq = 0

    @staticmethod
    def _mock_translate_text(text: str) -> str:
        """在完全保留 <g> / <x/> 標籤的前提下，將外文轉為可驗證的臺灣正體中文譯文。"""
        # 保留所有標籤，只翻譯標籤之間的純文字
        tokens = re.split(r'(<g\s+id="\d+">|</g>|<x\s+id="\d+"\s*/>)', text)
        out: list[str] = []
        for idx, tok in enumerate(tokens):
            if idx % 2 == 1:
                out.append(tok)
            elif tok.strip():
                # 刻意夾帶少許大陸用語與英文引號，驗證 localizer 後處理會自動在地化！
                out.append(f"【臺譯】{tok.strip()}")
            else:
                out.append(tok)
        return "".join(out)

    async def create(self, **kwargs: Any) -> Any:
        self._call_seq += 1
        self.calls.append(kwargs)

        if self._fail_once_429:
            self._fail_once_429 = False
            raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded, please retry in 0.1s")

        schema = (kwargs.get("response_format") or {}).get("schema") or {}
        props = schema.get("properties") or {}
        inp = str(kwargs.get("input", ""))

        usage = SimpleNamespace(
            total_input_tokens=120,
            total_output_tokens=90,
            total_tokens=210,
            total_cached_tokens=40 if kwargs.get("previous_interaction_id") else 0,
        )

        # 1. 術語表抽取請求
        if "entries" in props and "book_title" in props:
            payload = {
                "book_title": "測試書籍臺灣正體中文版",
                "style_guide": "流暢自然的臺灣出版風格",
                "entries": [
                    {
                        "source": "Software",
                        "target": "軟體",
                        "category": "term",
                        "notes": "臺灣標準譯名",
                    },
                    {
                        "source": "New Zealand",
                        "target": "紐西蘭",
                        "category": "place",
                        "notes": "",
                    },
                ],
            }
            return SimpleNamespace(
                id=f"inter_{self._call_seq}",
                output_text=json.dumps(payload, ensure_ascii=False),
                usage=usage,
            )

        # 2. 單段行內標籤自動修復請求
        if "translation" in props and "items" not in props:
            m = re.search(r"【原文】\n(.*?)\n\n【待修正譯文】", inp, flags=re.DOTALL)
            src = m.group(1) if m else ""
            payload = {"translation": self._mock_translate_text(src)}
            return SimpleNamespace(
                id=f"inter_{self._call_seq}",
                output_text=json.dumps(payload, ensure_ascii=False),
                usage=usage,
            )

        # 3. 批次翻譯請求
        json_start = inp.find("[")
        items_in = json.loads(inp[json_start:])
        items_out = []
        for item in items_in:
            tr = self._mock_translate_text(item["text"])
            if self._fail_once_on_tag and '<g id="1">' in item["text"]:
                # 刻意破壞一次標籤，驗證自動修復流程
                self._fail_once_on_tag = False
                tr = "這是一段忘記保留標籤的譯文"
            items_out.append({"id": item["id"], "translation": tr})

        return SimpleNamespace(
            id=f"inter_{self._call_seq}",
            output_text=json.dumps({"items": items_out}, ensure_ascii=False),
            usage=usage,
        )


class FakeGenAIClient:
    """相容 `client.aio.interactions.create` 的測試替身。"""

    def __init__(self, fail_once_on_tag: bool = False, fail_once_429: bool = False) -> None:
        self.interactions_impl = FakeAsyncInteractions(
            fail_once_on_tag=fail_once_on_tag,
            fail_once_429=fail_once_429,
        )
        self.aio = SimpleNamespace(interactions=self.interactions_impl)


# ==================== 測試樣本文件產生器 ====================


def _make_sample_epub(path: Path) -> None:
    container_xml = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"""

    opf_xml = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:12345</dc:identifier>
    <dc:title>Deep Software Guide</dc:title>
    <dc:creator>Jane Doe</dc:creator>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
    <item id="css" href="style.css" media-type="text/css"/>
    <item id="img1" href="images/fig1.png" media-type="image/png"/>
    <item id="font1" href="fonts/book.ttf" media-type="font/ttf"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="ch1"/>
    <itemref idref="ch2"/>
  </spine>
</package>"""

    ncx_xml = """<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <docTitle><text>Deep Software Guide</text></docTitle>
  <navMap>
    <navPoint id="np1" playOrder="1">
      <navLabel><text>Chapter 1: Introduction</text></navLabel>
      <content src="ch1.xhtml"/>
    </navPoint>
    <navPoint id="np2" playOrder="2">
      <navLabel><text>Chapter 2: Architecture</text></navLabel>
      <content src="ch2.xhtml#sec2"/>
    </navPoint>
  </navMap>
</ncx>"""

    nav_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en">
<head><title>Table of Contents</title></head>
<body>
  <nav epub:type="toc" id="toc">
    <h1>Contents</h1>
    <ol>
      <li><a href="ch1.xhtml">Chapter 1: Introduction</a></li>
      <li><a href="ch2.xhtml#sec2">Chapter 2: Architecture</a></li>
    </ol>
  </nav>
</body>
</html>"""

    ch1_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">
<head>
  <title>Chapter 1</title>
  <link rel="stylesheet" type="text/css" href="style.css"/>
</head>
<body>
  <h1 id="ch1-title">Chapter 1: Introduction</h1>
  <p id="p1" class="lead">Welcome to <em>modern</em> software design. See <a href="ch2.xhtml#sec2" id="lnk1">Chapter <strong>Two</strong></a> for details <img src="images/fig1.png" alt="Architecture Diagram"/>.</p>
  <pre><code>def keep_untranslated(): return 42</code></pre>
</body>
</html>"""

    ch2_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">
<head><title>Chapter 2</title></head>
<body>
  <h2 id="sec2">System Architecture</h2>
  <p>This section explains the core memory and database design.</p>
</body>
</html>"""

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/toc.ncx", ncx_xml)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml)
        zf.writestr("OEBPS/ch1.xhtml", ch1_xhtml)
        zf.writestr("OEBPS/ch2.xhtml", ch2_xhtml)
        zf.writestr("OEBPS/style.css", "body { font-family: serif; }")
        zf.writestr("OEBPS/images/fig1.png", _TINY_PNG)
        zf.writestr("OEBPS/fonts/book.ttf", _DUMMY_FONT)


def _make_sample_docx(path: Path) -> None:
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:bookmarkStart w:id="0" w:name="sec1"/>
      <w:r><w:t>Software </w:t></w:r>
      <w:r><w:t>Architecture</w:t></w:r>
      <w:bookmarkEnd w:id="0"/>
    </w:p>
    <w:p>
      <w:r><w:t xml:space="preserve">Read </w:t></w:r>
      <w:hyperlink w:anchor="sec1">
        <w:r><w:rPr><w:b/></w:rPr><w:t>Section One</w:t></w:r>
      </w:hyperlink>
      <w:r><w:drawing><w:inline/></w:drawing></w:r>
      <w:r><w:t xml:space="preserve"> for examples.</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Memory Usage</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""

    core_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
                   xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:title>Engineering Handbook</dc:title>
</cp:coreProperties>"""

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
</Types>"""

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("docProps/core.xml", core_xml)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/media/image1.png", _TINY_PNG)
        zf.writestr("word/fonts/custom.odttf", _DUMMY_FONT)


def _make_sample_odt(path: Path) -> None:
    content_xml = """<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
    xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
    xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
    xmlns:xlink="http://www.w3.org/1999/xlink"
    office:version="1.3">
  <office:body>
    <office:text>
      <text:table-of-content text:name="TOC1">
        <text:index-body>
          <text:p>Chapter 1 Overview</text:p>
        </text:index-body>
      </text:table-of-content>
      <text:h text:outline-level="1"><text:bookmark text:name="bm1"/>Chapter 1 Overview</text:h>
      <text:p>See <text:a xlink:href="#bm1"><text:span text:style-name="T1">Introduction</text:span></text:a> with image <draw:frame draw:name="Img1"><draw:image xlink:href="Pictures/pic1.png"/></draw:frame> and note<text:note text:note-class="footnote"><text:note-citation>1</text:note-citation><text:note-body><text:p>Footnote explanation here.</text:p></text:note-body></text:note>.</text:p>
    </office:text>
  </office:body>
</office:document-content>"""

    meta_xml = """<?xml version="1.0" encoding="UTF-8"?>
<office:document-meta
    xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    xmlns:dc="http://purl.org/dc/elements/1.1/">
  <office:meta><dc:title>OpenDocument Guide</dc:title></office:meta>
</office:document-meta>"""

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", b"application/vnd.oasis.opendocument.text", compress_type=zipfile.ZIP_STORED)
        zf.writestr("content.xml", content_xml)
        zf.writestr("meta.xml", meta_xml)
        zf.writestr("Pictures/pic1.png", _TINY_PNG)
        zf.writestr("Fonts/body.ttf", _DUMMY_FONT)


def _make_sample_pdf(path: Path) -> None:
    doc = pymupdf.open()
    doc.set_metadata({"title": "Sample Research Paper", "subject": "Systems"})

    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 80), "Chapter 1: Distributed Systems", fontsize=18)
    p1.insert_textbox(
        pymupdf.Rect(72, 110, 500, 180),
        "Modern software systems rely on reliable memory caches and fast networks.",
        fontsize=11,
    )
    # 內嵌圖片與向量框線
    p1.insert_image(pymupdf.Rect(72, 200, 172, 300), stream=_TINY_PNG)
    p1.draw_rect(pymupdf.Rect(70, 198, 174, 302), color=(0.2, 0.4, 0.8), width=1.5)

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 80), "Chapter 2: Conclusion", fontsize=18)
    p2.insert_textbox(
        pymupdf.Rect(72, 110, 500, 180),
        "Thank you for reading this technical guide.",
        fontsize=11,
    )

    # 兩頁均建立後再透過 doc[0] 插入內部跳頁連結（跳至第 2 頁）與外部連結
    doc[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(72, 320, 220, 340), "page": 1})
    doc[0].insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(72, 350, 220, 370), "uri": "https://example.com"})

    doc.set_toc([[1, "Chapter 1: Distributed Systems", 1], [1, "Chapter 2: Conclusion", 2]])
    doc.save(str(path))
    doc.close()


# ==================== 核心元件單元測試 ====================


def test_inline_markup_roundtrip_and_validation() -> None:
    xml_src = '<p id="p1" class="lead">See <a href="ch2.xhtml#s1" class="lnk">Chapter <em>Two</em></a> <img src="a.png" alt="fig"/> end.</p>'
    elem = etree.fromstring(xml_src)

    serialized, mmap = serialize_inline_children(elem, lambda e: e.tag == "img")
    assert serialized == 'See <g id="1">Chapter <g id="2">Two</g></g> <x id="3"/> end.'

    ok, err = validate_inline_tags(
        serialized,
        '請參閱 <g id="1">第 <g id="2">二</g> 章</g> <x id="3"/> 結束。',
    )
    assert ok and err == ""

    bad_ok, bad_err = validate_inline_tags(serialized, '請參閱 <g id="1">第二章</g>')
    assert not bad_ok
    assert "遺漏" in bad_err

    apply_translated_markup(
        elem,
        '請參閱 <g id="1">第 <g id="2">二</g> 章</g> <x id="3"/> 結束。',
        mmap,
    )
    assert elem.get("id") == "p1"
    assert elem.get("class") == "lead"
    a_el = elem.find("a")
    assert a_el is not None and a_el.get("href") == "ch2.xhtml#s1"
    em_el = a_el.find("em")
    assert em_el is not None and em_el.text == "二"
    img_el = elem.find("img")
    assert img_el is not None and img_el.get("src") == "a.png"


def test_taiwan_localizer_preserves_tags_and_urls() -> None:
    raw = (
        '使用“軟件”與“數據庫”在Gemini 4運行，<g id="1">查看內存與算法</g> '
        '詳見 https://example.com/memory?default=1 與 `default_memory` <x id="2"/>，完成!'
    )
    out = localize_taiwan_text(raw, LocalizationOptions())
    assert "「軟體」" in out
    assert "「資料庫」" in out
    assert "在 Gemini 4 運行" in out
    assert '<g id="1">查看記憶體與演算法</g>' in out
    assert "https://example.com/memory?default=1" in out
    assert "`default_memory`" in out
    assert '<x id="2"/>' in out
    assert "完成！" in out


def test_sqlite_cache_and_resume(tmp_path: Path) -> None:
    cache = TranslationCache(tmp_path / "cache.sqlite3")
    g1 = Glossary(entries=[GlossaryEntry(source="Memory", target="記憶體")])
    g2 = Glossary(entries=[GlossaryEntry(source="Memory", target="主記憶體")])

    cache.put_many([("Hello world", "哈囉世界")], "gemini-4-hydrogen", "auto", g1.fingerprint())
    assert cache.get("Hello world", "gemini-4-hydrogen", "auto", g1.fingerprint()) == "哈囉世界"
    # 術語表變更後快取鍵隨之區隔
    assert cache.get("Hello world", "gemini-4-hydrogen", "auto", g2.fingerprint()) is None

    cache.put_glossary("doc123", "gemini-4-hydrogen", g1)
    loaded_g = cache.get_glossary("doc123", "gemini-4-hydrogen")
    assert loaded_g is not None and loaded_g.entries[0].target == "記憶體"
    cache.close()


# ==================== Interactions API 進階行為測試 ====================


def test_interactions_api_tag_repair_retry_context_chain_and_resume(tmp_path: Path) -> None:
    md_path = tmp_path / "note.md"
    md_path.write_text(
        "# Title\n\nSee [Guide](https://example.com/doc) for details.\n\nSecond paragraph here.\n",
        encoding="utf-8",
    )
    cache_db = str(tmp_path / "resume.sqlite3")
    fake_client = FakeGenAIClient(fail_once_on_tag=True, fail_once_429=True)
    cfg = TranslationConfig(
        model="gemini-4-hydrogen",
        mode=TranslationMode.ZH_TW,
        auto_glossary=True,
        chain_context=True,
        batch_max_units=1,
        cache_path=cache_db,
        use_cache=True,
    )

    out_path = tmp_path / "note_zh-TW.md"
    res1 = translate_document(md_path, out_path, config=cfg, client=fake_client)
    assert res1.total_units == 3
    assert res1.cached_units == 0
    assert res1.usage.total_tokens > 0
    # 驗證鏈結 URL 經過自動標籤修復後完整保留
    out_text = out_path.read_text(encoding="utf-8")
    assert "(https://example.com/doc)" in out_text
    assert "【臺譯】" in out_text
    # 驗證 Interactions API 真的有傳遞 store=True 與 previous_interaction_id
    batch_calls = [c for c in fake_client.interactions_impl.calls if c.get("store") is True]
    assert len(batch_calls) >= 2
    assert any("previous_interaction_id" in c for c in batch_calls)

    # 第二次執行相同文件應 100% 命中 SQLite 快取（斷點續傳），完全不額外呼叫 API！
    prev_call_count = len(fake_client.interactions_impl.calls)
    res2 = translate_document(md_path, tmp_path / "note_resumed.md", config=cfg, client=fake_client)
    assert res2.cached_units == res1.total_units
    assert res2.translated_units == 0
    assert len(fake_client.interactions_impl.calls) == prev_call_count


# ==================== 六種文件格式端對端無損保留測試 ====================


@pytest.mark.parametrize("mode", [TranslationMode.ZH_TW, TranslationMode.BILINGUAL])
def test_epub_lossless_translation(tmp_path: Path, mode: TranslationMode) -> None:
    src = tmp_path / "book.epub"
    _make_sample_epub(src)
    out = tmp_path / f"book_{mode.value}.epub"

    info = inspect_document(src)
    assert info.image_count == 1
    assert info.font_count == 1
    assert info.toc_count >= 4
    assert info.link_count >= 3

    cfg = TranslationConfig(mode=mode, use_cache=False)
    res = translate_document(src, out, config=cfg, client=FakeGenAIClient())
    assert res.total_units > 0
    assert out.is_file()

    with zipfile.ZipFile(out, "r") as zf:
        infos = zf.infolist()
        # EPUB 規範：mimetype 必須為首項且未壓縮
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        # 圖片、字型、CSS 100% 位元組無損保留
        assert zf.read("OEBPS/images/fig1.png") == _TINY_PNG
        assert zf.read("OEBPS/fonts/book.ttf") == _DUMMY_FONT
        assert zf.read("OEBPS/style.css") == b"body { font-family: serif; }"

        # OPF 語系更新為 zh-TW，書名已譯
        opf_str = zf.read("OEBPS/content.opf").decode("utf-8")
        assert "<dc:language>zh-TW</dc:language>" in opf_str
        assert "【臺譯】" in opf_str

        # NCX 與 Nav 目錄已譯且連結不變
        ncx_str = zf.read("OEBPS/toc.ncx").decode("utf-8")
        assert 'src="ch2.xhtml#sec2"' in ncx_str
        assert "【臺譯】" in ncx_str

        nav_str = zf.read("OEBPS/nav.xhtml").decode("utf-8")
        assert 'href="ch2.xhtml#sec2"' in nav_str
        assert "【臺譯】" in nav_str

        # 章節內部超連結、圖片 alt、程式碼保留與雙語 ID 唯一性檢查
        ch1_tree = etree.fromstring(zf.read("OEBPS/ch1.xhtml"))
        ch1_str = etree.tostring(ch1_tree, encoding="unicode")
        assert 'href="ch2.xhtml#sec2"' in ch1_str
        assert "def keep_untranslated(): return 42" in ch1_str
        assert "tw-trans-bilingual" in ch1_str if mode == TranslationMode.BILINGUAL else True

        # 檢查所有 id 屬性均保持唯一（雙語模式不重複 id）
        ids = [el.get("id") for el in ch1_tree.iter() if el.get("id")]
        assert len(ids) == len(set(ids))


@pytest.mark.parametrize("mode", [TranslationMode.ZH_TW, TranslationMode.BILINGUAL])
def test_docx_lossless_translation(tmp_path: Path, mode: TranslationMode) -> None:
    src = tmp_path / "report.docx"
    _make_sample_docx(src)
    out = tmp_path / f"report_{mode.value}.docx"

    info = inspect_document(src)
    assert info.image_count == 1
    assert info.font_count == 1
    assert info.link_count == 1

    translate_document(src, out, config=TranslationConfig(mode=mode, use_cache=False), client=FakeGenAIClient())

    with zipfile.ZipFile(out, "r") as zf:
        assert zf.read("word/media/image1.png") == _TINY_PNG
        assert zf.read("word/fonts/custom.odttf") == _DUMMY_FONT
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        assert "【臺譯】" in doc_xml
        assert 'w:anchor="sec1"' in doc_xml
        assert "<w:drawing>" in doc_xml
        assert 'w:eastAsia="Noto Sans TC"' in doc_xml
        if mode == TranslationMode.BILINGUAL:
            # 原文與譯文均並存，且圖片只出現一次不重複
            assert "Software Architecture" in doc_xml
            assert doc_xml.count("<w:drawing>") == 1


@pytest.mark.parametrize("mode", [TranslationMode.ZH_TW, TranslationMode.BILINGUAL])
def test_odt_lossless_translation(tmp_path: Path, mode: TranslationMode) -> None:
    src = tmp_path / "manual.odt"
    _make_sample_odt(src)
    out = tmp_path / f"manual_{mode.value}.odt"

    info = inspect_document(src)
    assert info.image_count == 1
    assert info.font_count == 1
    assert info.toc_count >= 1
    assert info.link_count >= 1

    translate_document(src, out, config=TranslationConfig(mode=mode, use_cache=False), client=FakeGenAIClient())

    with zipfile.ZipFile(out, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert zf.read("Pictures/pic1.png") == _TINY_PNG
        assert zf.read("Fonts/body.ttf") == _DUMMY_FONT
        content_xml = zf.read("content.xml").decode("utf-8")
        assert 'xlink:href="#bm1"' in content_xml
        assert 'xlink:href="Pictures/pic1.png"' in content_xml
        assert "【臺譯】Footnote explanation here." in content_xml
        if mode == TranslationMode.BILINGUAL:
            assert "Chapter 1 Overview" in content_xml
            assert content_xml.count('draw:name="Img1"') == 1


@pytest.mark.parametrize(
    ("mode", "layout", "expected_pages"),
    [
        (TranslationMode.ZH_TW, "interleaved", 2),
        (TranslationMode.BILINGUAL, "interleaved", 4),
        (TranslationMode.BILINGUAL, "side_by_side", 2),
    ],
)
def test_pdf_lossless_translation(
    tmp_path: Path,
    mode: TranslationMode,
    layout: str,
    expected_pages: int,
) -> None:
    src = tmp_path / "paper.pdf"
    _make_sample_pdf(src)
    out = tmp_path / f"paper_{mode.value}_{layout}.pdf"

    info = inspect_document(src)
    assert info.image_count >= 1
    assert info.toc_count == 2
    assert info.link_count == 2

    cfg = TranslationConfig(
        mode=mode,
        pdf_bilingual_layout=layout,  # type: ignore[arg-type]
        use_cache=False,
    )
    translate_document(src, out, config=cfg, client=FakeGenAIClient())

    doc = pymupdf.open(str(out))
    try:
        assert len(doc) == expected_pages
        toc = doc.get_toc()
        assert len(toc) == 2
        assert "【臺譯】" in toc[0][1]

        # 驗證譯頁保留圖片、連結與臺灣正體中文文字
        zh_page_idx = 1 if (mode == TranslationMode.BILINGUAL and layout == "interleaved") else 0
        zh_page = doc[zh_page_idx]
        assert len(zh_page.get_images(full=True)) >= 1
        links = zh_page.get_links()
        goto_links = [lk for lk in links if lk.get("kind") == pymupdf.LINK_GOTO]
        assert len(goto_links) >= 1
        if mode == TranslationMode.BILINGUAL and layout == "interleaved":
            # 第 1 頁譯頁（索引 1）的內部連結應準確跳往第 2 頁譯頁（索引 3）
            assert goto_links[0]["page"] == 3
        assert any(lk.get("uri") == "https://example.com" for lk in links)
        page_text = zh_page.get_text("text")
        assert "臺譯" in page_text
    finally:
        doc.close()


@pytest.mark.parametrize("mode", [TranslationMode.ZH_TW, TranslationMode.BILINGUAL])
def test_html_and_markdown_lossless_translation(tmp_path: Path, mode: TranslationMode) -> None:
    # HTML 測試
    html_src = tmp_path / "doc.html"
    html_src.write_text(
        """<!DOCTYPE html>
<html lang="en">
<head><title>Tech Docs</title><style>@font-face { font-family: Custom; }</style></head>
<body>
  <nav><a href="#sec1">Overview</a></nav>
  <h1 id="sec1">Overview</h1>
  <p id="p1">Read <a href="#sec1">this <em>link</em></a> <img src="x.png" alt="Sample Figure"/>.</p>
  <pre><code>const x = "do_not_translate";</code></pre>
</body>
</html>""",
        encoding="utf-8",
    )
    html_out = tmp_path / f"doc_{mode.value}.html"
    translate_document(html_src, html_out, config=TranslationConfig(mode=mode, use_cache=False), client=FakeGenAIClient())
    h_res = html_out.read_text(encoding="utf-8")
    assert 'lang="zh-TW"' in h_res
    assert 'href="#sec1"' in h_res
    assert 'const x = "do_not_translate";' in h_res
    assert "【臺譯】" in h_res

    # Markdown 測試
    md_src = tmp_path / "guide.md"
    md_src.write_text(
        """---
title: Original Frontmatter
---

# Quick Start {#quick-start}

Install `google-genai` and read [official docs](https://aistudio.google.com) ![Diagram](fig.png).

```python
print("keep code untouched")
```

| Term | Meaning |
| --- | --- |
| Cache | Fast storage |
""",
        encoding="utf-8",
    )
    md_out = tmp_path / f"guide_{mode.value}.md"
    translate_document(md_src, md_out, config=TranslationConfig(mode=mode, use_cache=False), client=FakeGenAIClient())
    m_res = md_out.read_text(encoding="utf-8")
    assert "title: Original Frontmatter" in m_res
    assert "{#quick-start}" in m_res
    assert "`google-genai`" in m_res
    assert "(https://aistudio.google.com)" in m_res
    assert "(fig.png)" in m_res
    assert 'print("keep code untouched")' in m_res
    assert "【臺譯】" in m_res


# ==================== CLI 與 Web UI 整合測試 ====================


def test_cli_inspect_and_web_api(tmp_path: Path) -> None:
    epub_path = tmp_path / "cli_book.epub"
    _make_sample_epub(epub_path)

    # CLI inspect 指令測試
    runner = CliRunner()
    res = runner.invoke(cli_app, ["inspect", str(epub_path)])
    assert res.exit_code == 0
    assert "EPUB" in res.output

    # FastAPI Web UI 測試
    client = TestClient(web_app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "臺灣正體中文無損文件翻譯引擎" in r_home.text

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg_data = r_cfg.json()
    assert cfg_data["default_model"] == "gemini-4-hydrogen"
    assert ".odt" in cfg_data["supported_extensions"]

    with epub_path.open("rb") as f:
        r_insp = client.post(
            "/api/inspect",
            files={"file": ("cli_book.epub", f, "application/epub+zip")},
        )
    assert r_insp.status_code == 200
    insp_data = r_insp.json()
    assert insp_data["format"] == "epub"
    assert insp_data["image_count"] == 1
    assert insp_data["font_count"] == 1


def test_web_ui_full_job_sse_and_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """驗證 Web UI 建立任務 → SSE 進度串流 → 譯檔與術語表下載完整流程。"""
    import tw_doc_translator.web.app as web_mod
    from tw_doc_translator import pipeline as pipe_mod

    monkeypatch.setattr(web_mod, "JOBS_ROOT", tmp_path / "jobs")
    monkeypatch.setattr(web_mod, "CACHE_DB_PATH", tmp_path / "web_cache.sqlite3")

    orig_translate_async = pipe_mod.translate_document_async

    async def _patched_translate_async(*args: Any, **kwargs: Any) -> Any:
        kwargs["client"] = FakeGenAIClient()
        return await orig_translate_async(*args, **kwargs)

    monkeypatch.setattr(web_mod, "translate_document_async", _patched_translate_async)

    md_path = tmp_path / "demo.md"
    md_path.write_text("# Hello World\n\nThis is a software guide.\n", encoding="utf-8")

    client = TestClient(web_app)
    with md_path.open("rb") as f:
        r_job = client.post(
            "/api/jobs",
            files={"file": ("demo.md", f, "text/markdown")},
            data={
                "mode": "bilingual",
                "model": "gemini-4-hydrogen",
                "api_key": "fake-test-key",
                "auto_glossary": "true",
            },
        )
    assert r_job.status_code == 200
    job_id = r_job.json()["job_id"]

    # 讀取 SSE 事件流直到結束
    events_resp = client.get(f"/api/jobs/{job_id}/events")
    assert events_resp.status_code == 200
    assert '"type": "result"' in events_resp.text

    status_resp = client.get(f"/api/jobs/{job_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "completed"

    dl_doc = client.get(f"/api/jobs/{job_id}/download")
    assert dl_doc.status_code == 200
    assert "【臺譯】" in dl_doc.text
    assert "Hello World" in dl_doc.text

    dl_glossary = client.get(f"/api/jobs/{job_id}/glossary")
    assert dl_glossary.status_code == 200
    assert "軟體" in dl_glossary.text

    # 驗證 /api/jobs 列表可顯示該完成任務與快取數
    list_resp = client.get("/api/jobs")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["running_count"] == 0
    assert list_data["cache_entries"] >= 2
    assert any(j["job_id"] == job_id and j["status"] == "completed" for j in list_data["jobs"])


def test_retry_on_connection_error_and_web_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """驗證 Connection error. 自動重試與 Web UI 舊中斷任務偵測及一鍵續傳。"""
    import tw_doc_translator.web.app as web_mod
    from tw_doc_translator import pipeline as pipe_mod
    from tw_doc_translator.translator import _is_retryable_error

    # 1. 驗證各類網路錯誤都會觸發自動重試
    assert _is_retryable_error(RuntimeError("Connection error."))
    assert _is_retryable_error(ConnectionResetError("peer closed"))
    assert _is_retryable_error(TimeoutError("read timed out"))
    assert not _is_retryable_error(ValueError("invalid API key"))

    # 2. 模擬一個升級前遺留的中斷任務資料夾（不含 job_meta.json）
    jobs_root = tmp_path / "legacy_jobs"
    legacy_dir = jobs_root / "legacy123456"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "book.md").write_text("# Resume Me\n\nContinue translation cleanly.\n", encoding="utf-8")

    monkeypatch.setattr(web_mod, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(web_mod, "CACHE_DB_PATH", tmp_path / "resume_web_cache.sqlite3")
    monkeypatch.setattr(web_mod, "_JOBS", {})
    monkeypatch.setattr(web_mod, "_SCANNED_ROOT", None)

    orig_translate_async = pipe_mod.translate_document_async

    async def _patched_translate_async(*args: Any, **kwargs: Any) -> Any:
        kwargs["client"] = FakeGenAIClient()
        return await orig_translate_async(*args, **kwargs)

    monkeypatch.setattr(web_mod, "translate_document_async", _patched_translate_async)

    client = TestClient(web_app)
    r_list = client.get("/api/jobs")
    assert r_list.status_code == 200
    jobs = r_list.json()["jobs"]
    assert len(jobs) == 1
    assert jobs[0]["job_id"] == "legacy123456"
    assert jobs[0]["status"] == "interrupted"
    assert jobs[0]["can_resume"] is True

    # 3. 呼叫一鍵斷點續傳端點
    r_resume = client.post(
        "/api/jobs/legacy123456/resume",
        data={"api_key": "fake-key", "model": "gemini-4-hydrogen", "mode": "zh-tw"},
    )
    assert r_resume.status_code == 200

    ev_resp = client.get("/api/jobs/legacy123456/events")
    assert '"type": "result"' in ev_resp.text

    dl_resp = client.get("/api/jobs/legacy123456/download")
    assert dl_resp.status_code == 200
    assert "【臺譯】" in dl_resp.text


def test_global_429_cooldown_gate_pauses_all_workers() -> None:
    """驗證 429 全域冷卻鎖：任一線程撞 429 時，所有並行線程同步暫停並合併警告訊息。"""
    import asyncio
    import time
    from tw_doc_translator.translator import (
        GlobalRateLimitGate,
        _extract_retry_after_seconds,
        _format_error_detail,
        _is_rate_limit_error,
    )

    err_429 = RuntimeError("429 Too Many Requests; retry in 0.25s")
    assert _is_rate_limit_error(err_429)
    assert _extract_retry_after_seconds(err_429) == pytest.approx(0.25)

    # 驗證因果鏈格式化不會出現空白
    try:
        try:
            raise RuntimeError("429 Too Many Requests")
        except RuntimeError as inner:
            raise TimeoutError() from inner
    except TimeoutError as wrapped:
        detail = _format_error_detail(wrapped)
        assert "TimeoutError" in detail
        assert "429 Too Many Requests" in detail

    async def _scenario() -> None:
        notices: list[str] = []
        gate = GlobalRateLimitGate(base_cooldown=0.25, max_cooldown=1.0, status_callback=notices.append)

        # 模擬 4 個並行線程在同一瞬間撞到 429：應合併為 1 次冷卻通知，不會洗版 4 次
        await asyncio.gather(*(gate.trigger_429(err_429) for _ in range(4)))
        assert len(notices) == 1
        assert "全域冷卻鎖" in notices[0]

        # 所有並行線程呼叫 wait_if_cooling_down() 都必須等到冷卻期滿才放行
        t0 = time.monotonic()
        await asyncio.gather(*(gate.wait_if_cooling_down() for _ in range(4)))
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.2

        # 成功後應重置連續 429 計數
        gate.record_success()
        assert gate._consecutive_429 == 0

    asyncio.run(_scenario())


def test_opencc_offline_s2tw_no_api_key_cli_and_web(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """驗證免 API Key 離線 OpenCC 簡轉臺（核心、EPUB 無損、CLI s2tw、Web UI 與簡體專屬 AI 提示詞）。"""
    import tw_doc_translator.web.app as web_mod
    from tw_doc_translator.opencc_converter import OpenCCLocalConverter
    from tw_doc_translator.translator import (
        _build_translation_system_instruction,
        is_simplified_chinese_source,
    )

    # 確保完全沒有 GEMINI_API_KEY 環境變數也能順利離線轉換
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # 1. 驗證簡體中文專屬提示詞分派
    assert is_simplified_chinese_source("Simplified Chinese")
    assert is_simplified_chinese_source("zh-CN")
    assert is_simplified_chinese_source("簡體中文")
    sc_prompt = _build_translation_system_instruction("Simplified Chinese", None)
    assert "一簡對多繁" in sc_prompt
    assert "切勿擅自刪減內容" in sc_prompt

    # 2. 驗證 OpenCCLocalConverter 保護標籤、行內碼與 URL，並套用自訂術語表
    conv = OpenCCLocalConverter(
        profile="s2twp",
        custom_glossary=Glossary(entries=[GlossaryEntry(source="智能體", target="代理程式")]),
    )
    sample = (
        '这款“软件”在内存中运行，默认播放视频与<g id="1">智能体文档</g>，'
        '详见 https://example.com/软件 与 `default_memory` <x id="2"/>。'
    )
    out_txt = conv.convert_text(sample)
    assert "這款「軟體」在記憶體中執行" in out_txt
    assert "預設播放影片" in out_txt
    assert '<g id="1">代理程式文件</g>' in out_txt
    assert "https://example.com/软件" in out_txt
    assert "`default_memory`" in out_txt
    assert '<x id="2"/>' in out_txt

    # 3. 驗證 CLI `tw-translate s2tw` 免 API Key 無損轉換簡體 Markdown
    md_sc = tmp_path / "sc_guide.md"
    md_sc.write_text(
        "# 软件与内存指南\n\n点击鼠标打开“默认数据库”并查看 [说明](https://example.com/doc)。\n\n```python\n# 保持代码不改\nprint('软件')\n```\n",
        encoding="utf-8",
    )
    md_tw = tmp_path / "tw_guide.md"
    runner = CliRunner()
    cli_res = runner.invoke(cli_app, ["s2tw", str(md_sc), "-o", str(md_tw)])
    assert cli_res.exit_code == 0, cli_res.output
    tw_content = md_tw.read_text(encoding="utf-8")
    assert "軟體與記憶體指南" in tw_content
    assert "「預設資料庫」" in tw_content
    assert "(https://example.com/doc)" in tw_content
    assert "print('软件')" in tw_content  # 程式碼區塊保持原樣

    # 4. 驗證 Web UI 選擇 engine=opencc 時完全不需 API Key 即可轉換並下載
    monkeypatch.setattr(web_mod, "JOBS_ROOT", tmp_path / "opencc_web_jobs")
    monkeypatch.setattr(web_mod, "_JOBS", {})
    monkeypatch.setattr(web_mod, "_SCANNED_ROOT", None)

    client = TestClient(web_app)
    with md_sc.open("rb") as f:
        r_job = client.post(
            "/api/jobs",
            files={"file": ("sc_guide.md", f, "text/markdown")},
            data={"engine": "opencc", "opencc_profile": "s2twp", "mode": "zh-tw", "api_key": ""},
        )
    assert r_job.status_code == 200, r_job.text
    job_id = r_job.json()["job_id"]
    ev_resp = client.get(f"/api/jobs/{job_id}/events")
    assert '"type": "result"' in ev_resp.text
    dl = client.get(f"/api/jobs/{job_id}/download")
    assert dl.status_code == 200
    assert "軟體與記憶體指南" in dl.text

    # 5. 驗證單筆刪除與清空歷史紀錄 API
    del_one = client.delete(f"/api/jobs/{job_id}")
    assert del_one.status_code == 200
    assert not (tmp_path / "opencc_web_jobs" / job_id).exists()
    assert client.get("/api/jobs").json()["jobs"] == []

    # 再建立一筆並測全部清空
    with md_sc.open("rb") as f:
        r_job2 = client.post(
            "/api/jobs",
            files={"file": ("sc_guide.md", f, "text/markdown")},
            data={"engine": "opencc", "opencc_profile": "s2twp", "mode": "zh-tw", "api_key": ""},
        )
    jid2 = r_job2.json()["job_id"]
    client.get(f"/api/jobs/{jid2}/events")
    clear_resp = client.delete("/api/jobs")
    assert clear_resp.status_code == 200
    assert clear_resp.json()["deleted_count"] == 1
    assert client.get("/api/jobs").json()["jobs"] == []


def test_epub_malformed_attribute_name_recovery(tmp_path: Path) -> None:
    """驗證 EPUB 內含不合 XML 規範的殘缺屬性（如 opacity:）時能自動容錯並正常翻譯。"""
    src = tmp_path / "dirty.epub"
    _make_sample_epub(src)
    # 注入帶不合法屬性名 opacity: 的 span 標籤至 ch1.xhtml
    with zipfile.ZipFile(src, "r") as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}
    entries["OEBPS/ch1.xhtml"] = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b'<p>Hello <span style="color:red;" opacity: 0.5>broken attribute</span> world.</p>'
        b"</body></html>"
    )
    dirty = tmp_path / "dirty2.epub"
    with zipfile.ZipFile(dirty, "w") as zout:
        zout.writestr("mimetype", entries["mimetype"], compress_type=zipfile.ZIP_STORED)
        for name, data in entries.items():
            if name != "mimetype":
                zout.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)

    info = inspect_document(dirty)
    assert info.unit_count > 0

    out = tmp_path / "dirty2_zh-TW.epub"
    res = translate_document(dirty, out, config=TranslationConfig(engine="opencc", use_cache=False))
    assert res.total_units > 0
    assert out.is_file()


def test_language_detection_audit_and_partial_repair(tmp_path: Path) -> None:
    """驗證語系偵測、臺灣正體品質健檢（Audit）與局部自動修復（Repair）。"""
    from tw_doc_translator.auditor import audit_document, detect_document_language, repair_document

    # 1. 簡體中文語系偵測應自動建議 opencc
    sc_md = tmp_path / "sc.md"
    sc_md.write_text("# 软件开发指南\n\n这款软件在内存中运行，默认连接数据库并播放视频，点击鼠标查看详细文档。\n", encoding="utf-8")
    det_sc = detect_document_language(sc_md)
    assert det_sc.detected_language == "Simplified Chinese"
    assert det_sc.recommended_engine == "opencc"

    # 2. 英文語系偵測應自動建議 gemini
    en_md = tmp_path / "en.md"
    en_md.write_text("# Software Guide\n\nThis book explains distributed systems, caching, and memory management.\n", encoding="utf-8")
    det_en = detect_document_language(en_md)
    assert det_en.detected_language == "English"
    assert det_en.recommended_engine == "gemini"

    # 3. 混合問題譯檔：含殘留簡體、大陸用語、彎引號與未譯英文段落
    mixed_md = tmp_path / "mixed_zh-TW.md"
    mixed_md.write_text(
        "# 系統架構\n\n"
        "這是正確的臺灣正體中文段落。\n\n"
        "這段有殘留“軟件”與内存和视频問題。\n\n"
        "This entire long English paragraph was accidentally left completely untranslated in the output book.\n",
        encoding="utf-8",
    )
    rep_before = audit_document(mixed_md)
    assert rep_before.quality_score < 100.0
    assert "mainland_term" in rep_before.summary_by_type
    assert "simplified_residue" in rep_before.summary_by_type
    assert "punctuation_style" in rep_before.summary_by_type
    assert "untranslated_foreign" in rep_before.summary_by_type

    # 4. 混合修復（離線修簡體／大陸詞＋模擬 Gemini 補譯英文段為完整臺灣正體中文）
    class _ChineseRepairClient:
        async def _create(self, **kwargs: Any) -> Any:
            usage = SimpleNamespace(total_input_tokens=40, total_output_tokens=30, total_tokens=70, total_cached_tokens=0)
            payload = {"items": [{"id": "0", "translation": "這整段原本遺漏的英文內容已經順利補譯為道地的臺灣正體中文。"}]}
            return SimpleNamespace(id="rep_1", output_text=json.dumps(payload, ensure_ascii=False), usage=usage)

        def __init__(self) -> None:
            self.aio = SimpleNamespace(interactions=SimpleNamespace(create=self._create))

    repaired_md = tmp_path / "mixed_repaired.md"
    repair_res = repair_document(
        mixed_md,
        repaired_md,
        config=TranslationConfig(engine="gemini", use_cache=False),
        client=_ChineseRepairClient(),  # type: ignore[arg-type]
    )
    assert repair_res.repaired_unit_count == 2
    assert repair_res.after_score > repair_res.before_score
    assert repair_res.after_issues == 0
    fixed_text = repaired_md.read_text(encoding="utf-8")
    assert "「軟體」" in fixed_text
    assert "記憶體" in fixed_text
    assert "影片" in fixed_text
    assert "順利補譯為道地的臺灣正體中文" in fixed_text

    # 5. CLI audit 指令驗證
    runner = CliRunner()
    r_aud = runner.invoke(cli_app, ["audit", str(repaired_md)])
    assert r_aud.exit_code == 0
    assert "100.00" in r_aud.output


def test_translation_agent_multi_step_function_calling_and_web_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 Interactions API Function Calling 自主總編 Agent 多輪規劃與工具回傳。"""
    import asyncio
    import tw_doc_translator.web.app as web_mod
    from tw_doc_translator.agent import TranslationAgent

    sc_file = tmp_path / "book_sc.md"
    sc_file.write_text("# 软件说明\n\n点击鼠标打开内存与数据库页面。\n", encoding="utf-8")
    out_file = tmp_path / "book_tw.md"

    class ScriptedAgentInteractions:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.turn = 0

        async def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            self.turn += 1
            usage = SimpleNamespace(total_input_tokens=50, total_output_tokens=30, total_tokens=80, total_cached_tokens=0)
            if self.turn == 1:
                return SimpleNamespace(
                    id="ag_1",
                    steps=[
                        SimpleNamespace(
                            type="function_call",
                            id="call_1",
                            name="inspect_and_detect",
                            arguments={"file_path": str(sc_file)},
                        )
                    ],
                    output_text="",
                    usage=usage,
                )
            if self.turn == 2:
                return SimpleNamespace(
                    id="ag_2",
                    steps=[
                        SimpleNamespace(
                            type="function_call",
                            id="call_2",
                            name="translate_file",
                            arguments={"file_path": str(sc_file), "output_path": str(out_file), "engine": "auto"},
                        )
                    ],
                    output_text="",
                    usage=usage,
                )
            if self.turn == 3:
                return SimpleNamespace(
                    id="ag_3",
                    steps=[
                        SimpleNamespace(
                            type="function_call",
                            id="call_3",
                            name="audit_file",
                            arguments={"file_path": str(out_file)},
                        )
                    ],
                    output_text="",
                    usage=usage,
                )
            return SimpleNamespace(
                id="ag_4",
                steps=[],
                output_text=f"已完成簡轉臺與品質健檢（100 分），檔案儲存於 {out_file.name}。",
                usage=usage,
            )

    scripted = ScriptedAgentInteractions()
    fake_agent_client = SimpleNamespace(aio=SimpleNamespace(interactions=scripted))

    events_seen: list[str] = []
    agent = TranslationAgent(
        model="gemini-4-hydrogen",
        base_dir=tmp_path,
        cache_path=None,
        client=fake_agent_client,  # type: ignore[arg-type]
    )
    res = asyncio.run(
        agent.run(
            f"請幫我把 {sc_file.name} 轉成臺灣正體中文並做品質健檢",
            on_event=lambda ev: events_seen.append(ev.type),
        )
    )
    assert res.steps_taken == 4
    assert [tc["name"] for tc in res.tool_calls] == ["inspect_and_detect", "translate_file", "audit_file"]
    assert res.tool_calls[2]["result"]["quality_score"] == 100.0
    assert out_file.is_file()
    assert "軟體說明" in out_file.read_text(encoding="utf-8")
    # 驗證每輪皆遵循 Interactions API 規範重傳 tools 與 previous_interaction_id
    assert scripted.calls[1]["previous_interaction_id"] == "ag_1"
    assert scripted.calls[1]["input"][0]["type"] == "function_result"
    assert scripted.calls[1]["input"][0]["call_id"] == "call_1"
    assert len(scripted.calls[1]["tools"]) >= 6

    # 驗證 Web UI /api/agent/chat 端點
    monkeypatch.setattr(web_mod, "_AGENT_SESSIONS", {"sess1": agent})
    # 重置 turn 讓下一次直接回覆
    scripted.turn = 3
    client = TestClient(web_app)
    r_chat = client.post(
        "/api/agent/chat",
        json={"message": "確認完成狀態", "session_id": "sess1", "api_key": "fake"},
    )
    assert r_chat.status_code == 200
    assert "100 分" in r_chat.json()["reply"]


def test_mcp_server_registration_and_offline_tools(tmp_path: Path) -> None:
    """驗證標準 MCP Server 工具註冊與離線工具實際呼叫。"""
    import asyncio
    from tw_doc_translator.mcp_server import create_mcp_server

    server = create_mcp_server()
    tools = asyncio.run(server.list_tools())
    tool_names = {t.name for t in tools}
    assert {
        "scan_documents",
        "inspect_document_tool",
        "convert_s2tw_offline",
        "extract_glossary_tool",
        "translate_document_tool",
        "audit_and_repair_document",
    }.issubset(tool_names)

    # 實際透過 MCP call_tool 執行離線簡轉臺與品質健檢
    sc_md = tmp_path / "mcp_sc.md"
    sc_md.write_text("# 数据库与内存\n\n默认运行这款软件。\n", encoding="utf-8")
    tw_md = tmp_path / "mcp_tw.md"

    call_out = asyncio.run(
        server.call_tool(
            "convert_s2tw_offline",
            {"file_path": str(sc_md), "output_path": str(tw_md)},
        )
    )
    assert tw_md.is_file()
    assert "資料庫與記憶體" in tw_md.read_text(encoding="utf-8")
    assert call_out is not None


def test_agent_automatic_503_model_failover(tmp_path: Path) -> None:
    """驗證當主模型遭遇 503 service_unavailable 高負載時，Agent 自動無縫切換備援模型繼續執行。"""
    import asyncio
    from tw_doc_translator.agent import TranslationAgent

    called_models: list[str] = []

    async def _mock_create(**kwargs: Any) -> Any:
        m = kwargs["model"]
        called_models.append(m)
        if m == "gemini-4-hydrogen":
            raise RuntimeError(
                "Error code: 503 - {'error': {'message': 'gemini-4-hydrogen is currently experiencing high demand', 'code': 'service_unavailable'}}"
            )
        usage = SimpleNamespace(total_input_tokens=20, total_output_tokens=15, total_tokens=35, total_cached_tokens=0)
        return SimpleNamespace(id="fb_1", steps=[], output_text="已透過備援模型順利回應！", usage=usage)

    fake_client = SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=_mock_create)))
    agent = TranslationAgent(
        model="gemini-4-hydrogen",
        fallback_models=["gemini-3.5-flash-lite"],
        base_dir=tmp_path,
        client=fake_client,  # type: ignore[arg-type]
    )
    res = asyncio.run(agent.run("你好"))
    assert res.model_used == "gemini-3.5-flash-lite"
    assert "備援模型" in res.reply
    assert "gemini-4-hydrogen" in called_models
    assert "gemini-3.5-flash-lite" in called_models


def test_audit_severity_classification_and_escalation_ladder(tmp_path: Path) -> None:
    """驗證健檢嚴重度分級（minor vs severe）與模型升級階梯計算邏輯。"""
    from tw_doc_translator.auditor import audit_document, next_escalation_model

    # 1. 驗證預設階梯：flash-lite -> hydrogen -> neon -> None
    assert next_escalation_model("gemini-3.5-flash-lite") == "gemini-4-hydrogen"
    assert next_escalation_model("gemini-4-hydrogen") == "gemini-4-neon"
    assert next_escalation_model("gemini-4-neon") is None
    # 自訂階梯覆寫
    custom_ladder = ["gemini-3.5-flash-lite", "gemini-4-carbon"]
    assert next_escalation_model("gemini-3.5-flash-lite", custom_ladder) == "gemini-4-carbon"
    assert next_escalation_model("gemini-4-carbon", custom_ladder) is None

    # 2. 驗證嚴重度分流與 recommended_action
    g = Glossary(entries=[GlossaryEntry(source="Transformer", target="轉換器")])
    doc_path = tmp_path / "mixed.md"
    doc_path.write_text(
        "# 系統介紹\n\n"
        "這段僅有輕微大陸用語“軟件”與内存問題。\n\n"
        "這段出現了未統一的 Transformer 專有名詞。\n\n"
        "This entire long English sentence was left completely untranslated in the chapter.\n",
        encoding="utf-8",
    )
    rep = audit_document(doc_path, glossary=g, quality_threshold=98.0)
    assert rep.passed_threshold is False
    assert rep.recommended_action == "opencc_then_escalate"
    assert len(rep.minor_uids) == 1
    assert len(rep.severe_uids) == 2
    assert rep.summary_by_severity["minor"] >= 2
    assert rep.summary_by_severity["severe"] == 2
    assert "系統介紹" in rep.severe_sections


def test_audit_driven_escalation_loop_context_and_cache_overwrite(tmp_path: Path) -> None:
    """驗證完整健檢驅動模型升級閉環：OpenCC 零成本修輕微問題 + 階梯逐階升級 + 上下文注入 + 原快取覆寫。"""
    import asyncio
    from tw_doc_translator.auditor import run_audit_escalation_loop_async

    # 原始英文檔與初次初譯檔（模擬初譯使用 gemini-3.5-flash-lite 留有 1 段輕微 + 2 段嚴重問題）
    orig_md = tmp_path / "book.md"
    orig_md.write_text(
        "# Chapter One\n\n"
        "This is a clean introductory paragraph.\n\n"
        "Software runs in memory.\n\n"
        "The Transformer architecture powers modern language models.\n\n"
        "This entire long English paragraph was accidentally missed during initial translation.\n",
        encoding="utf-8",
    )
    trans_md = tmp_path / "book_zh-TW.md"
    trans_md.write_text(
        "# 第一章\n\n"
        "這是一段乾淨的導論段落。\n\n"
        "這段有殘留“軟件”與内存。\n\n"
        "這裡保留了未統一的 Transformer 架構。\n\n"
        "This entire long English paragraph was accidentally missed during initial translation.\n",
        encoding="utf-8",
    )

    glossary = Glossary(entries=[GlossaryEntry(source="Transformer", target="轉換器")])
    cache_db = tmp_path / "esc_cache.sqlite3"
    # 預先寫入初譯模型的舊快取，驗證升級重譯後會覆寫原快取
    cache = TranslationCache(cache_db)
    g_fp = glossary.fingerprint()
    orig_p4 = "The Transformer architecture powers modern language models."
    orig_p5 = "This entire long English paragraph was accidentally missed during initial translation."
    cache.put_many(
        [
            (orig_p4, "這裡保留了未統一的 Transformer 架構。"),
            (orig_p5, orig_p5),
        ],
        model="gemini-3.5-flash-lite",
        source_lang="English",
        glossary_fp=g_fp,
    )
    cache.close()

    recorded_calls: list[dict[str, Any]] = []

    class _LadderMockClient:
        async def _create(self, **kwargs: Any) -> Any:
            recorded_calls.append(kwargs)
            model = kwargs["model"]
            inp = str(kwargs["input"])
            json_start = inp.find("\n[\n")
            items_in = json.loads(inp[json_start:])
            items_out = []
            for item in items_in:
                txt = item["text"]
                if model == "gemini-4-hydrogen":
                    # 第一階升級修復術語表，但刻意仍遺漏最後一段英文以觸發第二階升級至 gemini-4-neon
                    if "Transformer" in txt:
                        items_out.append({"id": item["id"], "translation": "轉換器架構驅動現代語言模型。"})
                    else:
                        items_out.append({"id": item["id"], "translation": txt})
                else:
                    # 頂階 gemini-4-neon 徹底修復殘留漏譯段落
                    items_out.append({"id": item["id"], "translation": "這整段在初次翻譯時遺漏的英文段落已由高階模型完整補譯。"})
            usage = SimpleNamespace(total_input_tokens=60, total_output_tokens=40, total_tokens=100, total_cached_tokens=0)
            return SimpleNamespace(
                id=f"esc_{len(recorded_calls)}",
                output_text=json.dumps({"items": items_out}, ensure_ascii=False),
                usage=usage,
            )

        def __init__(self) -> None:
            self.aio = SimpleNamespace(interactions=SimpleNamespace(create=self._create))

    cfg = TranslationConfig(
        engine="gemini",
        model="gemini-3.5-flash-lite",
        source_lang="English",
        use_cache=True,
        cache_path=str(cache_db),
    )
    summary = asyncio.run(
        run_audit_escalation_loop_async(
            trans_md,
            output_path=trans_md,
            initial_model="gemini-3.5-flash-lite",
            source_file_path=orig_md,
            config=cfg,
            glossary=glossary,
            max_unit_escalations=2,
            client=_LadderMockClient(),  # type: ignore[arg-type]
        )
    )

    assert summary.initial_model == "gemini-3.5-flash-lite"
    assert summary.final_model == "gemini-4-neon"
    assert summary.opencc_repaired_units == 1
    assert summary.escalated_repaired_units == 2
    assert len(summary.escalation_history) == 2
    assert summary.escalation_history[0].to_model == "gemini-4-hydrogen"
    assert summary.escalation_history[1].to_model == "gemini-4-neon"
    assert summary.final_status == "passed"
    assert summary.final_score == 100.0
    assert summary.remaining_severe_uids == []

    # 驗證送交升級模型的提示詞包含章節上下文與健檢原因
    assert "同章節相鄰段落語境參考" in str(recorded_calls[0]["input"])
    assert "前次初譯未通過健檢原因" in str(recorded_calls[0]["input"])

    # 驗證檔案已無損更新
    final_txt = trans_md.read_text(encoding="utf-8")
    assert "「軟體」與記憶體" in final_txt
    assert "轉換器架構驅動現代語言模型" in final_txt
    assert "高階模型完整補譯" in final_txt

    # 驗證原模型與升級模型的 SQLite 快取均已覆寫為修正後譯文
    cache_check = TranslationCache(cache_db)
    assert cache_check.get(orig_p4, "gemini-3.5-flash-lite", "English", g_fp) == "轉換器架構驅動現代語言模型。"
    assert cache_check.get(orig_p5, "gemini-3.5-flash-lite", "English", g_fp) == "這整段在初次翻譯時遺漏的英文段落已由高階模型完整補譯。"
    assert cache_check.get(orig_p5, "gemini-4-neon", "English", g_fp) == "這整段在初次翻譯時遺漏的英文段落已由高階模型完整補譯。"
    cache_check.close()


def test_escalation_max_retry_guardrail_and_agent_closed_loop(tmp_path: Path) -> None:
    """驗證單段最大重試上限安全防護（避免亂碼陷入無窮迴圈）與 Agent 自主升級工具呼叫。"""
    import asyncio
    from tw_doc_translator.agent import TranslationAgent
    from tw_doc_translator.auditor import run_audit_escalation_loop_async

    # 1. 模擬永遠無法通過健檢的頑固段落，驗證 max_unit_escalations=1 安全防護立即截斷
    stubborn_md = tmp_path / "stubborn_zh-TW.md"
    stubborn_md.write_text(
        "# 標題\n\n"
        "XQZ9988 Unparseable stubborn foreign protocol string that never translates even on high models.\n",
        encoding="utf-8",
    )

    call_counter = 0

    class _AlwaysFailTranslateClient:
        async def _create(self, **kwargs: Any) -> Any:
            nonlocal call_counter
            call_counter += 1
            inp = str(kwargs["input"])
            items_in = json.loads(inp[inp.find("\n[\n") :])
            # 刻意原封不動回傳未譯外文，模擬無法翻譯之內容
            items_out = [{"id": it["id"], "translation": it["text"]} for it in items_in]
            usage = SimpleNamespace(total_input_tokens=30, total_output_tokens=20, total_tokens=50, total_cached_tokens=0)
            return SimpleNamespace(
                id=f"fail_{call_counter}",
                output_text=json.dumps({"items": items_out}, ensure_ascii=False),
                usage=usage,
            )

        def __init__(self) -> None:
            self.aio = SimpleNamespace(interactions=SimpleNamespace(create=self._create))

    summary = asyncio.run(
        run_audit_escalation_loop_async(
            stubborn_md,
            output_path=stubborn_md,
            initial_model="gemini-3.5-flash-lite",
            config=TranslationConfig(engine="gemini", use_cache=False),
            max_unit_escalations=1,
            client=_AlwaysFailTranslateClient(),  # type: ignore[arg-type]
        )
    )
    # 雖然階梯還有兩階（hydrogen 與 neon），但因 max_unit_escalations=1，只允許升級 1 次即停止！
    assert call_counter == 1
    assert len(summary.escalation_history) == 1
    assert summary.escalation_history[0].to_model == "gemini-4-hydrogen"
    assert len(summary.skipped_max_retry_uids) == 1
    assert summary.final_status == "needs_review"

    # 2. 驗證 TranslationAgent.repair_file 的單段重試上限護欄同樣生效
    agent = TranslationAgent(
        model="gemini-4-hydrogen",
        translation_model="gemini-3.5-flash-lite",
        max_unit_escalations=1,
        base_dir=tmp_path,
        cache_path=None,
        client=_AlwaysFailTranslateClient(),  # type: ignore[arg-type]
    )
    r1 = asyncio.run(
        agent._execute_tool(
            "repair_file",
            {"file_path": str(stubborn_md), "engine": "gemini", "model": "gemini-4-hydrogen"},
        )
    )
    assert r1["ok"] is True
    assert r1["repaired_unit_count"] == 1

    # 第二次針對同一頑固段落呼叫 repair_file 必須觸發 guardrail_triggered 並拒絕再燒 Token
    r2 = asyncio.run(
        agent._execute_tool(
            "repair_file",
            {"file_path": str(stubborn_md), "engine": "gemini", "model": "gemini-4-neon"},
        )
    )
    assert r2["ok"] is True
    assert r2.get("guardrail_triggered") is True
    assert r2["repaired_unit_count"] == 0
    assert len(r2["skipped_max_retry_uids"]) == 1


def test_web_ui_audit_escalate_and_agent_escalation_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """驗證 Web UI 的健檢分級、一鍵自動升級閉環 API (/escalate) 與 Agent 升級參數傳遞。"""
    import tw_doc_translator.web.app as web_mod
    from tw_doc_translator import auditor as aud_mod
    from tw_doc_translator.models import GlossaryEntry

    jobs_root = tmp_path / "web_esc_jobs"
    job_dir = jobs_root / "escjob000001"
    job_dir.mkdir(parents=True)

    src_md = job_dir / "paper.md"
    src_md.write_text(
        "# Chapter One\n\n"
        "Software uses memory.\n\n"
        "This entire paragraph was completely untranslated during the first pass.\n",
        encoding="utf-8",
    )
    out_md = job_dir / "paper_zh-TW.md"
    out_md.write_text(
        "# 第一章\n\n"
        "这个软件使用内存。\n\n"
        "This entire paragraph was completely untranslated during the first pass.\n",
        encoding="utf-8",
    )
    glossary_path = job_dir / "paper_glossary.json"
    Glossary(entries=[GlossaryEntry(source="Software", target="軟體", category="term")]).save_json(glossary_path)

    state = web_mod._JobState(
        job_id="escjob000001",
        filename="paper.md",
        input_path=src_md,
        output_path=out_md,
        glossary_path=glossary_path,
        status="completed",
        config_snapshot={"model": "gemini-3.5-flash-lite", "mode": "zh-tw", "source_lang": "English"},
    )
    state.save_meta()

    monkeypatch.setattr(web_mod, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(web_mod, "CACHE_DB_PATH", tmp_path / "web_esc_cache.sqlite3")
    monkeypatch.setattr(web_mod, "_JOBS", {"escjob000001": state})
    monkeypatch.setattr(web_mod, "_SCANNED_ROOT", jobs_root)
    monkeypatch.setattr(web_mod, "_AGENT_SESSIONS", {})
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    client = TestClient(web_app)

    # 1. 驗證 /api/config 與首頁 HTML 包含升級閉環控制項
    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg_json = r_cfg.json()
    assert cfg_json["default_escalation_ladder"] == [
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-4-neon",
    ]
    assert cfg_json["default_max_unit_escalations"] == 2

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "escalateRepairBtn" in r_home.text
    assert "auditEscalationLadder" in r_home.text
    assert "agentEscalationLadder" in r_home.text

    # 2. 驗證 /api/jobs/{job_id}/audit 回傳分級資訊與建議策略
    r_aud = client.post("/api/jobs/escjob000001/audit?quality_threshold=98.0")
    assert r_aud.status_code == 200
    aud_data = r_aud.json()
    assert aud_data["initial_model"] == "gemini-3.5-flash-lite"
    assert len(aud_data["minor_uids"]) == 1
    assert len(aud_data["severe_uids"]) == 1
    assert aud_data["recommended_action"] == "opencc_then_escalate"

    # 3. 驗證存在嚴重異常但缺少 API Key 時回傳友善 400 錯誤
    r_no_key = client.post("/api/jobs/escjob000001/escalate")
    assert r_no_key.status_code == 400
    assert "GEMINI_API_KEY" in r_no_key.json()["detail"]

    # 4. 模擬 Gemini 升級重譯並驗證 /api/jobs/{job_id}/escalate 閉環完成
    class _WebEscalationClient:
        async def _create(self, **kwargs: Any) -> Any:
            inp = str(kwargs["input"])
            items_in = json.loads(inp[inp.find("\n[\n") :])
            items_out = [{"id": it["id"], "translation": "這整段於初譯漏譯的外文已由高階模型補譯完成。"} for it in items_in]
            usage = SimpleNamespace(total_input_tokens=40, total_output_tokens=30, total_tokens=70, total_cached_tokens=0)
            return SimpleNamespace(
                id="web_esc_1",
                output_text=json.dumps({"items": items_out}, ensure_ascii=False),
                usage=usage,
            )

        def __init__(self) -> None:
            self.aio = SimpleNamespace(interactions=SimpleNamespace(create=self._create))

    orig_loop = aud_mod.run_audit_escalation_loop_async

    async def _patched_loop(*args: Any, **kwargs: Any) -> Any:
        kwargs["client"] = _WebEscalationClient()
        return await orig_loop(*args, **kwargs)

    monkeypatch.setattr(web_mod, "run_audit_escalation_loop_async", _patched_loop)

    r_esc = client.post(
        "/api/jobs/escjob000001/escalate",
        data={
            "api_key": "fake-web-key",
            "escalation_ladder": "gemini-3.5-flash-lite,gemini-4-hydrogen,gemini-4-neon",
            "max_unit_escalations": "2",
            "quality_threshold": "98.0",
        },
    )
    assert r_esc.status_code == 200
    esc_data = r_esc.json()
    assert esc_data["initial_model"] == "gemini-3.5-flash-lite"
    assert esc_data["final_model"] == "gemini-4-hydrogen"
    assert esc_data["opencc_repaired_units"] == 1
    assert esc_data["escalated_repaired_units"] == 1
    assert esc_data["final_status"] == "passed"
    assert esc_data["final_score"] == 100.0
    assert esc_data["after_report"]["issue_count"] == 0
    assert "這個軟體使用記憶體" in out_md.read_text(encoding="utf-8")
    assert "高階模型補譯完成" in out_md.read_text(encoding="utf-8")

    # 5. 驗證 /api/agent/chat 正確傳遞與動態更新升級閉環設定
    from tw_doc_translator.agent import AgentRunResult
    from tw_doc_translator.models import TokenUsage

    async def _fake_agent_run(self: Any, prompt: str) -> AgentRunResult:
        return AgentRunResult(
            reply="已完成設定檢查",
            steps_taken=1,
            model_used=self.model,
            usage=TokenUsage(),
        )

    monkeypatch.setattr(web_mod.TranslationAgent, "run", _fake_agent_run)

    r_chat = client.post(
        "/api/agent/chat",
        json={
            "message": "檢查任務",
            "model": "gemini-4-hydrogen",
            "translation_model": "gemini-3.5-flash-lite",
            "escalation_ladder": "gemini-3.5-flash-lite,gemini-4-neon",
            "max_unit_escalations": 1,
            "audit_quality_threshold": 99.0,
            "api_key": "fake-web-key",
        },
    )
    assert r_chat.status_code == 200
    chat_data = r_chat.json()
    assert chat_data["escalation_ladder"] == ["gemini-3.5-flash-lite", "gemini-4-neon"]
    assert chat_data["max_unit_escalations"] == 1
    assert chat_data["audit_quality_threshold"] == 99.0
    sid = chat_data["session_id"]

    # 同一 session 調整參數後應即時生效
    r_chat2 = client.post(
        "/api/agent/chat",
        json={
            "session_id": sid,
            "message": "調整參數",
            "model": "gemini-4-hydrogen",
            "translation_model": "gemini-4-hydrogen",
            "escalation_ladder": ["gemini-4-hydrogen", "gemini-4-neon"],
            "max_unit_escalations": 2,
            "audit_quality_threshold": 97.5,
            "api_key": "fake-web-key",
        },
    )
    assert r_chat2.status_code == 200
    chat_data2 = r_chat2.json()
    assert chat_data2["escalation_ladder"] == ["gemini-4-hydrogen", "gemini-4-neon"]
    assert chat_data2["max_unit_escalations"] == 2
    assert chat_data2["audit_quality_threshold"] == 97.5









