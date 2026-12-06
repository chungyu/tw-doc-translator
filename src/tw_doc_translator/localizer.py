"""臺灣正體中文在地化後處理器。

專為臺灣讀者習慣設計的確定性文本潤飾模組：
1. 僅處理純文字區段，嚴格跳過行內佔位符（`<g>`、`<x/>`）、行內程式碼與 URL。
2. 臺灣常用詞彙安全轉換表（杜絕中國大陸用語殘留）。
3. 臺灣全形引號（`「」` 與巢狀 `『』`）轉換。
4. 中文標點全形規範與刪節號／破折號修正。
5. 中英／數字混排自動補半形空格（盤古空白）。
"""

from __future__ import annotations

import re

from tw_doc_translator.models import LocalizationOptions

# 受保護區段：佔位符標籤、行內程式碼、URL 與 Email
_PROTECTED_SEGMENT_RE = re.compile(
    r'(<g\s+id="\d+">|</g>|<x\s+id="\d+"\s*/>|`[^`]+`|https?://[^\s<>」』）】、，。；：！？]+|[\w.+-]+@[\w-]+\.[\w.-]+)'
)

# 臺灣用語安全轉換表（僅收錄無語意歧義的常見大陸用語 -> 臺灣標準用語，按長度降冪排序）
_MAINLAND_TO_TW_TERMS: list[tuple[str, str]] = sorted(
    [
        # 科技與軟體
        ("數據結構", "資料結構"),
        ("數據庫", "資料庫"),
        ("數據集", "資料集"),
        ("數據流", "資料流"),
        ("大數據", "大數據"),  # 臺灣亦常用，刻意不誤改
        ("元數據", "中繼資料"),
        ("操作系統", "作業系統"),
        ("源代碼", "原始碼"),
        ("開源項目", "開源專案"),
        ("項目管理", "專案管理"),
        ("人工智能", "人工智慧"),
        ("信息技術", "資訊科技"),
        ("信息安全", "資訊安全"),
        ("正則表達式", "正規表示式"),
        ("面向對象", "物件導向"),
        ("下拉菜單", "下拉選單"),
        ("菜單欄", "選單列"),
        ("導航欄", "導覽列"),
        ("標籤頁", "分頁"),
        ("打印機", "印表機"),
        ("文件夾", "資料夾"),
        ("調用棧", "呼叫堆疊"),
        ("空指針", "空指標"),
        ("字符串", "字串"),
        ("分辨率", "解析度"),
        ("刷新率", "更新率"),
        ("魯棒性", "強健性"),
        ("交互式", "互動式"),
        ("響應式", "回應式"),
        ("高質量", "高品質"),
        ("質量保證", "品質保證"),
        ("超鏈接", "超連結"),
        ("服務器", "伺服器"),
        ("客戶端", "用戶端"),
        ("軟件", "軟體"),
        ("硬件", "硬體"),
        ("內存", "記憶體"),
        ("顯存", "顯示記憶體"),
        ("默認", "預設"),
        ("視頻", "影片"),
        ("音頻", "音訊"),
        ("算法", "演算法"),
        ("網絡", "網路"),
        ("鼠標", "滑鼠"),
        ("光標", "游標"),
        ("激光", "雷射"),
        ("數碼", "數位"),
        ("博客", "部落格"),
        ("寬帶", "寬頻"),
        ("帶寬", "頻寬"),
        ("插件", "外掛"),
        ("控件", "控制項"),
        ("組件", "元件"),
        ("模塊", "模組"),
        ("變量", "變數"),
        ("常量", "常數"),
        ("函數", "函式"),
        ("數組", "陣列"),
        ("字節", "位元組"),
        ("線程", "執行緒"),
        ("進程", "程序"),
        ("調試", "除錯"),
        ("鏈接", "連結"),
        ("緩存", "快取"),
        ("加載", "載入"),
        ("兼容", "相容"),
        ("隊列", "佇列"),
        ("堆棧", "堆疊"),
        ("哈希", "雜湊"),
        ("布爾", "布林"),
        ("彈窗", "彈出視窗"),
        ("文檔", "文件"),
        ("硬盤", "硬碟"),
        ("優盤", "隨身碟"),
        ("U盤", "隨身碟"),
        ("顯卡", "顯示卡"),
        ("主板", "主機板"),
        ("聲卡", "音效卡"),
        ("網卡", "網路卡"),
        ("殺毒軟件", "防毒軟體"),
        ("防火牆", "防火牆"),
        ("雲計算", "雲端運算"),
        ("雲存儲", "雲端儲存"),
        ("虛擬機", "虛擬機器"),
        ("二維碼", "QR Code"),
        ("條形碼", "條碼"),
        ("智能手機", "智慧型手機"),
        ("平臺", "平台"),
        # 地名與常見專名
        ("新西蘭", "紐西蘭"),
        ("硅谷", "矽谷"),
        ("悉尼", "雪梨"),
        ("迪拜", "杜拜"),
        ("沙特阿拉伯", "沙烏地阿拉伯"),
        ("老撾", "寮國"),
        ("奧巴馬", "歐巴馬"),
        ("特朗普", "川普"),
        ("意大利", "義大利"),
        ("朝鮮半島", "朝鮮半島"),
    ],
    key=lambda pair: len(pair[0]),
    reverse=True,
)

# 判斷字串是否包含 CJK 字元
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_CJK_CLASS = r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]"
_LATIN_NUM_CLASS = r"[A-Za-z0-9]"

# 盤古空白規則：CJK 與英數之間自動加半形空格
_CJK_TO_LATIN_RE = re.compile(rf"({_CJK_CLASS})({_LATIN_NUM_CLASS})")
_LATIN_TO_CJK_RE = re.compile(rf"({_LATIN_NUM_CLASS})({_CJK_CLASS})")
# CJK 與英文左/右括號或貨幣符號間
_CJK_PERCENT_RE = re.compile(rf"([0-9%])({_CJK_CLASS})")

# 中文語境標點正規化
_ELLIPSIS_RE = re.compile(rf"(?<={_CJK_CLASS})\.\.\.")
_CJK_COMMA_RE = re.compile(rf"({_CJK_CLASS}),(?=\s*{_CJK_CLASS}|$|\s)")
_CJK_SEMICOLON_RE = re.compile(rf"({_CJK_CLASS});(?=\s*{_CJK_CLASS}|$|\s)")
_CJK_EXCLAM_RE = re.compile(rf"({_CJK_CLASS})!(?=\s|$|{_CJK_CLASS}|[」』）])")
_CJK_QUEST_RE = re.compile(rf"({_CJK_CLASS})\?(?=\s|$|{_CJK_CLASS}|[」』）])")
_CJK_COLON_RE = re.compile(rf"({_CJK_CLASS}):(?=\s*{_CJK_CLASS}|\s+[A-Za-z0-9]|$)")

# 中文語境下的彎引號與直引號轉換
_CURLY_DOUBLE_RE = re.compile(r"“([^”\n]+)”")
_CURLY_SINGLE_RE = re.compile(r"‘([^’\n]+)’")


def _apply_taiwan_quotes(text: str) -> str:
    """將中文語境中的 “...” 與 ‘...’ 轉換為臺灣全形 「...」 與 『...』。"""
    if not _HAS_CJK_RE.search(text):
        return text

    # 先將彎雙引號轉為「」
    result = _CURLY_DOUBLE_RE.sub(lambda m: f"「{m.group(1)}」", text)

    # 若彎單引號出現在「...」內部或包含中文字，轉為『』；避免誤改英文撇號如 don’t
    def _replace_single(match: re.Match[str]) -> str:
        inner = match.group(1)
        if _HAS_CJK_RE.search(inner):
            return f"『{inner}』"
        return match.group(0)

    result = _CURLY_SINGLE_RE.sub(_replace_single, result)

    # 處理成對殘留的彎引號（跨行內標籤拆開時）
    if "“" in result or "”" in result:
        result = result.replace("“", "「").replace("”", "」")

    return result


def _apply_terminology(text: str) -> str:
    """套用臺灣常用詞彙安全轉換表。"""
    if not _HAS_CJK_RE.search(text):
        return text
    for src, tgt in _MAINLAND_TO_TW_TERMS:
        if src != tgt and src in text:
            text = text.replace(src, tgt)
    return text


def _apply_punctuation(text: str) -> str:
    """規範中文語境中的全形標點與刪節號。"""
    if not _HAS_CJK_RE.search(text):
        return text
    text = _ELLIPSIS_RE.sub("……", text)
    text = _CJK_COMMA_RE.sub(r"\1，", text)
    text = _CJK_SEMICOLON_RE.sub(r"\1；", text)
    text = _CJK_EXCLAM_RE.sub(r"\1！", text)
    text = _CJK_QUEST_RE.sub(r"\1？", text)
    text = _CJK_COLON_RE.sub(r"\1：", text)
    # 清除全形標點前後多餘的半形空白
    text = re.sub(r"[ \t]+([，。、；：！？）」』】])", r"\1", text)
    text = re.sub(r"([（「『【])[ \t]+", r"\1", text)
    return text


def _apply_cjk_latin_spacing(text: str) -> str:
    """於中文字與英文字母／數字之間加入單一半形空白。"""
    if not _HAS_CJK_RE.search(text):
        return text
    text = _CJK_TO_LATIN_RE.sub(r"\1 \2", text)
    text = _LATIN_TO_CJK_RE.sub(r"\1 \2", text)
    text = _CJK_PERCENT_RE.sub(r"\1 \2", text)
    return text


def localize_taiwan_text(text: str, options: LocalizationOptions | None = None) -> str:
    """對含行內佔位符的譯文進行臺灣正體中文在地化後處理。

    嚴格保護 `<g id="N">`、`</g>`、`<x id="N"/>`、行內程式碼與 URL 不受更動。
    """
    if not text:
        return text
    opts = options or LocalizationOptions()

    segments = _PROTECTED_SEGMENT_RE.split(text)
    processed: list[str] = []
    for idx, seg in enumerate(segments):
        if idx % 2 == 1:
            # 受保護的標籤、行內碼或 URL，原封不動保留
            processed.append(seg)
            continue
        chunk = seg
        if opts.terminology_safeguard:
            chunk = _apply_terminology(chunk)
        if opts.taiwan_quotes:
            chunk = _apply_taiwan_quotes(chunk)
        if opts.normalize_punctuation:
            chunk = _apply_punctuation(chunk)
        if opts.cjk_latin_spacing:
            chunk = _apply_cjk_latin_spacing(chunk)
        processed.append(chunk)

    return "".join(processed)
