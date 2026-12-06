# 臺灣正體中文無損文件翻譯引擎（`tw-doc-translator`）

使用最新官方 Google GenAI SDK（`google-genai >= 3.5.0` 與 **Interactions API**）自動將英文或其他外文文件翻譯成道地的**臺灣正體中文**，同時完整保留原書排版、圖片、內嵌字型、目錄（TOC）與內部超連結。

## 核心特色

- **最新官方 Interactions API 架構**：採用 `google-genai >= 3.5.0` GA 版本的 `client.aio.interactions.create` 與結構化 JSON Schema 輸出（`response_format`），預設搭配 `gemini-4-hydrogen`（支援自由切換 `gemini-4-neon`、`gemini-4-argon`、`gemini-4-carbon`、`gemini-3.5-flash-lite`），並可啟用章節級 `previous_interaction_id` 串接上下文與伺服器端快取。
- **六大文件格式無損解析與回寫**：
  - **EPUB**：直接操作 ZIP/OPF/NCX/EPUB3 Nav/XHTML，100% 保留 `mimetype`（無壓縮首項）、所有圖片、內嵌字型、CSS、SVG、目錄與內部錨點超連結，並自動更新語系為 `zh-TW`。
  - **DOCX**：直接操作 OOXML XML，自動合併 Word 碎裂文字 run，保留圖片（`w:drawing`）、內嵌字型、樣式表、表格、頁首頁尾、註腳、書籤與超連結，並補齊東亞字型提示。
  - **ODT**：遵循 ODF 規範保留 `mimetype`、`Pictures/`、`Fonts/`、目錄、書籤、超連結、圖框與註腳內文。
  - **PDF**：採用 PyMuPDF 透明遮罩（保留底圖、圖片與向量繪圖）搭配臺灣正體中文 Noto CJK 字型自動縮放回填，完整翻譯並保留書籤目錄與內部跳頁連結；雙語模式支援「原譯頁交錯」與「左右併排」。
  - **HTML / Markdown**：完整保留 CSS、`@font-face`、圖片、程式碼區塊（`<pre>`/`<code>`/圍欄碼）、LaTeX 公式、YAML Frontmatter、表格與連結 URL。
- **純臺灣正體中文 & 雙語對照雙模式**：一鍵切換純中文版或原文＋譯文雙語對照版（自動去除重複 HTML/書籤 ID，避免破壞內部連結）。
- **全書統一術語表（Glossary）**：翻譯前自動利用長上下文抽取人名、地名、專有名詞與語氣風格，亦支援先匯出 JSON 人工審訂後再套用。
- **道地臺灣正體中文在地化潤飾**：結合專業編輯提示詞與確定性後處理器（臺灣慣用語安全修正表、全形「」『』引號、全形標點、中英數字自動空格），同時嚴格保護行內標籤、程式碼與網址。
- **SQLite 斷點續傳與翻譯快取**：長篇書籍若因網路或額度中斷，再次執行即可自動命中快取無縫接續，不浪費任何 Token。
- **CLI + 本機 Web UI 雙介面**：同時提供 `tw-translate` 命令列工具與 FastAPI + SSE 即時進度網頁介面。

## 安裝方式

```bash
cd /home/chungyu/.gemini/antigravity/scratch/tw-doc-translator
source .venv/bin/activate
pip install -e .
```

設定 Gemini API 金鑰（可複製 `.env.example` 為 `.env` 或直接匯出環境變數）：

```bash
export GEMINI_API_KEY="你的_GEMINI_API_金鑰"
```

## CLI 命令列使用方式

### 1. 翻譯單份文件

```bash
# 純臺灣正體中文版（預設模型 gemini-4-hydrogen）
tw-translate translate book.epub

# 雙語對照版 + 指定輸出檔名 + 匯出自動抽取的術語表
tw-translate translate paper.pdf -o paper_bilingual.pdf --mode bilingual --export-glossary glossary.json

# 使用 Gemini 4 Neon 精譯 + 啟用 Interactions API 章節上下文串接
tw-translate translate novel.epub -m gemini-4-neon --chain-context

# 翻譯 DOCX / ODT / HTML / Markdown
tw-translate translate report.docx --mode zh-tw
tw-translate translate manual.odt --mode bilingual
tw-translate translate guide.md --mode zh-tw
```

### 2. 先抽取術語表，人工審訂後再翻譯

```bash
tw-translate glossary book.epub -o glossary.json
# 編輯 glossary.json 後套用翻譯：
tw-translate translate book.epub --glossary glossary.json
```

### 3. 檢視文件結構（不耗費 API Token）

```bash
tw-translate inspect book.epub
```

### 4. 批次翻譯整個資料夾

```bash
tw-translate batch ./books_in -o ./books_out --mode zh-tw --recursive
```

### 5. 簡體中文轉臺灣正體中文（支援 AI 精校與免 API Key 離線極速 OpenCC）

```bash
# 方式 A：離線極速 OpenCC（s2twp，免 API Key、零費用、一本書秒轉完成，完整保留原書排版／圖片／目錄）
tw-translate s2tw book_sc.epub -o book_tw.epub

# 批次將整個資料夾的簡體中文書離線無損轉臺灣正體
tw-translate batch ./sc_books -o ./tw_books --engine opencc

# 方式 B：Gemini AI 簡轉臺深度語意在地化（專屬簡轉臺提示詞，處理複雜語境與一簡對多繁）
tw-translate translate book_sc.epub --source-lang "Simplified Chinese" -m gemini-3.5-flash-lite --thinking-level minimal
```

### 6. 全書臺灣正體品質健檢與局部自動修復（不重翻整本書）

```bash
# 免 API Key 全書健檢（檢查殘留簡體字、大陸用語、漏譯外文、標點與術語一致）
tw-translate audit book_zh-TW.epub --glossary glossary.json

# 只針對問題段落自動修復（opencc 免金鑰秒修，或 --engine gemini 補譯漏譯外文段）
tw-translate repair book_zh-TW.epub -o book_zh-TW_fixed.epub --engine opencc
```

### 7. 自主翻譯總編 Agent（Interactions API Function Calling）

```bash
# 單次自然語言目標：自動偵測語系、選引擎、翻譯、健檢並局部修復
tw-translate agent "幫我掃描 ./books，把簡體 EPUB 離線轉成臺灣正體並健檢修復"

# 進入多輪互動式總編對話模式
tw-translate agent --dir ./books
```

### 8. 啟動標準 MCP Server（讓 Antigravity / Claude 等外部 Agent 直接呼叫）

```bash
tw-translate mcp
```

MCP 用戶端掛載設定範例（`mcp_config.json`）：

```json
{
  "mcpServers": {
    "tw-doc-translator": {
      "command": "/path/to/.venv/bin/tw-translate",
      "args": ["mcp"],
      "env": {
        "GEMINI_API_KEY": "您的_GEMINI_API_金鑰"
      }
    }
  }
}
```

### 9. 啟動本機 Web 視覺化介面（含 Agent 對話助理與一鍵健檢修復）

```bash
tw-translate web --port 8765
# 接著於瀏覽器開啟 http://127.0.0.1:8765
```

## 跨機器分享與部署

### 1. 使用單一 `.whl` 安裝檔（最簡便，無需複製專案原始碼）

```bash
pip install dist/tw_doc_translator-1.0.0-py3-none-any.whl
tw-translate web --port 8765
```

### 2. 使用 Docker Compose 一鍵部署（自帶臺灣正體中文 Noto CJK 字型）

```bash
cp .env.example .env
# 編輯 .env 填入 GEMINI_API_KEY（或留空於網頁介面輸入）
docker compose up -d --build
# 開啟瀏覽器造訪 http://localhost:8765
```

若要於容器內使用 CLI 翻譯 `./books/` 中的文件：

```bash
docker compose run --rm tw-translator tw-translate translate /books/sample.epub --mode bilingual
```

### 3. Linux 伺服器翻譯 PDF 字型提示

Windows（微軟正黑體）與 macOS（蘋方體）已內建正體中文字型；若在未裝中文字型的 Linux 主機直接以 Python 執行 PDF 翻譯，建議安裝：

```bash
sudo apt install -y fonts-noto-cjk
```

## 執行自動化測試

```bash
pytest -v
```
