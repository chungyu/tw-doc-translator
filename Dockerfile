# 臺灣正體中文無損文件翻譯引擎 Docker 映像檔
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TW_TRANSLATOR_CACHE_DB=/data/cache.sqlite3 \
    TW_TRANSLATOR_JOBS_DIR=/data/jobs

# 安裝 Noto CJK 臺灣正體中文字型（供 PDF 版面回填使用）與基礎憑證
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-noto-cjk \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && mkdir -p /data/jobs

EXPOSE 8765

# 預設啟動本機 Web UI；亦可透過 docker compose run 改執行 CLI 指令
CMD ["tw-translate", "web", "--host", "0.0.0.0", "--port", "8765"]
