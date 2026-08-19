FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /app

COPY docker/mcp-server/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && addgroup --system coursepilot \
    && adduser --system --ingroup coursepilot --home /home/coursepilot coursepilot

COPY app /app/app

USER coursepilot
EXPOSE 8002

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=3)"]

CMD ["python", "-m", "app.mcp_http_server"]
