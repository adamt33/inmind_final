FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /app

COPY docker/agent-system-a/requirements.txt /tmp/requirements.txt
RUN apt-get update \
    && apt-get install --no-install-recommends -y libreoffice-impress \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && addgroup --system coursepilot \
    && adduser --system --ingroup coursepilot --home /home/coursepilot coursepilot

COPY app /app/app
COPY configs /app/configs

USER coursepilot
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "app.chat_api:app", "--host", "0.0.0.0", "--port", "8000"]
