FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /bootstrap

COPY docker/qdrant-bootstrap/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && addgroup --system coursepilot \
    && adduser --system --ingroup coursepilot --home /home/coursepilot coursepilot

COPY app/__init__.py /bootstrap/app/__init__.py
COPY app/qdrant_connection.py /bootstrap/app/qdrant_connection.py
COPY app/qdrant_bootstrap.py /bootstrap/app/qdrant_bootstrap.py

USER coursepilot
ENTRYPOINT ["python", "-m", "app.qdrant_bootstrap"]
