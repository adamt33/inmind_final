FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /srv/tutor-connect

COPY services/tutor_connect/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY services/__init__.py /srv/tutor-connect/services/__init__.py
COPY services/tutor_connect /srv/tutor-connect/services/tutor_connect

RUN addgroup --system coursepilot \
    && adduser --system --ingroup coursepilot --home /home/coursepilot coursepilot

USER coursepilot

EXPOSE 8010

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=3)"]

CMD ["uvicorn", "services.tutor_connect.app.main:app", "--host", "0.0.0.0", "--port", "8010"]
