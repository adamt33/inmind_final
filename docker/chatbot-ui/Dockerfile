FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /app

COPY docker/chatbot-ui/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && addgroup --system coursepilot \
    && adduser --system --ingroup coursepilot --home /home/coursepilot coursepilot

RUN mkdir -p /app/app/agents /app/app/core
COPY app/__init__.py /app/app/__init__.py
COPY app/streamlit_client.py /app/app/streamlit_client.py
COPY app/exam_contracts.py /app/app/exam_contracts.py
COPY app/exam_parts_contracts.py /app/app/exam_parts_contracts.py
COPY app/exam_presentation.py /app/app/exam_presentation.py
COPY app/scheduling_presentation.py /app/app/scheduling_presentation.py
COPY app/catalog.py /app/app/catalog.py
COPY app/core/__init__.py /app/app/core/__init__.py
COPY app/core/config.py /app/app/core/config.py
COPY app/course_skills.py /app/app/course_skills.py
COPY app/language_control.py /app/app/language_control.py
COPY app/observability.py /app/app/observability.py
COPY app/qdrant_connection.py /app/app/qdrant_connection.py
COPY app/session_plan_context.py /app/app/session_plan_context.py
COPY app/agents/__init__.py /app/app/agents/__init__.py
COPY app/agents/academic_rendering.py /app/app/agents/academic_rendering.py
COPY app/agents/concept_explainer.py /app/app/agents/concept_explainer.py
COPY app/agents/evidence_mode.py /app/app/agents/evidence_mode.py
COPY app/agents/exercise_generator.py /app/app/agents/exercise_generator.py
COPY app/agents/retrieval_specialist.py /app/app/agents/retrieval_specialist.py
COPY app/agents/scheduling_state.py /app/app/agents/scheduling_state.py
COPY app/agents/session_planner.py /app/app/agents/session_planner.py
COPY app/agents/state.py /app/app/agents/state.py
COPY streamlit_app.py /app/streamlit_app.py

USER coursepilot
EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"]

CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
