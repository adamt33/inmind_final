"""Static contract tests for the isolated chatbot-ui delivery workflow."""

from __future__ import annotations

from pathlib import Path

import yaml


WORKFLOW = Path(".github/workflows/chatbot-ui-ci-cd.yml")
DOCKERFILE = Path("docker/chatbot-ui/Dockerfile")


def load_workflow() -> dict[str, object]:
    value = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert isinstance(value, dict)
    return value


def test_workflow_has_bounded_triggers_permissions_and_path_filters() -> None:
    workflow = load_workflow()
    triggers = workflow["on"]
    assert isinstance(triggers, dict)
    assert set(triggers) == {"pull_request", "push", "workflow_dispatch"}
    push = triggers["push"]
    assert isinstance(push, dict)
    assert push["branches"] == ["main"]
    assert push["tags"] == ["v*"]
    for event in ("pull_request", "push"):
        paths = triggers[event]["paths"]
        assert "docker/chatbot-ui/**" in paths
        assert "streamlit_app.py" in paths
        assert not any(path.startswith("evaluation/") for path in paths)
    assert workflow["permissions"] == {"contents": "read"}


def test_pull_requests_validate_but_cannot_reach_publish_job() -> None:
    workflow = load_workflow()
    jobs = workflow["jobs"]
    validate = jobs["validate"]
    publish = jobs["publish"]
    assert publish["needs"] == "validate"
    assert publish["if"] == "github.event_name != 'pull_request'"
    validate_text = str(validate)
    publish_text = str(publish)
    assert "pytest" in validate_text
    assert "pip check" in validate_text
    assert "docker/build-push-action@v6" in validate_text
    assert "docker/login-action@v3" not in validate_text
    assert "docker/login-action@v3" in publish_text
    assert "secrets.DOCKERHUB_USERNAME" in publish_text
    assert "secrets.DOCKERHUB_TOKEN" in publish_text


def test_smoke_test_is_health_only_and_always_cleans_up() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "/_stcore/health" in text
    assert "trap cleanup EXIT" in text
    assert 'docker rm -f "$CI_CONTAINER"' in text
    assert "COURSEPILOT_API_URL=http://127.0.0.1:8000" in text
    assert "Qdrant" not in text
    assert "Ollama" not in text


def test_publish_tags_are_secret_derived_and_versioned() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "secrets.DOCKERHUB_USERNAME" in text
    assert "secrets.DOCKERHUB_TOKEN" in text
    assert "coursepilot-chatbot-ui" in text
    assert "type=sha,prefix=sha-" in text
    assert "type=semver,pattern={{version}}" in text
    assert "value=latest" in text
    assert "github.ref == 'refs/heads/main'" in text
    assert "push: true" in text
    assert "ghcr.io" not in text
    assert "GITHUB_TOKEN" not in text


def test_chatbot_dockerfile_preserves_minimal_runtime_contract() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert text.startswith("FROM python:3.12-slim")
    assert "USER coursepilot" in text
    assert "EXPOSE 8501" in text
    assert "streamlit_app.py" in text
    assert "/_stcore/health" in text
    assert "--server.address=0.0.0.0" in text
    assert "COPY app /app/app" not in text
    assert "COPY app/streamlit_client.py /app/app/streamlit_client.py" in text
    assert "COPY app/exam_presentation.py /app/app/exam_presentation.py" in text
    for forbidden in ("COPY .env", "COPY data", "COPY evaluation", "COPY .git"):
        assert forbidden not in text
