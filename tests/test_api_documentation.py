import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
API_EXAMPLES = ROOT / "docs" / "api_examples.md"
FINAL_REPORT = ROOT / "docs" / "coursepilot_project_journal(1).md"


def test_final_api_documentation_is_linked_and_complete() -> None:
    examples = API_EXAMPLES.read_text(encoding="utf-8")
    report = FINAL_REPORT.read_text(encoding="utf-8")

    expected_sections = [
        "## 1. General document ingestion",
        "## 2. Retrieve evidence",
        "## 3. Ask a grounded question",
        "## 4. Ask an unsupported question",
        "## 5. Ingest and query a DOCX",
            "## 6. Ingest and query a PPTX",
            "## 7. Ingest and query an image-only PDF",
            "## 8. Ingest and retrieve standalone PNG or JPEG content",
            "## 9. Ingest and query Arabic text",
            "## 10. Delete a document and repeat the deletion",
    ]

    for section in expected_sections:
        assert section in examples
    for endpoint in (
        "POST /ingest",
        "POST /retrieve",
        "POST /query",
        "DELETE /documents/{document_id}",
    ):
        assert endpoint in examples
    assert "curl.exe" in examples
    assert "dense_multi_backend_bge_common_rerank" in examples
    assert "coursepilot_documents_bge_m3" in examples
    for json_example in re.findall(
        r"```json\n(.*?)\n```",
        examples,
        flags=re.DOTALL,
    ):
        json.loads(json_example)
    assert r"C:\Users" not in examples
    assert 'course: "string"' not in examples
    assert "## API usage examples" in report
    assert "[complete API usage examples](api_examples.md)" in report
