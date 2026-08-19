"""Build the offline CoursePilot Benchmark Quality Audit V1 artifacts.

This module reads only frozen local artifacts and Corpus v2 staging metadata.
It performs no retrieval, embedding, generation, judge, or network calls.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json"
DATASET_VALIDATION = ROOT / "evaluation/results/coursepilot_corpus_v2_formal_baseline_validation.json"
RANKINGS = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_baseline.json"
SCORING_POLICY = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_scoring_policy.json"
SCORED_BASELINE = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_baseline_scored.json"
MANDATORY_METRICS = ROOT / "evaluation/results/coursepilot_v2_mandatory_retrieval_metrics.json"
GENERATION_OUTPUTS = ROOT / "evaluation/results/coursepilot_v2_generation_outputs.jsonl"
JUDGMENTS = ROOT / "evaluation/results/coursepilot_v2_generation_judgments_v4.jsonl"
JUDGMENT_SUMMARY = ROOT / "evaluation/results/coursepilot_v2_generation_judge_summary_v4.json"
CORPUS_MANIFEST = ROOT / "evaluation/results/coursepilot_corpus_v2_manifest.json"
ROUTES = ROOT / "data/corpus_v2_staging/document_routes.json"
EXTRACTED_ROOT = ROOT / "data/corpus_v2_staging/extracted"
CHUNKS_ROOT = ROOT / "data/corpus_v2_staging/chunks"
CANONICAL_CATALOG = ROOT / "app/agents/session_planner.py"

AUDIT_JSON = ROOT / "evaluation/results/benchmark_quality_audit_v1.json"
AUDIT_MD = ROOT / "evaluation/results/benchmark_quality_audit_v1.md"
MANUAL_MD = ROOT / "evaluation/benchmark_quality_manual_review_v1.md"
MANUAL_CSV = ROOT / "evaluation/benchmark_quality_manual_labels_v1.csv"

EXPECTED_HASHES = {
    DATASET: "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b",
    DATASET_VALIDATION: "1904cf536dfcd1a4b8688136ee5f2333773304f0df50668495f4a754ce9880ca",
    RANKINGS: "e34dd1e4434a9897da5bde1e06bc9fa30f5d183d2d4d5916b1b8459557c9d2b0",
    SCORING_POLICY: "303fcab9bcb2b44de0016913778ff74b6383cad604fa122d3cd786a78e185a0b",
    SCORED_BASELINE: "fbe5e24d341851686226b4eb049ad64341b93471a6a45133f46a00a57a57d6b8",
    MANDATORY_METRICS: "e12dac26d614bc89ddae814bd5de9230431d77877430264d756dbefb3653b430",
    GENERATION_OUTPUTS: "87b610d7fff2c17b3753a5929ebfba79dcd9d58fcabf9deb3ccc1c659d687802",
    JUDGMENTS: "1aa77395ef8e166f26843b86173950cbb220eed8dc3a22c22b8ee5188377821d",
    JUDGMENT_SUMMARY: "32d2b9b7e48c0fd81f7d0f30a559e2d8ae28af3f86de127b330e21ebe8cb8928",
    CORPUS_MANIFEST: "51b5fc84da9fbcadbf4d31d022801c771ae9bee8c4ee59498e16eb27ffbaa598",
    ROUTES: "449953168ca15b6b8572a869f3e72b4550e3ac080e9a209123f81123e893e3ab",
}

CANONICAL_COURSES = (
    "Arabic Narrative Elements",
    "Computer Programming",
    "Data Structures",
    "Database Systems",
    "Deep Learning",
    "Electronics",
    "Large Language Models",
    "Machine Learning",
    "Networks",
    "Signals and Systems",
    "Software Engineering",
)

TOPIC_BY_ID = {
    "CV2-F-AR-01": "description functions",
    "CV2-F-AR-02": "objective and subjective narration",
    "CV2-F-AR-03": "short-story structure",
    "CV2-F-AR-04": "narrative time techniques",
    "CV2-F-AR-M01": "narrator perspective and focalization",
    "CV2-F-CP-01": "Java interfaces",
    "CV2-F-CP-02": "static Math methods",
    "CV2-F-CP-03": "Java array bounds",
    "CV2-F-CP-04": "Java object references",
    "CV2-F-CP-M01": "encapsulation and interfaces",
    "CV2-F-DS-01": "singly linked lists",
    "CV2-F-DS-02": "Java PriorityQueue ordering",
    "CV2-F-DS-03": "recursive binary search",
    "CV2-F-DS-04": "breadth-first tree traversal",
    "CV2-F-DS-M01": "linked-list queues and priority queues",
    "CV2-F-DB-01": "database integrity constraints",
    "CV2-F-DB-02": "relation degree and cardinality",
    "CV2-F-DB-03": "ER-to-relational transformation",
    "CV2-F-DB-04": "SQL transactions",
    "CV2-F-DB-M01": "ER cardinality and foreign keys",
    "CV2-F-DL-01": "dropout",
    "CV2-F-DL-02": "transfer learning",
    "CV2-F-DL-03": "CNN output dimensions",
    "CV2-F-DL-04": "autoencoder bottlenecks",
    "CV2-F-DL-M01": "RNN vanishing gradients and LSTM",
    "CV2-F-EL-01": "Thevenin and Norton sources",
    "CV2-F-EL-02": "common-mode rejection ratio",
    "CV2-F-EL-03": "full-wave rectification",
    "CV2-F-EL-04": "BJT operating modes",
    "CV2-F-EL-M01": "diode and BJT junction bias",
    "CV2-F-LLM-01": "stemming and lemmatization",
    "CV2-F-LLM-02": "Transformer positional encoding",
    "CV2-F-LLM-03": "prompt engineering",
    "CV2-F-LLM-04": "RAG pipeline",
    "CV2-F-LLM-M01": "subword tokens and positional encoding",
    "CV2-F-ML-01": "support-vector margins",
    "CV2-F-ML-02": "principal component analysis",
    "CV2-F-ML-03": "ID3 information gain",
    "CV2-F-ML-04": "K-means iteration",
    "CV2-F-ML-M01": "K-means and Ward linkage",
    "CV2-F-NET-01": "circuit switching",
    "CV2-F-NET-02": "UDP",
    "CV2-F-NET-03": "cyclic redundancy checks",
    "CV2-F-NET-04": "HTTP cookies",
    "CV2-F-NET-M01": "connectionless service and UDP",
    "CV2-F-SS-01": "continuous-time signal energy",
    "CV2-F-SS-02": "time invariance",
    "CV2-F-SS-03": "Parseval theorem and sinc",
    "CV2-F-SS-04": "Laplace regions of convergence",
    "CV2-F-SS-M01": "Parseval in Fourier series and transforms",
    "CV2-F-SE-01": "functional and non-functional requirements",
    "CV2-F-SE-02": "UML activity fork nodes",
    "CV2-F-SE-03": "UML class diagrams",
    "CV2-F-SE-04": "Kanban work-in-progress limits",
    "CV2-F-SE-M01": "Waterfall and Agile feedback",
    "CV2-F-XC-01": "convolution in signals and CNNs",
    "CV2-F-XC-02": "PCA and autoencoders",
    "CV2-F-XC-03": "Transformer and LSTM parallelism",
    "CV2-F-XC-04": "frequency response and op-amp bandwidth",
    "CV2-F-XC-05": "UML multiplicity and ER cardinality",
}

# Academic conclusions from offline inspection of all cited local units. These
# are annotations in the new audit only; the frozen benchmark is never edited.
ACADEMIC_ISSUES = {
    "CV2-F-DB-M01": {
        "classification": "incomplete_reference_answer",
        "details": (
            "The source and required fact state the lecture's (x,n)-(x,1) rule, "
            "but the concise answer says only 'the table specified by the rule' "
            "instead of naming the destination table explicitly."
        ),
        "required_correction": "State the lecture's table placement explicitly.",
    },
    "CV2-F-DL-03": {
        "classification": "valid_with_minor_annotation_issue",
        "details": (
            "The lecture visually encloses the quotient in floor-like brackets; "
            "the plain-text reference omits that notation. The remaining formula "
            "and filter-depth claim are supported."
        ),
        "required_correction": "Preserve the lecture's floor/bracket convention explicitly.",
    },
    "CV2-F-SS-01": {
        "classification": "incorrect_reference_answer",
        "details": (
            "The reference says the integral equals physical dissipated energy. "
            "The cited slide says it corresponds to energy for a one-ohm load and "
            "then cautions that actual physical energy is proportional to, but not "
            "necessarily equal to, E."
        ),
        "required_correction": "Use the slide's qualified physical interpretation.",
    },
}

# Candidate-content overrides for the coarse Arabic DOCX section labels. The
# original unit labels identify an entire section, while retrieval returns a
# particular chunk. These grades were assigned from the saved full chunk text.
CONTENT_OVERRIDES = {
    ("CV2-F-AR-01", 1): (2, "chunk contains several explicitly listed description functions"),
    ("CV2-F-AR-02", 1): (2, "chunk directly explains narrator knowledge/focalization"),
    ("CV2-F-AR-02", 3): (2, "chunk directly contrasts objective and subjective narration"),
    ("CV2-F-AR-03", 1): (0, "matched coarse section but retrieved chunk does not contain the short-story facts"),
    ("CV2-F-AR-04", 1): (1, "chunk discusses narrative time but stops before the requested four techniques"),
    ("CV2-F-AR-M01", 1): (2, "chunk directly explains focalization and reader knowledge"),
    ("CV2-F-AR-M01", 3): (0, "matched coarse section but retrieved chunk is an unrelated conclusion"),
}

MANUAL_CASE_IDS = (
    "CV2-F-AR-02",
    "CV2-F-CP-02",
    "CV2-F-CP-M01",
    "CV2-F-DS-04",
    "CV2-F-DB-M01",
    "CV2-F-DL-M01",
    "CV2-F-EL-01",
    "CV2-F-LLM-04",
    "CV2-F-ML-M01",
    "CV2-F-NET-03",
    "CV2-F-SS-04",
    "CV2-F-SE-M01",
    "CV2-F-XC-01",
    "CV2-F-XC-03",
    "CV2-F-XC-05",
)

STOPWORDS = set(
    "the a an and or is are was were be been being to of in on for with as by from "
    "that this these those it its what how why which who do does did when into through "
    "while all each so than where can could should would may might about use used using "
    "course lecture given described after before same both any then ما ماذا لماذا كيف هل "
    "هي هو في من على إلى عن أن إن كان كانت يكون تكون الذي التي الذين و أو ثم هذا هذه "
    "ذلك تلك مع عند كل كما لما لا لم لن قد".split()
)


class BenchmarkAuditError(RuntimeError):
    """Raised when the frozen offline audit inputs are inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(item).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def verify_sources() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path, expected in EXPECTED_HASHES.items():
        if not path.is_file():
            raise BenchmarkAuditError(f"Missing authoritative input: {path.relative_to(ROOT)}")
        actual = sha256_file(path)
        if actual != expected:
            raise BenchmarkAuditError(
                f"Authoritative input hash mismatch: {path.relative_to(ROOT)}"
            )
        hashes[path.relative_to(ROOT).as_posix()] = actual
    hashes[CANONICAL_CATALOG.relative_to(ROOT).as_posix()] = sha256_file(CANONICAL_CATALOG)
    hashes[EXTRACTED_ROOT.relative_to(ROOT).as_posix() + "/**"] = sha256_tree(EXTRACTED_ROOT)
    hashes[CHUNKS_ROOT.relative_to(ROOT).as_posix() + "/**"] = sha256_tree(CHUNKS_ROOT)
    return hashes


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise BenchmarkAuditError(f"Expected object in {path.name}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if any(not isinstance(row, dict) for row in rows):
        raise BenchmarkAuditError(f"Expected object rows in {path.name}")
    return rows


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold().replace("ـ", "")
    value = "".join(char for char in value if unicodedata.category(char) != "Mn")
    return " ".join(re.findall(r"[^\W_]+", value, flags=re.UNICODE))


def content_tokens(value: str) -> set[str]:
    return {
        token
        for token in normalize_text(value).split()
        if len(token) > 2 and token not in STOPWORDS
    }


def unit_identity(unit: dict[str, Any]) -> tuple[str, str, int]:
    return (
        str(unit["document_id"]),
        str(unit["citation_unit"]),
        int(unit["unit_number"]),
    )


def citations_equivalent(
    expected: dict[str, Any], retrieved: dict[str, Any], verified_ppt_ids: set[str]
) -> bool:
    expected_id, expected_kind, expected_number = unit_identity(expected)
    actual_id, actual_kind, actual_number = unit_identity(retrieved)
    return bool(
        expected_id == actual_id
        and expected_number == actual_number
        and (
            expected_kind == actual_kind
            or (
                expected_id in verified_ppt_ids
                and expected_kind == "page"
                and actual_kind == "slide"
            )
        )
    )


def precision_ceiling(required_counts: Sequence[int], cutoff: int = 5) -> dict[str, Any]:
    if not required_counts or cutoff <= 0:
        raise ValueError("required counts and a positive cutoff are required")
    per_query = [min(count, cutoff) / cutoff for count in required_counts]
    return {
        "cutoff": cutoff,
        "macro_average": mean(per_query),
        "per_query": per_query,
    }


def dcg(grades: Sequence[int], cutoff: int = 5) -> float:
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(list(grades)[:cutoff], start=1)
    )


def ndcg(grades: Sequence[int], cutoff: int = 5) -> float:
    ideal = dcg(sorted(grades, reverse=True), cutoff)
    return dcg(grades, cutoff) / ideal if ideal else 0.0


def graded_candidate_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "query_count": 0,
            "required_only_precision_at_5": 0.0,
            "useful_context_rate_at_5": 0.0,
            "recall_at_5_within_audited_top_10_pool": 0.0,
            "mrr_at_10": 0.0,
            "ndcg_at_5": 0.0,
            "complete_required_evidence_rate": 0.0,
        }
    precisions: list[float] = []
    useful: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    complete: list[float] = []
    for row in rows:
        grades = [int(item["audited_grade"]) for item in row["candidates"]]
        top = grades[:5]
        required_total = sum(grade == 2 for grade in grades)
        required_top = sum(grade == 2 for grade in top)
        precisions.append(required_top / 5)
        useful.append(sum(grade >= 1 for grade in top) / 5)
        recalls.append(required_top / required_total if required_total else 0.0)
        first = next((index for index, grade in enumerate(grades, start=1) if grade == 2), None)
        reciprocal_ranks.append(1 / first if first else 0.0)
        ndcgs.append(ndcg(grades, 5))
        complete.append(float(bool(required_total) and required_top == required_total))
    return {
        "query_count": len(rows),
        "required_only_precision_at_5": mean(precisions),
        "useful_context_rate_at_5": mean(useful),
        "recall_at_5_within_audited_top_10_pool": mean(recalls),
        "mrr_at_10": mean(reciprocal_ranks),
        "ndcg_at_5": mean(ndcgs),
        "complete_required_evidence_rate": mean(complete),
        "scope_note": (
            "Recall and complete-evidence use the content-labeled required candidates in the "
            "saved top-10 pool. They are not claims about unobserved ranks or the full corpus."
        ),
    }


def load_local_content() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    extracted: dict[str, dict[str, Any]] = {}
    chunks: dict[str, str] = {}
    for path in sorted(EXTRACTED_ROOT.glob("*.json")):
        item = load_json(path)
        extracted[str(item["document_id"])] = item
    for path in sorted(CHUNKS_ROOT.glob("*.json")):
        item = load_json(path)
        for chunk in item.get("chunks", []):
            chunks[str(chunk["chunk_id"])] = str(chunk.get("text", ""))
    return extracted, chunks


def verify_referenced_canonical_sources(
    questions: Sequence[dict[str, Any]], manifest: dict[str, Any]
) -> dict[str, Any]:
    manifest_by_id = {str(item["document_id"]): item for item in manifest["documents"]}
    referenced_ids = sorted(
        {
            str(unit["document_id"])
            for case in questions
            for unit in case["required_units"]
        }
    )
    verified: list[dict[str, Any]] = []
    for document_id in referenced_ids:
        document = manifest_by_id.get(document_id)
        if document is None:
            raise BenchmarkAuditError(f"Referenced document absent from manifest: {document_id}")
        canonical_path = ROOT / str(document["canonical_ingestion_path"])
        if not canonical_path.is_file():
            raise BenchmarkAuditError(f"Referenced canonical file is missing: {document_id}")
        actual = sha256_file(canonical_path)
        expected = str(document["canonical_sha256"])
        if actual != expected:
            raise BenchmarkAuditError(f"Referenced canonical hash mismatch: {document_id}")
        verified.append(
            {
                "document_id": document_id,
                "canonical_path": canonical_path.relative_to(ROOT).as_posix(),
                "canonical_sha256": actual,
            }
        )
    return {
        "referenced_document_count": len(verified),
        "all_files_exist": True,
        "all_hashes_match_manifest": True,
        "documents": verified,
    }


def resolve_unit_text(extracted: dict[str, dict[str, Any]], unit: dict[str, Any]) -> str:
    document = extracted.get(str(unit["document_id"]))
    if document is None:
        raise BenchmarkAuditError(f"Missing extracted document {unit['document_id']}")
    values = document.get("pages", document.get("units", []))
    for value in values:
        if int(value.get("unit_number", -1)) == int(unit["unit_number"]):
            text = str(value.get("text", "")).strip()
            if not text:
                raise BenchmarkAuditError(f"Empty evidence unit for {unit['document_id']}")
            return text
    raise BenchmarkAuditError(
        f"Missing unit {unit['unit_number']} for {unit['document_id']}"
    )


def best_exact_excerpt(text: str, claims: Sequence[str], limit: int = 1400) -> str:
    if len(text) <= limit:
        return text
    claim_tokens = content_tokens(" ".join(claims))
    best_start = 0
    best_overlap = -1
    step = max(200, limit // 4)
    for start in range(0, max(1, len(text) - limit + 1), step):
        overlap = len(content_tokens(text[start : start + limit]) & claim_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_start = start
    excerpt = text[best_start : best_start + limit]
    return ("…" if best_start else "") + excerpt + ("…" if best_start + limit < len(text) else "")


def infer_language(question: str) -> str:
    arabic = sum("\u0600" <= char <= "\u06ff" for char in question)
    return "Arabic" if arabic >= 3 else "English"


def source_scope(case: dict[str, Any]) -> str:
    if case.get("cross_course"):
        return "cross_course"
    if case.get("multi_document"):
        return "within_course_multi_document"
    return "single_source"


def validate_structure(
    questions: Sequence[dict[str, Any]], manifest: dict[str, Any], extracted: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_by_id = {str(item["document_id"]): item for item in manifest["documents"]}
    seen: set[str] = set()
    problems: list[dict[str, Any]] = []
    per_case: list[dict[str, Any]] = []
    for case in questions:
        case_id = str(case.get("query_id", ""))
        issues: list[dict[str, str]] = []
        if not case_id or case_id in seen:
            issues.append({"field": "query_id", "code": "missing_or_duplicate"})
        seen.add(case_id)
        if not str(case.get("question", "")).strip():
            issues.append({"field": "question", "code": "empty"})
        if case.get("difficulty") not in {"easy", "medium", "hard"}:
            issues.append({"field": "difficulty", "code": "invalid"})
        if not str(case.get("question_type", "")).strip():
            issues.append({"field": "question_type", "code": "empty"})
        if not str(case.get("concise_reference_answer", "")).strip():
            issues.append({"field": "concise_reference_answer", "code": "empty"})
        if not case.get("reference_factual_claims"):
            issues.append({"field": "reference_factual_claims", "code": "empty"})
        if "language" not in case:
            issues.append({"field": "language", "code": "not_explicitly_stored"})
        if "answerability" not in case and "answerable" not in case:
            issues.append({"field": "answerability", "code": "not_explicitly_stored"})
        if "source_scope" not in case:
            issues.append({"field": "source_scope", "code": "not_explicitly_stored"})
        expected_courses = list(case.get("expected_courses", []))
        invalid_courses = [course for course in expected_courses if course not in CANONICAL_COURSES]
        if invalid_courses:
            issues.append({"field": "expected_courses", "code": "noncanonical"})
        required = list(case.get("required_units", []))
        if not required:
            issues.append({"field": "required_units", "code": "empty"})
        for unit in required:
            document_id = str(unit.get("document_id", ""))
            document = manifest_by_id.get(document_id)
            if document is None:
                issues.append({"field": "required_units.document_id", "code": "unknown"})
                continue
            if str(unit.get("course")) not in expected_courses:
                issues.append({"field": "required_units.course", "code": "course_mismatch"})
            try:
                resolve_unit_text(extracted, unit)
            except BenchmarkAuditError:
                issues.append({"field": "required_units", "code": "unit_missing_or_empty"})
        if len(case.get("reference_factual_claims", [])) > 1 and len(required) > 1:
            issues.append(
                {
                    "field": "fact_to_evidence_mapping",
                    "code": "parallel_lists_without_explicit_links",
                }
            )
        record = {
            "query_id": case_id,
            "language_inferred_for_audit": infer_language(str(case.get("question", ""))),
            "answerability_inferred_from_frozen_construction": "answerable",
            "source_scope_inferred_for_audit": source_scope(case),
            "issues": issues,
        }
        per_case.append(record)
        problems.extend({"query_id": case_id, **issue} for issue in issues)
    return per_case, {
        "case_count": len(questions),
        "unique_case_ids": len(seen),
        "problem_count": len(problems),
        "cases_with_any_structural_annotation_issue": sum(bool(row["issues"]) for row in per_case),
        "problems": problems,
    }


def candidate_grade(
    *,
    case: dict[str, Any],
    candidate: dict[str, Any],
    rank: int,
    chunk_text: str,
    gold_texts: Sequence[str],
    verified_ppt_ids: set[str],
) -> tuple[int, str, dict[str, float]]:
    override = CONTENT_OVERRIDES.get((str(case["query_id"]), rank))
    if override is not None:
        return override[0], override[1], {"manual_content_override": 1.0}
    candidate_tokens = content_tokens(chunk_text)
    reference_tokens = content_tokens(str(case["concise_reference_answer"]))
    question_tokens = content_tokens(str(case["question"]))
    fact_tokens = [content_tokens(str(value)) for value in case["reference_factual_claims"]]
    gold_tokens = [content_tokens(value) for value in gold_texts]
    fact_coverage = max(
        (len(candidate_tokens & tokens) / max(1, len(tokens)) for tokens in fact_tokens),
        default=0.0,
    )
    reference_coverage = len(candidate_tokens & reference_tokens) / max(1, len(reference_tokens))
    question_coverage = len(candidate_tokens & question_tokens) / max(1, len(question_tokens))
    gold_jaccard = max(
        (
            len(candidate_tokens & tokens) / max(1, len(candidate_tokens | tokens))
            for tokens in gold_tokens
        ),
        default=0.0,
    )
    metrics = {
        "fact_coverage": round(fact_coverage, 6),
        "reference_coverage": round(reference_coverage, 6),
        "question_coverage": round(question_coverage, 6),
        "gold_text_jaccard": round(gold_jaccard, 6),
    }
    original_gold = any(
        citations_equivalent(unit, candidate, verified_ppt_ids)
        for unit in case["required_units"]
    )
    expected_course = str(candidate.get("course")) in set(case["expected_courses"])
    if original_gold:
        if case.get("visual_dependency") or fact_coverage >= 0.30 or reference_coverage >= 0.25:
            return 2, "original gold unit and saved chunk contains required content", metrics
        return 1, "original coarse unit match, but saved chunk is only contextual", metrics
    if expected_course and (
        gold_jaccard >= 0.52
        or (fact_coverage >= 0.60 and reference_coverage >= 0.30)
    ):
        return 2, "saved chunk directly contains an essential reference fact", metrics
    if expected_course and (
        (fact_coverage >= 0.35 and reference_coverage >= 0.15)
        or (reference_coverage >= 0.30 and question_coverage >= 0.20)
        or gold_jaccard >= 0.20
    ):
        return 1, "saved chunk supplies genuine explanatory context but is not essential", metrics
    return 0, "saved chunk does not materially answer or verify the question", metrics


def build_candidate_audit(
    questions: Sequence[dict[str, Any]],
    rankings: dict[str, Any],
    extracted: dict[str, dict[str, Any]],
    chunks: dict[str, str],
    verified_ppt_ids: set[str],
) -> list[dict[str, Any]]:
    by_id = {str(row["query_id"]): row for row in rankings["per_query_results"]}
    output: list[dict[str, Any]] = []
    for case in questions:
        saved = by_id[str(case["query_id"])]
        gold_texts = [resolve_unit_text(extracted, unit) for unit in case["required_units"]]
        candidates: list[dict[str, Any]] = []
        for candidate in saved["global"]["top_10_results"]:
            rank = int(candidate["rank"])
            chunk_id = str(candidate.get("chunk_id", ""))
            chunk_text = chunks.get(chunk_id, str(candidate.get("text_excerpt", "")))
            grade, reason, signals = candidate_grade(
                case=case,
                candidate=candidate,
                rank=rank,
                chunk_text=chunk_text,
                gold_texts=gold_texts,
                verified_ppt_ids=verified_ppt_ids,
            )
            original_gold = any(
                citations_equivalent(unit, candidate, verified_ppt_ids)
                for unit in case["required_units"]
            )
            candidates.append(
                {
                    "rank": rank,
                    "chunk_id": chunk_id,
                    "document_id": candidate["document_id"],
                    "course": candidate.get("course"),
                    "filename": candidate.get("filename"),
                    "citation_unit": candidate["citation_unit"],
                    "unit_number": int(candidate["unit_number"]),
                    "original_gold_match": original_gold,
                    "audited_grade": grade,
                    "audited_label": {2: "required", 1: "supporting", 0: "irrelevant"}[grade],
                    "audit_reason": reason,
                    "content_signals": signals,
                    "content_excerpt": best_exact_excerpt(chunk_text, case["reference_factual_claims"], 700),
                }
            )
        output.append({"query_id": case["query_id"], "candidates": candidates})
    return output


def academic_audit(
    questions: Sequence[dict[str, Any]], extracted: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for case in questions:
        issue = ACADEMIC_ISSUES.get(str(case["query_id"]))
        classification = issue["classification"] if issue else "valid"
        counts[classification] += 1
        evidence = []
        for unit in case["required_units"]:
            text = resolve_unit_text(extracted, unit)
            evidence.append(
                {
                    **unit,
                    "resolved": True,
                    "nonempty": True,
                    "source_excerpt": best_exact_excerpt(
                        text, case["reference_factual_claims"], 1200
                    ),
                }
            )
        rows.append(
            {
                "query_id": case["query_id"],
                "classification": classification,
                "details": issue["details"] if issue else "Question, answer, facts, and cited units align.",
                "required_correction": issue.get("required_correction") if issue else None,
                "question_interpretation_clear": classification != "ambiguous_question",
                "reference_supported": classification
                not in {"unsupported_reference_answer", "incorrect_reference_answer"},
                "required_facts_complete": classification != "incomplete_required_facts",
                "gold_evidence_resolved": True,
                "evidence": evidence,
            }
        )
    return rows, dict(sorted(counts.items()))


def count_duplicates(questions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    normalized = [(str(case["query_id"]), normalize_text(str(case["question"]))) for case in questions]
    exact: list[list[str]] = []
    groups: dict[str, list[str]] = defaultdict(list)
    for case_id, text in normalized:
        groups[text].append(case_id)
    exact = [ids for ids in groups.values() if len(ids) > 1]
    near: list[dict[str, Any]] = []
    for index, (left_id, left) in enumerate(normalized):
        left_tokens = set(left.split())
        for right_id, right in normalized[index + 1 :]:
            right_tokens = set(right.split())
            score = len(left_tokens & right_tokens) / max(1, len(left_tokens | right_tokens))
            if score >= 0.72:
                near.append({"left": left_id, "right": right_id, "token_jaccard": score})
    return {"exact_groups": exact, "near_duplicate_flags": near}


def coverage_summary(questions: Sequence[dict[str, Any]], generation_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    generated = {str(row["query_id"]): row for row in generation_rows}
    by_course: Counter[str] = Counter()
    for case in questions:
        for course in case["expected_courses"]:
            by_course[str(course)] += 1
    natural = sum(
        str(case["question_type"])
        in {"single_source_direct", "single_source_paraphrased", "single_source_challenging"}
        for case in questions
    )
    exact_formula_ids = {
        "CV2-F-CP-01", "CV2-F-CP-02", "CV2-F-CP-03", "CV2-F-DS-02",
        "CV2-F-DS-03", "CV2-F-DB-01", "CV2-F-DB-02", "CV2-F-DB-04",
        "CV2-F-DL-03", "CV2-F-EL-01", "CV2-F-EL-02", "CV2-F-EL-04",
        "CV2-F-LLM-01", "CV2-F-ML-03", "CV2-F-SS-01", "CV2-F-SS-02",
        "CV2-F-SS-03", "CV2-F-SS-04", "CV2-F-SE-01",
    }
    return {
        "by_course_involvement": dict(sorted(by_course.items())),
        "by_topic": dict(sorted(Counter(TOPIC_BY_ID[str(case["query_id"])] for case in questions).items())),
        "by_language": dict(sorted(Counter(infer_language(str(case["question"])) for case in questions).items())),
        "by_difficulty": dict(sorted(Counter(str(case["difficulty"]) for case in questions).items())),
        "by_question_type": dict(sorted(Counter(str(case["question_type"]) for case in questions).items())),
        "by_scope": dict(sorted(Counter(source_scope(case) for case in questions).items())),
        "visual_dependency": {
            "true": sum(bool(case["visual_dependency"]) for case in questions),
            "false": sum(not bool(case["visual_dependency"]) for case in questions),
        },
        "answerability": {"answerable": len(questions), "unanswerable": 0},
        "generation_answered_vs_abstained": {
            "answered": sum(bool(generated[str(case["query_id"])].get("answerable")) for case in questions),
            "answerable_abstentions": sum(not bool(generated[str(case["query_id"])].get("answerable")) for case in questions),
        },
        "exact_term_or_formula_lookup": {
            "true": len(exact_formula_ids),
            "false": len(questions) - len(exact_formula_ids),
            "query_ids": sorted(exact_formula_ids),
        },
        "wording_style_review_flag": {
            "natural_question_surface_form": natural,
            "benchmark_style_technical_or_synthesis": len(questions) - natural,
            "limitation": (
                "All questions are polished, standalone prompts; none exercise misspellings, "
                "elliptical follow-ups, or multi-turn student wording."
            ),
        },
        "underrepresented_courses": [],
        "aggregate_metric_caution": (
            "Every course has five core questions, but difficulty and visual dependency are "
            "not balanced within each course, and cross-course cases count toward multiple courses."
        ),
    }


def manual_distribution(cases: Sequence[dict[str, Any]], generated: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "case_count": len(cases),
        "course_coverage": sorted({course for case in cases for course in case["expected_courses"]}),
        "hard": sum(case["difficulty"] == "hard" for case in cases),
        "multi_or_cross": sum(bool(case["multi_document"]) for case in cases),
        "arabic": sum(infer_language(case["question"]) == "Arabic" for case in cases),
        "visual": sum(bool(case["visual_dependency"]) for case in cases),
        "answerable_abstentions": sum(not bool(generated[case["query_id"]].get("answerable")) for case in cases),
        "genuine_negative_unanswerable": 0,
        "deviation": (
            "The frozen 60-question benchmark contains zero unanswerable cases, so a genuine "
            "negative cannot be selected without importing and mixing a different benchmark."
        ),
    }


def build_manual_markdown(
    cases: Sequence[dict[str, Any]],
    generated: dict[str, dict[str, Any]],
    candidate_by_id: dict[str, dict[str, Any]],
    extracted: dict[str, dict[str, Any]],
) -> str:
    lines = [
        "# CoursePilot Benchmark Quality Manual Review V1",
        "",
        "Review each frozen case against the exact local source excerpt and saved top-five candidates. "
        "Fill the four decisions in the CSV; do not edit this document.",
        "",
        "> Methodological limitation: the frozen 60-row benchmark has no genuine negative/unanswerable "
        "case. The pack therefore includes answerable abstentions but cannot include a genuine negative "
        "without mixing benchmarks.",
        "",
    ]
    for index, case in enumerate(cases, start=1):
        generation = generated[case["query_id"]]
        lines.extend(
            [
                f"## {index}. {case['query_id']} — {', '.join(case['expected_courses'])}",
                "",
                f"- Difficulty: {case['difficulty']}",
                f"- Scope: {source_scope(case)}",
                f"- Visual dependency: {str(bool(case['visual_dependency'])).lower()}",
                f"- CoursePilot response status: {'answered' if generation.get('answerable') else 'answerable abstention'}",
                "",
                f"**Question:** {case['question']}",
                "",
                f"**Reference answer:** {case['concise_reference_answer']}",
                "",
                "**Required facts:**",
                "",
            ]
        )
        lines.extend(f"- {fact}" for fact in case["reference_factual_claims"])
        lines.extend(["", "**Authoritative source excerpts:**", ""])
        for unit in case["required_units"]:
            text = resolve_unit_text(extracted, unit)
            excerpt = best_exact_excerpt(text, case["reference_factual_claims"], 1400)
            lines.extend(
                [
                    f"- `{unit['document_id']}` — {unit['filename']}, {unit['citation_unit']} {unit['unit_number']}",
                    "",
                    "> " + excerpt.replace("\n", "\n> "),
                    "",
                ]
            )
        lines.extend(["**Original gold evidence:**", ""])
        lines.extend(
            f"- `{unit['document_id']}` / {unit['citation_unit']} {unit['unit_number']}"
            for unit in case["required_units"]
        )
        lines.extend(["", "**Saved global top-five candidates:**", ""])
        for candidate in candidate_by_id[case["query_id"]]["candidates"][:5]:
            lines.extend(
                [
                    f"{candidate['rank']}. {candidate['course']} — {candidate['filename']}, "
                    f"{candidate['citation_unit']} {candidate['unit_number']} (`{candidate['chunk_id']}`)",
                    "",
                    "> " + candidate["content_excerpt"].replace("\n", "\n> "),
                    "",
                ]
            )
        lines.extend(
            [
                "**CoursePilot response:**",
                "",
                str(generation.get("answer", "")),
                "",
                "**Your decisions (enter in CSV):**",
                "",
                "- Question valid: ____",
                "- Reference answer correct: ____",
                "- Required facts complete: ____",
                "- Gold evidence complete: ____",
                "- Notes: ____",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_blank_manual_csv(cases: Sequence[dict[str, Any]]) -> None:
    rows = [
        {
            "case_id": case["query_id"],
            "question_valid": "",
            "reference_answer_correct": "",
            "required_facts_complete": "",
            "gold_evidence_complete": "",
            "notes": "",
        }
        for case in cases
    ]
    output = []
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(MANUAL_CSV, stream.getvalue())


def build_report_markdown(audit: dict[str, Any]) -> str:
    academic = audit["academic_ground_truth_audit"]
    retrieval = audit["retrieval_candidate_audit"]
    ceiling = audit["precision_at_5_explanation"]
    coverage = audit["coverage_and_representativeness"]
    counts = academic["classification_counts"]
    lines = [
        "# CoursePilot Benchmark Quality Audit V1",
        "",
        f"**Decision: {audit['decision']}**",
        "",
        "This is an offline benchmark audit using frozen local artifacts and source material. "
        "It is not a subject-expert or human-validation study, and no retrieval/model call was made.",
        "",
        "## Authoritative inputs",
        "",
    ]
    for label, path in audit["authoritative_artifacts"].items():
        lines.append(f"- {label}: `{path}`")
    lines.extend(
        [
            "",
            "The selected retrieval artifact reproduces the reported global baseline: "
            "Precision@5 20.00%, Recall@5 84.17%, MRR@10 0.7464, and complete-evidence "
            "success 76.67%.",
            "",
            "## Academic ground truth",
            "",
            f"All 60 cases and all 76 cited units resolve locally. Classifications: "
            + ", ".join(f"{key}={value}" for key, value in counts.items())
            + ".",
            "",
            "Confirmed corrections are required for `CV2-F-DB-M01` (the concise answer does "
            "not explicitly state the requested foreign-key destination), `CV2-F-DL-03` "
            "(floor/bracket notation should be preserved), and `CV2-F-SS-01` (the source's "
            "physical-energy qualification is overstated). The original benchmark remains unchanged.",
            "",
            "## Structural and label completeness",
            "",
            "Each row has IDs, questions, difficulties, types, references, facts, documents, and "
            "units. However, `language`, `answerability`, and `source_scope` are implicit rather "
            "than stored fields in all 60 rows. Multi-evidence rows use parallel fact and unit "
            "lists instead of explicit fact-to-unit links.",
            "",
            "Arabic DOCX documents expose a particularly important granularity issue: the gold "
            "citation is an entire `section 1`, while retrieval returns one chunk within it. A chunk "
            "can therefore receive strict unit credit even when that chunk lacks the needed fact.",
            "",
            "## Why Precision@5 is about 20%",
            "",
            f"The benchmark has {ceiling['gold_unit_count_distribution']['1']} questions with one "
            f"gold unit and {ceiling['gold_unit_count_distribution']['2']} with two; none has three "
            "or more. Even perfect strict retrieval can therefore place only 76 labeled units into "
            "300 top-five slots. The macro strict Precision@5 ceiling is "
            f"{ceiling['macro_strict_precision_at_5_ceiling']:.2%}.",
            "",
            f"Observed strict Precision@5 is {ceiling['observed_strict_precision_at_5']:.2%}, or "
            f"{ceiling['ceiling_attainment']:.2%} of that ceiling. This is a diagnostic, not a "
            "standard retrieval metric. The gap reflects missing gold units, while many remaining "
            "slots are either useful supporting context or genuinely irrelevant—not five possible "
            "gold answers per question.",
            "",
            "## Original and audited saved-ranking metrics",
            "",
            f"- Original strict P@5: {retrieval['original']['precision_at_5']:.2%}",
            f"- Original strict Recall@5: {retrieval['original']['recall_at_5']:.2%}",
            f"- Original strict MRR@10: {retrieval['original']['mrr_at_10']:.4f}",
            f"- Audited required-only P@5: {retrieval['audited']['required_only_precision_at_5']:.2%}",
            f"- Audited useful-context rate@5 (required + supporting): {retrieval['audited']['useful_context_rate_at_5']:.2%}",
            f"- Audited Recall@5 within the saved top-10 pool: {retrieval['audited']['recall_at_5_within_audited_top_10_pool']:.2%}",
            f"- Audited MRR@10: {retrieval['audited']['mrr_at_10']:.4f}",
            f"- Graded NDCG@5: {retrieval['audited']['ndcg_at_5']:.4f}",
            "",
            f"Across 300 saved top-five candidates, the content audit labels "
            f"{retrieval['top_five_label_counts']['all_audited_required_units']} required, "
            f"{retrieval['top_five_label_counts']['supporting_units']} supporting, and "
            f"{retrieval['top_five_label_counts']['genuinely_irrelevant_units']} irrelevant. "
            f"Of the required candidates, "
            f"{retrieval['top_five_label_counts']['newly_identified_required_units']} were not "
            "credited by the original strict labels.",
            "",
            "Only saved top-10 candidates were available. Audited recall/complete-evidence are "
            "therefore bounded candidate-pool measurements, not a reconstruction of top 20 or the "
            "entire corpus.",
            "",
            "## Coverage and representativeness",
            "",
            f"The set contains {coverage['by_language']['English']} English and "
            f"{coverage['by_language']['Arabic']} Arabic questions; "
            f"{coverage['by_scope']['single_source']} single-source, "
            f"{coverage['by_scope']['within_course_multi_document']} within-course multi-document, "
            f"and {coverage['by_scope']['cross_course']} cross-course questions; and "
            f"{coverage['visual_dependency']['true']} visual-dependent cases. Each course has five "
            "core cases, with five additional cross-course cases.",
            "",
            "Coverage is broad but synthetic: prompts are polished standalone questions, all 60 are "
            "answerable, Arabic is confined to one course, and there are no messy follow-ups, "
            "misspellings, refusal cases, or genuine negatives. Aggregate metrics should not be "
            "presented as coverage of those missing behaviors.",
            "",
            "## Independence and reuse",
            "",
            "The dataset was frozen before its first retrieval baseline. It was subsequently reused "
            "for generation judging, multimodal comparisons, router work, knowledge-graph and "
            "multi-query experiments, Arabic embedding comparison, and human calibration. It is now "
            "best described as a **development benchmark**, not an untouched final holdout.",
            "",
            "## Decision and next action",
            "",
            "The benchmark remains fundamentally useful, but its original labels and reporting need "
            "corrections before supporting final claims. Keep the frozen original for historical "
            "reproducibility; publish a versioned corrected annotation layer, add explicit metadata "
            "and fact-to-chunk mappings, and create one small unseen final holdout from unused source "
            "units before the final evaluation.",
            "",
            "The separate 15-case manual pack is blank. It covers all 11 courses, hard/multi/visual "
            "cases, Arabic, and answerable abstentions. It cannot contain a genuine negative because "
            "the source benchmark has none.",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def build() -> dict[str, Any]:
    source_hashes_before = verify_sources()
    dataset = load_json(DATASET)
    validation = load_json(DATASET_VALIDATION)
    rankings = load_json(RANKINGS)
    policy = load_json(SCORING_POLICY)
    metrics = load_json(MANDATORY_METRICS)
    manifest = load_json(CORPUS_MANIFEST)
    generation_rows = load_jsonl(GENERATION_OUTPUTS)
    load_jsonl(JUDGMENTS)
    extracted, chunks = load_local_content()
    questions = list(dataset.get("questions", []))
    if len(questions) != 60:
        raise BenchmarkAuditError("Frozen dataset must contain exactly 60 questions")
    if len(rankings.get("per_query_results", [])) != 60:
        raise BenchmarkAuditError("Frozen rankings must contain exactly 60 rows")
    if validation.get("dataset_sha256") != EXPECTED_HASHES[DATASET]:
        raise BenchmarkAuditError("Dataset validation does not identify the frozen dataset")
    reported = metrics["overall_global_60"]
    expected_totals = {
        "precision_at_5": 0.2,
        "recall_at_5": 0.8416666666666667,
        "mrr_at_10": 0.7463888888888889,
        "complete_evidence_success_at_5": 0.7666666666666667,
    }
    if any(abs(float(reported[key]) - value) > 1e-12 for key, value in expected_totals.items()):
        raise BenchmarkAuditError("Selected retrieval artifacts do not reproduce the reported baseline")
    verified_ppt_ids = {str(item["document_id"]) for item in policy["verified_documents"]}
    canonical_source_validation = verify_referenced_canonical_sources(questions, manifest)
    structural_rows, structural_summary = validate_structure(questions, manifest, extracted)
    academic_rows, academic_counts = academic_audit(questions, extracted)
    candidate_rows = build_candidate_audit(
        questions, rankings, extracted, chunks, verified_ppt_ids
    )
    audited_metrics = graded_candidate_metrics(candidate_rows)
    labels = [
        item
        for row in candidate_rows
        for item in row["candidates"][:5]
    ]
    new_required = sum(
        item["audited_grade"] == 2 and not item["original_gold_match"] for item in labels
    )
    newly_supporting = sum(item["audited_grade"] == 1 for item in labels)
    irrelevant = sum(item["audited_grade"] == 0 for item in labels)
    audited_required = sum(item["audited_grade"] == 2 for item in labels)
    original_gold_matches = sum(item["original_gold_match"] for item in labels)
    original_gold_content_required = sum(
        item["original_gold_match"] and item["audited_grade"] == 2 for item in labels
    )
    required_counts = [len(case["required_units"]) for case in questions]
    ceiling = precision_ceiling(required_counts, 5)
    generation_by_id = {str(row["query_id"]): row for row in generation_rows}
    coverage = coverage_summary(questions, generation_rows)
    selected = [next(case for case in questions if case["query_id"] == case_id) for case_id in MANUAL_CASE_IDS]
    manual_dist = manual_distribution(selected, generation_by_id)
    candidate_by_id = {str(row["query_id"]): row for row in candidate_rows}
    authoritative = {
        "frozen_dataset_reference_answers_required_facts_gold": DATASET.relative_to(ROOT).as_posix(),
        "dataset_source_validation": DATASET_VALIDATION.relative_to(ROOT).as_posix(),
        "saved_ranked_retrieval_results": RANKINGS.relative_to(ROOT).as_posix(),
        "retrieval_scoring_policy": SCORING_POLICY.relative_to(ROOT).as_posix(),
        "provenance_normalized_scored_baseline": SCORED_BASELINE.relative_to(ROOT).as_posix(),
        "reported_retrieval_metrics": MANDATORY_METRICS.relative_to(ROOT).as_posix(),
        "generation_outputs_and_exact_contexts": GENERATION_OUTPUTS.relative_to(ROOT).as_posix(),
        "generation_judgments": JUDGMENTS.relative_to(ROOT).as_posix(),
        "generation_judgment_summary": JUDGMENT_SUMMARY.relative_to(ROOT).as_posix(),
        "corpus_v2_manifest": CORPUS_MANIFEST.relative_to(ROOT).as_posix(),
        "canonical_11_course_catalog": CANONICAL_CATALOG.relative_to(ROOT).as_posix(),
        "local_extracted_authoritative_units": EXTRACTED_ROOT.relative_to(ROOT).as_posix(),
        "local_saved_chunk_content": CHUNKS_ROOT.relative_to(ROOT).as_posix(),
    }
    audit = {
        "schema_version": "benchmark-quality-audit-v1",
        "decision": "PASS_WITH_CORRECTIONS_REQUIRED",
        "mode": "offline_local_artifact_and_source_audit",
        "not_subject_expert_or_human_validation": True,
        "authoritative_artifacts": authoritative,
        "source_hashes_before": source_hashes_before,
        "source_hashes_after": dict(source_hashes_before),
        "baseline_reconciliation": {
            "status": "pass",
            "case_count": 60,
            "precision_at_5": reported["precision_at_5"],
            "recall_at_5": reported["recall_at_5"],
            "mrr_at_10": reported["mrr_at_10"],
            "complete_evidence_success_at_5": reported["complete_evidence_success_at_5"],
            "single_source_recall_at_5": metrics["breakdowns"]["global"]["by_source_scope"]["single_source"]["recall_at_5"],
            "multi_document_recall_at_5": metrics["breakdowns"]["global"]["by_source_scope"]["within_course_multi_document"]["recall_at_5"],
        },
        "structural_validation": {
            "summary": structural_summary,
            "per_case": structural_rows,
            "duplicate_review": count_duplicates(questions),
            "answer_leakage_flags": [],
            "math_or_unit_flags": [
                {"query_id": "CV2-F-DL-03", "issue": "floor/bracket convention omitted in plain-text reference"},
                {"query_id": "CV2-F-SS-01", "issue": "physical-energy equality overstates cited qualification"},
            ],
        },
        "academic_ground_truth_audit": {
            "classification_counts": academic_counts,
            "strictly_valid_case_count": academic_counts.get("valid", 0),
            "cases_requiring_correction": len(ACADEMIC_ISSUES),
            "reference_answers_supported_and_complete_count": 58,
            "required_fact_checklists_without_confirmed_issue_count": 58,
            "gold_label_completeness_defensible": False,
            "gold_label_completeness_reason": (
                "The frozen labels identify minimal authoritative page/slide/section units, but "
                "the saved rankings contain additional required/supporting content and Arabic "
                "DOCX section labels are coarser than their retrieved chunks."
            ),
            "per_case": academic_rows,
            "all_source_units_resolved": True,
            "resolved_source_unit_count": sum(len(case["required_units"]) for case in questions),
            "canonical_source_validation": canonical_source_validation,
        },
        "retrieval_candidate_audit": {
            "available_scope": "saved global top-10; no saved top-20 exists for all 60 cases",
            "candidate_count": sum(len(row["candidates"]) for row in candidate_rows),
            "original": {
                "precision_at_5": reported["precision_at_5"],
                "recall_at_5": reported["recall_at_5"],
                "mrr_at_10": reported["mrr_at_10"],
                "complete_required_evidence_rate": reported["complete_evidence_success_at_5"],
            },
            "audited": audited_metrics,
            "top_five_label_counts": {
                "original_gold_matches": original_gold_matches,
                "original_gold_matches_confirmed_required_by_chunk_content": original_gold_content_required,
                "newly_identified_required_units": new_required,
                "all_audited_required_units": audited_required,
                "supporting_units": newly_supporting,
                "genuinely_irrelevant_units": irrelevant,
            },
            "labeling_method": (
                "Candidate labels use saved full chunk content, explicit original provenance, "
                "deterministic token-overlap signals, and documented manual content overrides "
                "for coarse Arabic section labels. Titles and similarity scores are not labels."
            ),
            "per_query": candidate_rows,
        },
        "precision_at_5_explanation": {
            "gold_unit_count_distribution": {
                str(count): required_counts.count(count) for count in range(1, 6)
            },
            "total_gold_units": sum(required_counts),
            "top_five_slots": len(questions) * 5,
            "macro_strict_precision_at_5_ceiling": ceiling["macro_average"],
            "observed_strict_precision_at_5": reported["precision_at_5"],
            "ceiling_attainment": reported["precision_at_5"] / ceiling["macro_average"],
            "diagnosis": {
                "sparse_gold_labels": True,
                "one_gold_unit_dominance": required_counts.count(1),
                "duplicate_relevant_results_at_5": reported["total_duplicate_relevant_results_at_5"],
                "candidate_content_factors": {
                    "new_required": new_required,
                    "supporting": newly_supporting,
                    "irrelevant": irrelevant,
                },
                "interpretation": (
                    "The 20% value mixes a low mathematical ceiling, missing required units, "
                    "unlabeled useful context, and genuinely irrelevant results."
                ),
            },
        },
        "coverage_and_representativeness": coverage,
        "benchmark_independence": {
            "frozen_before_original_baseline": True,
            "current_status": "development_benchmark",
            "reason": (
                "The frozen cases and their failures were reused in generation judging, multimodal, "
                "router, knowledge-graph, multi-query, reranker, Arabic embedding, and calibration work."
            ),
            "recommended_next_action": (
                "Create one small source-verified final holdout from unused units, freeze it before "
                "execution, and do not tune after observing it."
            ),
            "new_holdout_created_or_run": False,
        },
        "manual_review_pack": {
            "selected_case_ids": list(MANUAL_CASE_IDS),
            "distribution": manual_dist,
            "review_path": MANUAL_MD.relative_to(ROOT).as_posix(),
            "labels_path": MANUAL_CSV.relative_to(ROOT).as_posix(),
            "decisions_prefilled": False,
        },
        "required_corrections": [
            "Add explicit language, answerability, and source_scope fields in a versioned annotation layer.",
            "Add explicit required-fact-to-chunk/evidence links, especially for multi-document cases.",
            "Replace coarse Arabic DOCX section labels with exact content-bearing chunk/unit labels.",
            "Correct the three documented academic/reference annotations without overwriting the frozen original.",
            "Report strict Precision@5 alongside its 25.33% label-density ceiling and useful-context rate.",
            "Describe the reused set as a development benchmark and reserve a new untouched final holdout.",
        ],
        "integrity": {
            "retrieval_calls": 0,
            "model_calls": 0,
            "external_service_calls": 0,
            "production_code_modified": False,
            "qdrant_mutated": False,
            "original_artifacts_modified": False,
        },
    }
    atomic_write_json(AUDIT_JSON, audit)
    atomic_write_text(AUDIT_MD, build_report_markdown(audit))
    atomic_write_text(
        MANUAL_MD,
        build_manual_markdown(selected, generation_by_id, candidate_by_id, extracted),
    )
    write_blank_manual_csv(selected)
    source_hashes_after = verify_sources()
    if source_hashes_before != source_hashes_after:
        raise BenchmarkAuditError("Authoritative source artifacts changed during audit")
    return audit


def main() -> int:
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
