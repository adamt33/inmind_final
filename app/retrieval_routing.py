import json
from dataclasses import dataclass
from pathlib import Path

from app.arabic_narrative import COURSE as ARABIC_NARRATIVE_COURSE
from app.arabic_narrative import selected_backend as selected_arabic_backend
from app.chunking import normalize_course
from app.core.config import Settings
from app.multilingual_embeddings import BGE_M3_COLLECTION
from app.smart_energy import (
    SMART_ENERGY_BGE_M3_COLLECTION,
    SMART_ENERGY_COURSE,
    SMART_ENERGY_NOMIC_COLLECTION,
)
from app.vector_store import QUERY_PREFIX

AI_TERMINOLOGY_COURSE = "AI Terminology"
SMART_ENERGY_RESULT = Path(
    "evaluation/results/smart_energy_embedding_comparison.json"
)
RECURSIVE_COLLECTION = "coursepilot_multicourse_recursive"
CHUNKING_RESULT = Path(
    "evaluation/results/chunking_strategy_comparison.json"
)


@dataclass(frozen=True)
class RetrievalRoute:
    course: str | None
    collection_name: str
    embedding_model: str
    query_prefix: str
    course_key: str | None
    unique_pages: bool
    reason: str


def smart_energy_bge_adopted(
    result_path: Path = SMART_ENERGY_RESULT,
) -> bool:
    if not result_path.exists():
        return False
    result = json.loads(result_path.read_text(encoding="utf-8"))
    return bool(
        result.get("status") == "complete"
        and result.get("adoption_rule", {}).get("passed")
    )


def recursive_chunking_adopted(
    result_path: Path = CHUNKING_RESULT,
) -> bool:
    if not result_path.exists():
        return False
    result = json.loads(result_path.read_text(encoding="utf-8"))
    return bool(
        result.get("status") == "complete"
        and result.get("adoption_rule", {}).get("passed")
        and result.get("adoption", {}).get("adopted_collection")
        == RECURSIVE_COLLECTION
    )


def resolve_retrieval_route(
    course: str | None,
    settings: Settings,
) -> RetrievalRoute:
    if settings.corpus_version == "v2":
        canonical_course = (
            {
                "database": "Database Systems",
                "llms": "Large Language Models",
            }.get(course.strip().casefold(), course)
            if course
            else None
        )
        return RetrievalRoute(
            course=canonical_course,
            collection_name=settings.qdrant_collection,
            embedding_model=settings.ollama_embed_model,
            query_prefix=QUERY_PREFIX,
            course_key=(
                normalize_course(canonical_course)
                if canonical_course
                else None
            ),
            unique_pages=True,
            reason="Promoted CoursePilot Corpus v2 single academic source",
        )
    if course == ARABIC_NARRATIVE_COURSE:
        backend = selected_arabic_backend(
            nomic_model=settings.ollama_embed_model,
            bge_model=settings.bge_embed_model,
        )
        if backend is None:
            raise RuntimeError(
                "Arabic Narrative Elements retrieval decision is unavailable"
            )
        return RetrievalRoute(
            course=course,
            collection_name=backend.collection_name,
            embedding_model=backend.embedding_model,
            query_prefix=backend.query_prefix,
            course_key=normalize_course(course),
            unique_pages=True,
            reason="Frozen Arabic Narrative Elements embedding gate",
        )
    if course == AI_TERMINOLOGY_COURSE:
        return RetrievalRoute(
            course=course,
            collection_name=BGE_M3_COLLECTION,
            embedding_model="bge-m3:latest",
            query_prefix="",
            course_key=None,
            unique_pages=True,
            reason="AI Terminology multilingual BGE-M3 adoption",
        )
    if course == SMART_ENERGY_COURSE:
        if smart_energy_bge_adopted():
            return RetrievalRoute(
                course=course,
                collection_name=SMART_ENERGY_BGE_M3_COLLECTION,
                embedding_model="bge-m3:latest",
                query_prefix="",
                course_key=None,
                unique_pages=False,
                reason="Smart Energy development gate passed",
            )
        return RetrievalRoute(
            course=course,
            collection_name=SMART_ENERGY_NOMIC_COLLECTION,
            embedding_model=settings.ollama_embed_model,
            query_prefix=QUERY_PREFIX,
            course_key=None,
            unique_pages=False,
            reason="Smart Energy BGE-M3 gate unavailable or failed",
        )
    recursive_adopted = recursive_chunking_adopted()
    parent_child_enabled = settings.visual_parent_child_enabled
    return RetrievalRoute(
        course=course,
        collection_name=(
            settings.visual_parent_child_collection
            if parent_child_enabled
            else (
                RECURSIVE_COLLECTION
                if recursive_adopted
                else settings.multimodal_collection
            )
        ),
        embedding_model=settings.ollama_embed_model,
        query_prefix=QUERY_PREFIX,
        course_key=normalize_course(course) if course else None,
        unique_pages=True,
        reason=(
            "Atomic visual parent-child experiment enabled"
            if parent_child_enabled
            else (
                "Adopted recursive multimodal Nomic default"
                if recursive_adopted
                else "Adopted fixed-size multimodal Nomic default"
            )
        ),
    )
