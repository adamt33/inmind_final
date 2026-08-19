"""Deterministic Corpus v2 knowledge graph and bounded multi-hop retrieval.

The graph contains metadata, normalized concepts, and source fingerprints only.
Raw unit text is loaded transiently from the existing chunk metadata when a
multi-hop request is executed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

from app.chunking import normalize_course

GRAPH_SCHEMA_VERSION = "coursepilot-knowledge-graph-v1"
GRAPH_VERSION = "kg-v1"
SUPPORTED_EDGE_TYPES = (
    "course_contains_document",
    "document_contains_unit",
    "adjacent_unit",
    "unit_mentions_concept",
    "concept_cooccurs_with_concept",
    "same_concept_across_documents",
)
RetrievalIntent = Literal[
    "single_hop",
    "within_course_multi_hop",
    "explicit_cross_course_multi_hop",
]

MAX_HOPS = 2
MAX_FINAL_RESULTS = 5
MAX_CONCEPTS_PER_UNIT = 12
MAX_COOCCURRENCE_CONCEPTS = 6
MAX_CROSS_DOCUMENT_LINKS_PER_CONCEPT = 12

_WORD_RE = re.compile(r"[^\W_][\w+.-]*", re.UNICODE)
_RELATION_STEMS = frozenset(
    {"across", "between", "compar", "connect", "contrast", "relat", "synthes"}
)
_MULTI_SOURCE_STEMS = frozenset(
    {"across", "compar", "connect", "contrast", "document", "lecture", "relat", "synthes"}
)
_STOPWORDS = frozenset(
    {
        "about", "after", "again", "also", "among", "and", "are", "because",
        "been", "before", "being", "between", "both", "can", "course", "does",
        "each", "example", "for", "from", "have", "into", "lecture", "more",
        "most", "not", "only", "other", "page", "part", "same", "should",
        "slide", "such", "than", "that", "the", "their", "then", "there",
        "these", "they", "this", "through", "using", "was", "were", "what",
        "when", "where", "which", "while", "with", "would", "your",
        "على", "إلى", "الى", "التي", "الذي", "هذا", "هذه", "ذلك", "في",
        "من", "عن", "ما", "هو", "هي", "مع", "بين", "كما", "كل", "أن",
    }
)
_COURSE_ALIASES = {
    "database": "Database Systems",
    "databases": "Database Systems",
    "llm": "Large Language Models",
    "llms": "Large Language Models",
    "large language model": "Large Language Models",
    "large language models": "Large Language Models",
    "data structure": "Data Structures",
    "signal and systems": "Signals and Systems",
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
_CANONICAL_BY_KEY = {normalize_course(course): course for course in CANONICAL_COURSES}


def _canonical_course(value: str) -> str | None:
    alias = _COURSE_ALIASES.get(_normalized_text(value))
    if alias is not None:
        return alias
    return _CANONICAL_BY_KEY.get(normalize_course(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _tokens(value: str) -> list[str]:
    tokens = []
    for match in _WORD_RE.findall(_normalized_text(value)):
        token = match.strip(".-+")
        if len(token) < 3 or token.isdigit() or token in _STOPWORDS:
            continue
        if token.endswith("s") and len(token) > 5 and token.isascii():
            token = token[:-1]
        tokens.append(token)
    return tokens


def _unit_id(document_id: str, citation_unit: str, unit_number: int) -> str:
    return f"unit:{document_id}:{citation_unit}:{unit_number}"


def _concept_id(label: str) -> str:
    return f"concept:{_fingerprint(label)[:24]}"


def _safe_provenance(unit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "course": unit["course"],
        "document_id": unit["document_id"],
        "citation_unit": unit["citation_unit"],
        "unit_number": unit["unit_number"],
        "source_text_fingerprint": unit["source_text_fingerprint"],
    }


def _load_units(chunks_root: Path) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], dict[str, Any]] = {}
    for path in sorted(chunks_root.glob("*.json"), key=lambda item: item.name.casefold()):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for chunk in payload.get("chunks") or []:
            document_id = str(chunk["document_id"])
            citation_unit = str(chunk.get("citation_unit") or "page")
            unit_number = int(chunk.get("unit_number", chunk.get("page_number")))
            key = (document_id, citation_unit, unit_number)
            entry = grouped.setdefault(
                key,
                {
                    "id": _unit_id(document_id, citation_unit, unit_number),
                    "document_id": document_id,
                    "filename": str(chunk["filename"]),
                    "course": str(chunk["course"]),
                    "course_key": str(chunk.get("course_key") or normalize_course(str(chunk["course"]))),
                    "citation_unit": citation_unit,
                    "unit_number": unit_number,
                    "page_number": chunk.get("page_number"),
                    "section_heading": chunk.get("section_heading"),
                    "slide_title": chunk.get("slide_title"),
                    "source_course": chunk.get("source_course"),
                    "original_filename": chunk.get("original_filename"),
                    "normalization_status": chunk.get("normalization_status"),
                    "canonical_sha256": chunk.get("canonical_sha256"),
                    "texts": [],
                },
            )
            entry["texts"].append(str(chunk.get("text") or ""))
    units = []
    for entry in grouped.values():
        text = "\n".join(entry.pop("texts"))
        entry["source_text_fingerprint"] = _fingerprint(_normalized_text(text))
        entry["_text"] = text
        units.append(entry)
    return sorted(units, key=lambda item: item["id"])


def _candidate_phrases(unit: Mapping[str, Any]) -> Counter[str]:
    text_tokens = _tokens(str(unit["_text"]))
    heading_tokens = _tokens(
        " ".join(
            str(unit.get(field) or "")
            for field in ("section_heading", "slide_title")
        )
    )
    counts: Counter[str] = Counter(text_tokens)
    counts.update({token: 3 for token in heading_tokens})
    for left, right in zip(text_tokens, text_tokens[1:]):
        if left != right:
            counts[f"{left} {right}"] += 2
    for left, right in zip(heading_tokens, heading_tokens[1:]):
        if left != right:
            counts[f"{left} {right}"] += 5
    return counts


def build_knowledge_graph(
    *,
    chunks_root: Path,
    corpus_manifest_path: Path,
) -> dict[str, Any]:
    """Build a byte-stable graph without benchmark labels or model calls."""

    units = _load_units(chunks_root)
    phrase_counts = {unit["id"]: _candidate_phrases(unit) for unit in units}
    document_frequency: Counter[str] = Counter()
    for counts in phrase_counts.values():
        document_frequency.update(counts.keys())
    unit_count = len(units)
    selected: dict[str, list[str]] = {}
    for unit in units:
        scored = []
        for phrase, frequency in phrase_counts[unit["id"]].items():
            df = document_frequency[phrase]
            if df > max(12, int(unit_count * 0.35)):
                continue
            idf = math.log((unit_count + 1) / (df + 1)) + 1.0
            phrase_bonus = 1.25 if " " in phrase else 1.0
            scored.append((frequency * idf * phrase_bonus, phrase))
        selected[unit["id"]] = [
            phrase
            for _, phrase in sorted(scored, key=lambda item: (-item[0], item[1]))[
                :MAX_CONCEPTS_PER_UNIT
            ]
        ]

    courses: dict[str, dict[str, Any]] = {}
    documents: dict[str, dict[str, Any]] = {}
    public_units: dict[str, dict[str, Any]] = {}
    concept_units: dict[str, list[str]] = defaultdict(list)
    for unit in units:
        course_id = f"course:{unit['course_key']}"
        courses.setdefault(
            course_id,
            {"id": course_id, "type": "Course", "course": unit["course"], "course_key": unit["course_key"]},
        )
        document_id = f"document:{unit['document_id']}"
        documents.setdefault(
            document_id,
            {
                "id": document_id,
                "type": "Document",
                "document_id": unit["document_id"],
                "filename": unit["filename"],
                "course": unit["course"],
                "course_key": unit["course_key"],
                "canonical_sha256": unit.get("canonical_sha256"),
            },
        )
        public = {key: value for key, value in unit.items() if key != "_text"}
        public["type"] = "Unit"
        public_units[unit["id"]] = public
        for concept in selected[unit["id"]]:
            concept_units[concept].append(unit["id"])

    concept_nodes = []
    for label, unit_ids in sorted(concept_units.items()):
        concept_nodes.append(
            {
                "id": _concept_id(label),
                "type": "NormalizedAcademicConcept",
                "label": label,
                "provenance": [
                    _safe_provenance(public_units[unit_id]) for unit_id in sorted(unit_ids)
                ],
            }
        )

    edges: list[dict[str, Any]] = []
    for document in documents.values():
        course_id = f"course:{document['course_key']}"
        provenance_units = [
            unit for unit in public_units.values() if unit["document_id"] == document["document_id"]
        ]
        edges.append(
            {
                "type": "course_contains_document",
                "source": course_id,
                "target": document["id"],
                "provenance": [_safe_provenance(provenance_units[0])],
            }
        )
    units_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in public_units.values():
        units_by_document[unit["document_id"]].append(unit)
        edges.append(
            {
                "type": "document_contains_unit",
                "source": f"document:{unit['document_id']}",
                "target": unit["id"],
                "provenance": [_safe_provenance(unit)],
            }
        )
        for label in selected[unit["id"]]:
            edges.append(
                {
                    "type": "unit_mentions_concept",
                    "source": unit["id"],
                    "target": _concept_id(label),
                    "weight": 1.0,
                    "provenance": [_safe_provenance(unit)],
                }
            )
    for document_units in units_by_document.values():
        ordered = sorted(document_units, key=lambda item: (item["citation_unit"], item["unit_number"]))
        for left, right in zip(ordered, ordered[1:]):
            if left["citation_unit"] != right["citation_unit"]:
                continue
            edges.append(
                {
                    "type": "adjacent_unit",
                    "source": left["id"],
                    "target": right["id"],
                    "weight": 0.25,
                    "provenance": [_safe_provenance(left), _safe_provenance(right)],
                }
            )
    cooccurrence: dict[tuple[str, str], dict[str, Any]] = {}
    for unit in public_units.values():
        labels = selected[unit["id"]][:MAX_COOCCURRENCE_CONCEPTS]
        for index, left in enumerate(labels):
            for right in labels[index + 1 :]:
                key = tuple(sorted((_concept_id(left), _concept_id(right))))
                record = cooccurrence.setdefault(
                    key,
                    {"count": 0, "provenance": _safe_provenance(unit)},
                )
                record["count"] += 1
    for (left, right), record in sorted(cooccurrence.items()):
        edges.append(
            {
                "type": "concept_cooccurs_with_concept",
                "source": left,
                "target": right,
                "weight": min(1.0, record["count"] / 4.0),
                "provenance": [record["provenance"]],
            }
        )
    for label, unit_ids in sorted(concept_units.items()):
        ordered = sorted(unit_ids)
        links = 0
        for index, left_id in enumerate(ordered):
            left = public_units[left_id]
            right_id = next(
                (
                    candidate
                    for candidate in ordered[index + 1 :]
                    if public_units[candidate]["document_id"] != left["document_id"]
                ),
                None,
            )
            if right_id is None:
                continue
            right = public_units[right_id]
            edges.append(
                {
                    "type": "same_concept_across_documents",
                    "source": left_id,
                    "target": right_id,
                    "concept_id": _concept_id(label),
                    "weight": 1.0,
                    "provenance": [_safe_provenance(left), _safe_provenance(right)],
                }
            )
            links += 1
            if links == MAX_CROSS_DOCUMENT_LINKS_PER_CONCEPT:
                break

    nodes = [
        *sorted(courses.values(), key=lambda item: item["id"]),
        *sorted(documents.values(), key=lambda item: item["id"]),
        *sorted(public_units.values(), key=lambda item: item["id"]),
        *sorted(concept_nodes, key=lambda item: item["id"]),
    ]
    edges.sort(
        key=lambda item: (
            item["type"], item["source"], item["target"], item.get("concept_id", "")
        )
    )
    return {
        "schema_version": GRAPH_SCHEMA_VERSION,
        "graph_version": GRAPH_VERSION,
        "corpus_version": "CoursePilot Corpus v2",
        "corpus_manifest_sha256": sha256_file(corpus_manifest_path),
        "build_configuration": {
            "concept_extraction": "deterministic_unicode_tf_idf_unigram_bigram_v1",
            "max_concepts_per_unit": MAX_CONCEPTS_PER_UNIT,
            "max_hops": MAX_HOPS,
            "raw_evidence_stored": False,
            "benchmark_labels_used": False,
        },
        "nodes": nodes,
        "edges": edges,
    }


def graph_summary(graph: Mapping[str, Any], graph_sha256: str) -> dict[str, Any]:
    node_counts = Counter(str(item["type"]) for item in graph["nodes"])
    edge_counts = Counter(str(item["type"]) for item in graph["edges"])
    return {
        "knowledge_graph_version": graph["graph_version"],
        "schema_version": graph["schema_version"],
        "corpus_version": graph["corpus_version"],
        "corpus_manifest_sha256": graph["corpus_manifest_sha256"],
        "node_count": len(graph["nodes"]),
        "edge_count": len(graph["edges"]),
        "node_counts": dict(sorted(node_counts.items())),
        "edge_counts": dict(sorted(edge_counts.items())),
        "supported_edge_types": list(SUPPORTED_EDGE_TYPES),
        "build_fingerprint": graph_sha256,
    }


def resolve_explicit_courses(question: str) -> list[str]:
    normalized = _normalized_text(question)
    matches: list[tuple[int, str]] = []
    candidates = {course.casefold(): course for course in CANONICAL_COURSES}
    candidates.update(_COURSE_ALIASES)
    for phrase, course in sorted(candidates.items(), key=lambda item: (-len(item[0]), item[0])):
        found = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", normalized)
        if found is not None:
            matches.append((found.start(), course))
    ordered: list[str] = []
    for _, course in sorted(matches):
        if course not in ordered:
            ordered.append(course)
    return ordered


def explicit_cross_course_request(question: str) -> bool:
    tokens = _tokens(question)
    courses = resolve_explicit_courses(question)
    return len(courses) >= 2 and any(
        token.startswith(stem) for token in tokens for stem in _RELATION_STEMS
    )


def normalize_retrieval_intent(value: Any) -> RetrievalIntent | None:
    cleaned = str(value or "").strip().casefold()
    if cleaned in {
        "single_hop",
        "within_course_multi_hop",
        "explicit_cross_course_multi_hop",
    }:
        return cleaned  # type: ignore[return-value]
    return None


def validate_retrieval_scope(
    *, question: str, intent: RetrievalIntent, course: str | None
) -> tuple[RetrievalIntent, list[str]]:
    explicit_courses = resolve_explicit_courses(question)
    if intent == "single_hop":
        return intent, [course] if course else []
    if intent == "within_course_multi_hop":
        canonical = _canonical_course(str(course or ""))
        if canonical is None:
            raise ValueError("multi_hop_course_required")
        return intent, [canonical]
    if not explicit_cross_course_request(question):
        raise ValueError("explicit_cross_course_scope_required")
    return intent, explicit_courses


def _unit_key(item: Mapping[str, Any]) -> tuple[str, str, int]:
    return (
        str(item.get("document_id") or ""),
        str(item.get("citation_unit") or "page"),
        int(item.get("unit_number", item.get("authoritative_unit_number", item.get("page_number", 0)))),
    )


def _token_overlap(query: set[str], text: str) -> float:
    if not query:
        return 0.0
    candidate = set(_tokens(text))
    return len(query & candidate) / len(query)


@dataclass(frozen=True)
class GraphRuntime:
    graph: Mapping[str, Any]
    units: Mapping[str, Mapping[str, Any]]
    concepts_by_unit: Mapping[str, frozenset[str]]
    units_by_concept: Mapping[str, frozenset[str]]
    concept_labels: Mapping[str, str]
    concept_neighbors: Mapping[str, tuple[tuple[str, float], ...]]
    direct_unit_neighbors: Mapping[str, tuple[tuple[str, float], ...]]
    unit_text: Mapping[str, str]

    @classmethod
    def load(cls, graph_path: Path, chunks_root: Path) -> "GraphRuntime":
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        if graph.get("schema_version") != GRAPH_SCHEMA_VERSION:
            raise ValueError("knowledge_graph_schema_mismatch")
        units = {item["id"]: item for item in graph["nodes"] if item.get("type") == "Unit"}
        concept_labels = {
            item["id"]: str(item["label"])
            for item in graph["nodes"]
            if item.get("type") == "NormalizedAcademicConcept"
        }
        concepts_by_unit: dict[str, set[str]] = defaultdict(set)
        units_by_concept: dict[str, set[str]] = defaultdict(set)
        concept_neighbors: dict[str, list[tuple[str, float]]] = defaultdict(list)
        neighbors: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for edge in graph["edges"]:
            edge_type = edge["type"]
            if edge_type == "unit_mentions_concept":
                concepts_by_unit[edge["source"]].add(edge["target"])
                units_by_concept[edge["target"]].add(edge["source"])
            elif edge_type in {"adjacent_unit", "same_concept_across_documents"}:
                weight = float(edge.get("weight", 0.0))
                neighbors[edge["source"]].append((edge["target"], weight))
                neighbors[edge["target"]].append((edge["source"], weight))
            elif edge_type == "concept_cooccurs_with_concept":
                weight = float(edge.get("weight", 0.0))
                concept_neighbors[edge["source"]].append((edge["target"], weight))
                concept_neighbors[edge["target"]].append((edge["source"], weight))
        raw_units = _load_units(chunks_root)
        unit_text = {item["id"]: str(item["_text"]) for item in raw_units}
        for unit_id, unit in units.items():
            text = unit_text.get(unit_id)
            if text is None or _fingerprint(_normalized_text(text)) != unit["source_text_fingerprint"]:
                raise ValueError("knowledge_graph_source_fingerprint_mismatch")
        return cls(
            graph=graph,
            units=units,
            concepts_by_unit={key: frozenset(value) for key, value in concepts_by_unit.items()},
            units_by_concept={key: frozenset(value) for key, value in units_by_concept.items()},
            concept_labels=concept_labels,
            concept_neighbors={
                key: tuple(sorted(value)) for key, value in concept_neighbors.items()
            },
            direct_unit_neighbors={key: tuple(sorted(value)) for key, value in neighbors.items()},
            unit_text=unit_text,
        )

    def expand(self, seed_unit_ids: Sequence[str], max_hops: int = MAX_HOPS) -> dict[str, dict[str, Any]]:
        if not 1 <= max_hops <= MAX_HOPS:
            raise ValueError("max_hops_must_be_one_or_two")
        discovered: dict[str, dict[str, Any]] = {}
        frontier = set(seed_unit_ids)
        visited = set(seed_unit_ids)
        for hop in range(1, max_hops + 1):
            next_frontier: set[str] = set()
            for unit_id in sorted(frontier):
                for neighbor, weight in self.direct_unit_neighbors.get(unit_id, ()):
                    if neighbor not in visited:
                        record = discovered.setdefault(neighbor, {"hop": hop, "strength": 0.0})
                        record["strength"] = max(record["strength"], weight)
                        next_frontier.add(neighbor)
                for concept_id in self.concepts_by_unit.get(unit_id, frozenset()):
                    for neighbor in self.units_by_concept.get(concept_id, frozenset()):
                        if neighbor == unit_id or neighbor in visited:
                            continue
                        record = discovered.setdefault(neighbor, {"hop": hop, "strength": 0.0})
                        record["strength"] = min(1.0, record["strength"] + 0.2)
                        next_frontier.add(neighbor)
                    if hop >= max_hops:
                        continue
                    # Unit -> mentioned concept -> co-occurring concept -> unit
                    # is the bounded second-hop bridge.  It remains fully
                    # source-backed by two unit/concept provenance links.
                    for related_concept, concept_weight in self.concept_neighbors.get(
                        concept_id, ()
                    ):
                        for neighbor in self.units_by_concept.get(
                            related_concept, frozenset()
                        ):
                            if neighbor == unit_id or neighbor in visited:
                                continue
                            record = discovered.setdefault(
                                neighbor, {"hop": hop + 1, "strength": 0.0}
                            )
                            record["hop"] = min(record["hop"], hop + 1)
                            record["strength"] = max(
                                record["strength"],
                                min(1.0, 0.15 + 0.35 * concept_weight),
                            )
            visited.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
        return discovered


@lru_cache(maxsize=4)
def load_graph_runtime(graph_path: str, chunks_root: str) -> GraphRuntime:
    """Cache one immutable validated runtime per configured artifact pair."""

    return GraphRuntime.load(Path(graph_path), Path(chunks_root))


def retrieve_multi_hop(
    *,
    question: str,
    course: str | None,
    courses: Sequence[str],
    scope: RetrievalIntent,
    seeds: Sequence[Mapping[str, Any]],
    runtime: GraphRuntime,
    top_k: int = 5,
    max_hops: int = MAX_HOPS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank seeds and relevant graph expansion with deterministic components."""

    if scope == "single_hop":
        raise ValueError("multi_hop_scope_required")
    if not 1 <= top_k <= MAX_FINAL_RESULTS:
        raise ValueError("top_k_must_be_one_to_five")
    allowed_course_keys = {normalize_course(item) for item in courses if item}
    query_tokens = set(_tokens(question))
    seed_units: list[str] = []
    for seed in seeds:
        key = _unit_key(seed)
        unit_id = _unit_id(*key)
        if unit_id in runtime.units:
            seed_units.append(unit_id)
    expanded = runtime.expand(seed_units, max_hops=max_hops)
    candidates: dict[tuple[str, str, int], dict[str, Any]] = {}
    for rank, seed in enumerate(seeds, start=1):
        key = _unit_key(seed)
        query_relevance = _token_overlap(query_tokens, str(seed.get("text") or ""))
        seed_relevance = 1.0 / rank
        provenance_score = (
            1.0
            if not allowed_course_keys
            or normalize_course(str(seed.get("course") or "")) in allowed_course_keys
            else 0.0
        )
        score = (
            0.45 * query_relevance
            + 0.20 * seed_relevance
            + 0.25
            + 0.10 * provenance_score
        )
        candidates[key] = {
            **dict(seed),
            "multi_hop_score": score,
            "graph_hop": 0,
            "score_components": {
                "query_relevance": query_relevance,
                "seed_relevance": seed_relevance,
                "graph_connection_strength": 1.0,
                "provenance_course_consistency": provenance_score,
            },
            "retrieval_sources": sorted(set(seed.get("retrieval_sources") or []) | {"dense_seed"}),
        }
    expanded_eligible = 0
    for unit_id, connection in expanded.items():
        unit = runtime.units[unit_id]
        if allowed_course_keys and unit["course_key"] not in allowed_course_keys:
            continue
        key = _unit_key(unit)
        if key in candidates:
            continue
        query_relevance = _token_overlap(query_tokens, runtime.unit_text[unit_id])
        concepts = runtime.concepts_by_unit.get(unit_id, frozenset())
        query_concept_hits = sum(
            bool(query_tokens & set(_tokens(runtime.concept_labels.get(concept_id, ""))))
            for concept_id in concepts
        )
        if query_relevance == 0.0 and query_concept_hits == 0:
            continue
        expanded_eligible += 1
        seed_relevance = 0.0
        if seed_units:
            shared = [
                len(concepts & runtime.concepts_by_unit.get(seed_id, frozenset()))
                for seed_id in seed_units
            ]
            # Four shared normalized concepts are enough to saturate this
            # bounded component.  More source-backed overlap must never lower
            # a candidate's relationship to the dense seeds.
            seed_relevance = min(1.0, max(shared, default=0) / 4.0)
        graph_strength = min(1.0, float(connection["strength"]) + 0.1 * query_concept_hits)
        provenance_score = 1.0 if not allowed_course_keys or unit["course_key"] in allowed_course_keys else 0.0
        score = (
            0.45 * query_relevance
            + 0.20 * seed_relevance
            + 0.25 * graph_strength
            + 0.10 * provenance_score
        )
        candidates[key] = {
            **dict(unit),
            "text": runtime.unit_text[unit_id],
            "score": score,
            "multi_hop_score": score,
            "graph_hop": int(connection["hop"]),
            "score_components": {
                "query_relevance": query_relevance,
                "seed_relevance": seed_relevance,
                "graph_connection_strength": graph_strength,
                "provenance_course_consistency": provenance_score,
            },
            "retrieval_sources": ["knowledge_graph"],
            "matched_content_types": ["native_text"],
        }

    ordered = sorted(
        candidates.values(),
        key=lambda item: (
            -float(item.get("multi_hop_score", 0.0)),
            int(item.get("graph_hop", 0)),
            str(item.get("document_id")),
            int(item.get("unit_number", item.get("page_number", 0))),
        ),
    )
    selected: list[dict[str, Any]] = []
    seen_units: set[tuple[str, str, int]] = set()
    seed_documents = {str(item.get("document_id")) for item in seeds}
    # Reserve one relevant graph-expanded unit from another document when available.
    expansion = next(
        (
            item
            for item in ordered
            if int(item.get("graph_hop", 0)) > 0
            and str(item.get("document_id")) not in seed_documents
        ),
        None,
    )
    if expansion is not None:
        selected.append(expansion)
        seen_units.add(_unit_key(expansion))
    for item in ordered:
        key = _unit_key(item)
        if key in seen_units:
            continue
        selected.append(item)
        seen_units.add(key)
        if len(selected) == top_k:
            break
    selected.sort(key=lambda item: -float(item.get("multi_hop_score", 0.0)))
    return selected[:top_k], {
        "strategy": "knowledge_graph_multi_hop_v1",
        "retrieval_mode": scope,
        "scope": "explicit_cross_course" if scope == "explicit_cross_course_multi_hop" else "within_course",
        "hop_count": max((int(item.get("graph_hop", 0)) for item in selected), default=0),
        "seed_candidate_count": len(seeds),
        "graph_expanded_candidate_count": expanded_eligible,
        "final_evidence_count": len(selected[:top_k]),
        "max_hops": max_hops,
    }
