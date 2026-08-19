import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any, Iterable

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

_TOKEN_PATTERN = re.compile(
    r"[^\W_]+(?:_[^\W_]+)*|[=<>+\-*/^]+",
    flags=re.UNICODE,
)
_CONTENT_TYPE_ORDER = ("native_text", "visual_description")
_CACHE_LOCK = Lock()


def unicode_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.category(character).startswith("M")
    )
    return _TOKEN_PATTERN.findall(normalized)


def _normalized_text_identity(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def _page_key(payload: dict[str, Any]) -> tuple[str, str, str, int]:
    course = payload.get("course_key") or str(
        payload.get("course") or ""
    ).strip().casefold()
    document = payload.get("document_id") or str(
        payload["filename"]
    ).strip().casefold()
    citation_unit = str(payload.get("citation_unit", "page"))
    unit_number = int(
        payload.get("unit_number", payload.get("page_number"))
    )
    if not document or unit_number < 1:
        raise ValueError(
            "Lexical evidence requires a document and 1-based citation unit"
        )
    return str(course), str(document), citation_unit, unit_number


def _content_type(payload: dict[str, Any]) -> str:
    value = payload.get("content_type", "native_text")
    if value not in _CONTENT_TYPE_ORDER:
        return str(value)
    return value


def build_page_documents(
    payloads: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    ordered_payloads = sorted(
        payloads,
        key=lambda payload: (
            _page_key(payload),
            _CONTENT_TYPE_ORDER.index(_content_type(payload))
            if _content_type(payload) in _CONTENT_TYPE_ORDER
            else len(_CONTENT_TYPE_ORDER),
            int(payload.get("chunk_index", 0)),
            str(payload.get("chunk_id", "")),
        ),
    )
    grouped: OrderedDict[
        tuple[str, str, str, int],
        dict[str, Any],
    ] = OrderedDict()
    for payload in ordered_payloads:
        key = _page_key(payload)
        content_type = _content_type(payload)
        text = str(payload.get("text", "")).strip()
        group = grouped.setdefault(
            key,
            {
                "payload": dict(payload),
                "content_types": set(),
                "seen_text": set(),
                "content": {value: [] for value in _CONTENT_TYPE_ORDER},
                "other_content": OrderedDict(),
            },
        )
        group["content_types"].add(content_type)
        if not text:
            continue
        identity = _normalized_text_identity(text)
        if identity in group["seen_text"]:
            continue
        group["seen_text"].add(identity)
        if content_type in group["content"]:
            group["content"][content_type].append(text)
        else:
            group["other_content"].setdefault(content_type, []).append(text)

    pages = []
    for key, group in grouped.items():
        if not group["seen_text"]:
            raise ValueError(
                "Lexical page contains no usable text: "
                f"{key[0]}/{key[1]}/{key[2]}-{key[3]}"
            )
        content_types = [
            value
            for value in _CONTENT_TYPE_ORDER
            if value in group["content_types"]
        ]
        content_types.extend(
            sorted(group["content_types"] - set(_CONTENT_TYPE_ORDER))
        )
        sections = []
        for content_type in content_types:
            texts = (
                group["content"].get(content_type)
                or group["other_content"].get(content_type)
                or []
            )
            if not texts:
                continue
            section = "\n\n".join(texts)
            if len(content_types) > 1:
                label = content_type.replace("_", " ").title()
                section = f"[{label}]\n{section}"
            sections.append(section)
        page = group["payload"]
        page["text"] = "\n\n".join(sections)
        page["matched_content_types"] = content_types
        page["content_type"] = content_types[0]
        pages.append(page)
    return pages


@dataclass(frozen=True)
class PageBM25Index:
    documents: list[dict[str, Any]]
    bm25: BM25Okapi

    @classmethod
    def from_payloads(
        cls,
        payloads: Iterable[dict[str, Any]],
    ) -> "PageBM25Index":
        documents = build_page_documents(payloads)
        tokenized = [unicode_tokens(document["text"]) for document in documents]
        if any(not tokens for tokens in tokenized):
            raise ValueError("Lexical page contains no word or number tokens")
        return cls(documents=documents, bm25=BM25Okapi(tokenized))

    @property
    def document_count(self) -> int:
        return len(self.documents)

    def search(
        self,
        question: str,
        limit: int,
        course_key: str | None = None,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        tokens = unicode_tokens(question)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        candidates = [
            (float(score), document)
            for score, document in zip(scores, self.documents, strict=True)
            if float(score) > 0
            and (
                course_key is None
                or document.get("course_key") == course_key
            )
        ]
        candidates.sort(
            key=lambda item: (
                -item[0],
                _page_key(item[1]),
            )
        )
        return [
            {
                **document,
                "score": score,
                "lexical_rank": rank,
                "retrieval_sources": ["lexical"],
            }
            for rank, (score, document) in enumerate(
                candidates[:limit],
                start=1,
            )
        ]


@dataclass(frozen=True)
class _CachedIndex:
    qdrant_path: str
    collection_name: str
    point_count: int
    index: PageBM25Index


_CACHED_INDEX: _CachedIndex | None = None


def invalidate_page_bm25_cache(
    qdrant_path: str,
    collection_names: set[str],
) -> None:
    """Drop a cached lexical index after its backing vectors change."""
    global _CACHED_INDEX

    with _CACHE_LOCK:
        cached = _CACHED_INDEX
        if (
            cached is not None
            and cached.qdrant_path == qdrant_path
            and cached.collection_name in collection_names
        ):
            _CACHED_INDEX = None


def _load_payloads(
    client: QdrantClient,
    collection_name: str,
) -> list[dict[str, Any]]:
    payloads = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            if point.payload is None:
                raise ValueError("Qdrant lexical source point has no payload")
            payloads.append(dict(point.payload))
        if offset is None:
            return payloads


def get_page_bm25_index(
    qdrant_path: str,
    collection_name: str,
) -> PageBM25Index:
    global _CACHED_INDEX

    client = QdrantClient(path=qdrant_path)
    try:
        if not client.collection_exists(collection_name):
            raise RuntimeError(f"Qdrant collection '{collection_name}' does not exist")
        point_count = client.count(
            collection_name=collection_name,
            exact=True,
        ).count
        cache_key = (qdrant_path, collection_name, point_count)
        cached = _CACHED_INDEX
        if cached and (
            cached.qdrant_path,
            cached.collection_name,
            cached.point_count,
        ) == cache_key:
            return cached.index
        with _CACHE_LOCK:
            cached = _CACHED_INDEX
            if cached and (
                cached.qdrant_path,
                cached.collection_name,
                cached.point_count,
            ) == cache_key:
                return cached.index
            payloads = _load_payloads(client, collection_name)
            if len(payloads) != point_count:
                raise RuntimeError(
                    "Qdrant point count changed while building the lexical index"
                )
            index = PageBM25Index.from_payloads(payloads)
            _CACHED_INDEX = _CachedIndex(
                qdrant_path=qdrant_path,
                collection_name=collection_name,
                point_count=point_count,
                index=index,
            )
            return index
    finally:
        client.close()


def retrieve_lexical_matches(
    question: str,
    limit: int,
    qdrant_path: str,
    collection_name: str,
    course_key: str | None = None,
) -> list[dict[str, Any]]:
    index = get_page_bm25_index(qdrant_path, collection_name)
    return index.search(question, limit=limit, course_key=course_key)
