"""Build and freeze the deterministic CoursePilot Corpus v2 knowledge graph."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.knowledge_graph import build_knowledge_graph, graph_summary, sha256_file

DEFAULT_CHUNKS = Path("data/corpus_v2_staging/chunks")
DEFAULT_CORPUS_MANIFEST = Path("evaluation/results/coursepilot_corpus_v2_manifest.json")
DEFAULT_GRAPH = Path("evaluation/results/coursepilot_knowledge_graph_v1.json")
DEFAULT_MANIFEST = Path("evaluation/results/coursepilot_knowledge_graph_v1_manifest.json")
EXPECTED_CORPUS_MANIFEST_SHA256 = "51b5fc84da9fbcadbf4d31d022801c771ae9bee8c4ee59498e16eb27ffbaa598"


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
            newline="\n",
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_and_write(
    *,
    chunks_root: Path,
    corpus_manifest_path: Path,
    graph_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    if sha256_file(corpus_manifest_path) != EXPECTED_CORPUS_MANIFEST_SHA256:
        raise ValueError("Corpus v2 manifest hash mismatch")
    graph = build_knowledge_graph(
        chunks_root=chunks_root,
        corpus_manifest_path=corpus_manifest_path,
    )
    _atomic_json(graph_path, graph)
    graph_hash = sha256_file(graph_path)
    chunk_hashes = {
        path.name: sha256_file(path)
        for path in sorted(chunks_root.glob("*.json"), key=lambda item: item.name.casefold())
    }
    manifest = {
        "schema_version": "coursepilot-knowledge-graph-manifest-v1",
        "status": "frozen_before_benchmark_evaluation",
        "graph": {
            "sha256": graph_hash,
            **graph_summary(graph, graph_hash),
        },
        "inputs": {
            "corpus_manifest_sha256": EXPECTED_CORPUS_MANIFEST_SHA256,
            "chunk_file_count": len(chunk_hashes),
            "chunk_file_hashes": chunk_hashes,
        },
        "construction": {
            "model_calls": 0,
            "benchmark_labels_read": False,
            "raw_evidence_stored": False,
            "deterministic": True,
            "rebuild_command": ".\\.venv\\Scripts\\python.exe evaluation\\build_coursepilot_knowledge_graph.py",
        },
    }
    _atomic_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-root", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--corpus-manifest", type=Path, default=DEFAULT_CORPUS_MANIFEST)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    result = build_and_write(
        chunks_root=args.chunks_root,
        corpus_manifest_path=args.corpus_manifest,
        graph_path=args.graph,
        manifest_path=args.manifest,
    )
    print(json.dumps(result["graph"], ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
