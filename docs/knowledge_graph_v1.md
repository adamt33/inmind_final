# CoursePilot Knowledge Graph V1

This optional retrieval capability extends the existing Retrieval Specialist; it is not a new agent. Ordinary questions continue to use the established dense MCP tool. A validated multi-source intent may instead use `retrieve_multi_hop_evidence`.

## Architecture

```mermaid
flowchart LR
    U[User question] --> S[Tool-free supervisor]
    S -->|single_hop| R[Retrieval Specialist]
    S -->|validated multi-hop| R
    R -->|retrieve_course_evidence| D[Dense Corpus v2 retrieval]
    R -->|retrieve_multi_hop_evidence| M[Dense seed search K=5]
    M --> G[Frozen Knowledge Graph V1\nmaximum two hops]
    G --> K[Deduplicated evidence K=5]
    D --> A[Answer Specialist]
    K --> A
```

Cross-course graph expansion is valid only when the question explicitly names at least two canonical courses and asks for a comparison, connection, relationship, or synthesis. Otherwise the request fails closed for clarification. The MCP tool performs one dense seed search and never writes to Qdrant.

## Frozen graph

The graph is built deterministically from the 141 Corpus v2 chunk metadata files. It does not read the evaluation benchmark, call a model, or store raw evidence text.

- Version: `kg-v1`
- Schema: `coursepilot-knowledge-graph-v1`
- Nodes: 38,500 (11 courses, 141 documents, 4,023 authoritative units, 34,325 normalized concepts)
- Edges: 111,594
- Graph SHA-256: `730a7ab001b4223ee948fa51c9cda244fd45be93d5705e9972d2fd99c681a253`
- Graph-manifest SHA-256: `fb0fecdff0ec52d39cd05b4dc90b00e461f4ca7d676ba34a6634e60001acd74a`

Node types are Course, Document, Unit, and NormalizedAcademicConcept. Edge types are `course_contains_document`, `document_contains_unit`, `adjacent_unit`, `unit_mentions_concept`, `concept_cooccurs_with_concept`, and `same_concept_across_documents`. Unit/concept relations retain course, document ID, citation unit/number, and a SHA-256 source-text fingerprint. No prerequisite or causal edge is inferred.

Concepts use deterministic Unicode normalization, stop-word filtering, and source-local unigram/bigram frequency with corpus document-frequency weighting. Graph-expanded units must still overlap the current query or a query-matched graph concept.

## Retrieval scoring

Final graph candidates use bounded normalized components:

- Query relevance: 0.45
- Dense-seed relationship: 0.20
- Graph connection strength: 0.25
- Provenance/course consistency: 0.10

Seeds retain their dense-rank relevance. Expanded units are filtered to the validated course scope, deduplicated by document/citation-unit/unit-number, and capped at five. The only public trace fields are retrieval mode, hop count, seed count, expanded-candidate count, final result count, and safe scope.

## MCP contracts

- Tool: `retrieve_multi_hop_evidence(question, course, retrieval_intent, top_k)`
- Resource: `coursepilot://knowledge-graph`

The resource exposes only version, schema, counts, supported edge types, corpus version, and build fingerprint. It does not expose raw graph content.

## Commands

Rebuild the byte-stable graph:

```powershell
.\.venv\Scripts\python.exe evaluation\build_coursepilot_knowledge_graph.py
```

Freeze the comparison configuration before evaluation:

```powershell
.\.venv\Scripts\python.exe evaluation\run_knowledge_graph_retrieval_comparison.py --freeze-only
```

Run the one-time read-only dense-versus-graph comparison:

```powershell
.\.venv\Scripts\python.exe evaluation\run_knowledge_graph_retrieval_comparison.py
```

The promotion policy is frozen in `evaluation/results/coursepilot_knowledge_graph_v1_promotion_policy.json`. A failed gate leaves the feature disabled; a passed gate permits it only for validated multi-hop intents while ordinary single-hop retrieval remains unchanged.

## Frozen comparison outcome

The one-time frozen comparison rejected V1. No post-result tuning was performed.

| Scope | Dense Recall@5 | Graph Recall@5 | Dense complete@5 | Graph complete@5 |
|---|---:|---:|---:|---:|
| All 60 | 86.67% | 83.33% | 78.33% | 78.33% |
| Single source (44) | 95.45% | 97.73% | 95.45% | 97.73% |
| Within-course multi-document (11) | 63.64% | 63.64% | 36.36% | 36.36% |
| Explicit cross-course benchmark (5) | 60.00% | 0.00% | 20.00% | 0.00% |

The cross-course rows were refused before embedding/search because the frozen question text did not explicitly name multiple courses. This is a safety-preserving failure, not permission to weaken the cross-course contract. Course-filtered candidate purity remained 100%, citation validation had zero failures, and single-source Recall@5 improved by 2.27 points. The primary within-course improvement gates did not pass and overall Recall@5 regressed by 3.33 points, so `KNOWLEDGE_GRAPH_ENABLED` remains false.
