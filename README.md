# CoursePilot

CoursePilot is a multi-course academic RAG system built around FastAPI,
Streamlit, LangGraph, MCP, Qdrant, course-aware embeddings, validated citations,
and guarded scheduling workflows. The stable production retrieval default is
the existing dense K=5 route: Arabic Narrative Elements uses BGE-M3 and the
other canonical courses use Nomic.

CoursePilot also supports bounded friendly conversation in English and Arabic.
Pure greetings, thanks, farewells, acknowledgements, and capability questions
receive short deterministic replies without academic retrieval. Messages that
contain academic or operational work continue through the existing supervisor
and specialist architecture. Deterministic replies keep this small-talk path
fast, predictable, and free from model hallucination risk.

## Coverage-Aware Multi-Query Retrieval V1

This versioned experiment tested whether bounded query decomposition could
improve the measured multi-document weakness without changing ingestion,
Qdrant, agents, generation prompts, or final context size.

- The diagnostic found 25 required units in the original top 5, 7 at ranks
  6-20, and 6 absent from the top 20. Twelve of 22 unique diagnostic cases had
  a coverage or final-selection weakness, so the implementation gate passed.
- The candidate permits one strict planner call, one to three queries, existing
  course-filtered retrieval per query, deterministic RRF with constant 60, and
  at most five final units. Invalid or unavailable planning falls back to the
  unchanged original dense K=5 request.
- The feature remains disabled by default with
  `MULTI_QUERY_RETRIEVAL_ENABLED=false`.
- The frozen comparison did not produce a successful plan: the primary run had
  33 connectivity failures and the one bounded retry had 33 provider client
  errors. Safe fallback preserved the baseline rankings, so Recall@5 and
  complete-evidence success did not improve.
- The provider boundary was repaired offline to remove Gemini-incompatible
  `additionalProperties` from the wire schema while retaining strict local
  Pydantic validation. Scientific integrity rules prohibited another final-set
  call, so the repair is not claimed as live-evaluated.
- Because retrieval gates failed, generation recovery, negative/refusal
  re-execution, and manual Streamlit acceptance were not run. No feature was
  promoted.

Detailed metrics and limitations are in
[`docs/evaluation_report.md`](docs/evaluation_report.md). The frozen decision is
in
[`evaluation/results/coverage_multi_query_v1_decision.json`](evaluation/results/coverage_multi_query_v1_decision.json).

### V1.1 live transport verification and final decision

V1.1 preserved the same frozen 33 cases, saved dense baseline, strict planner,
RRF constant 60, and final K=5. A one-request health gate confirmed that the
Gemini-compatible wire schema was accepted while strict local validation
remained active. In the benchmark, 23/33 plans succeeded and 10 safely fell
back, but within-course multi-document Recall@5 decreased from 0.636 to 0.591,
complex complete-evidence success remained 5 cases across the within-course
and cross-course strata, and mean end-to-end latency increased from 0.362 to
12.199 seconds. The predeclared retrieval gates therefore failed.

V1.1 is rejected and remains disabled with
`MULTI_QUERY_RETRIEVAL_ENABLED=false`. As required by the frozen protocol, no
generation recovery, negative/refusal candidate run, manual acceptance, or
production enablement followed. The versioned decision is in
[`evaluation/results/coverage_multi_query_v1_1_decision.json`](evaluation/results/coverage_multi_query_v1_1_decision.json).
