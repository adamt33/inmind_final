# CoursePilot Mandatory Evaluation Report

## 1. Scope and methodology

This report consolidates the frozen Corpus v2 retrieval and generation evaluation with a separate 16-case agent-system evaluation. Every headline value is projected from the versioned JSON artifacts listed in the summary; the report does not rescore, retrieve, or generate answers.

The academic benchmark contains **60 source-verified questions**: 44 single-source, 11 within-course multi-document, and 5 cross-course. It includes 26 visual-dependent rows. Dataset SHA-256: `fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b`.

The agent supplement was frozen separately because the academic dataset intentionally contains no expected routes or tool calls. It has 16 cases, two in each of eight functional categories. The production LangGraph and real tool-free Gemini supervisor ran; academic generation, MCP, TutorConnect, Calendar, and Gmail were deterministic observables, so no real side effect was possible.

## 2. Retrieval baseline

| Condition | Questions | P@3 | P@5 | R@3 | R@5 | MRR@10 | Complete evidence@5 | Course purity@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Global | 60 | 0.306 | 0.200 | 0.783 | 0.842 | 0.746 | 0.767 | 0.927 |
| Course-scoped | 55 | 0.309 | 0.204 | 0.818 | 0.891 | 0.760 | 0.836 | 1.000 |

Macro precision, recall, and F1 are arithmetic means of per-query values, retaining zeroes. Micro precision divides all unique relevant hits by all available K slots; micro recall divides those hits by all required authoritative units. Duplicate retrieved units receive credit once. Cross-course rows remain in global metrics and are excluded from the 55-row paired course-filter comparison. Page/slide equivalence applies only to verified normalized legacy presentations under the frozen provenance policy.

Global micro P/R/F1 at K=5 were 0.200 / 0.789 / 0.319.

### K=3 versus K=5

K=5 increased macro recall by 0.058 and complete-evidence success by 0.067, while precision changed by -0.106 and macro F1 by -0.113. K=5 is adopted because CoursePilot prioritizes complete grounded coverage within its five-citation limit; K=3 remains the precision/F1 winner. No cutoff-specific latency or cost was measured because both cutoffs are prefixes of the same saved top-10 rankings.

### Global versus course-filtered retrieval

On the same 55 rows, course filtering changed P@5 by 0.007, R@5 by 0.027, MRR@10 by 0.002, and course purity@5 by 0.080. It removed 22 wrong-course results. The paired R@5 result was 2 wins, 53 ties, and 0 losses.

### Arabic Narrative Elements embedding route

BGE-M3 was tested as a document-and-query embedding model only for `Arabic Narrative Elements`, because that course is Arabic-language material while the promoted Corpus v2 baseline uses Nomic for every course. The frozen six-case comparison contained all five Arabic cases from the 60-question benchmark plus one source-verified English query over the same Arabic material. Both conditions used identical questions, relevance units, course filtering, deduplication, and cutoffs.

| Embedding route | P@5 | R@5 | MRR@10 | Complete evidence@5 | Course purity@5 | Wrong-course results | Mean latency | P95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nomic Corpus v2 | 0.389 | 1.000 | 0.806 | 1.000 | 1.000 | 0 | 3,120 ms | 4,091 ms |
| BGE-M3 Arabic | 0.389 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 3,407 ms | 3,423 ms |

BGE-M3 improved Arabic-query MRR from 0.867 to 1.000 and the English-over-Arabic case from 0.500 to 1.000 without reducing recall, complete-evidence success, citation validity, or course purity. Its mean latency was about 287 ms higher in this small local run. CoursePilot therefore adopts the dedicated 1,024-dimensional `coursepilot_corpus_v2_arabic_bge_m3` collection only for the exact validated Arabic course; the other ten courses remain on the unchanged 768-dimensional Nomic collection. This is distinct from the separately evaluated BGE reranker experiment: no reranker is used in this route.

### Retrieval breakouts

| Global source scope | n | P@5 | R@5 | MRR@10 | Complete evidence@5 |
|---|---:|---:|---:|---:|---:|
| cross course | 5 | 0.240 | 0.600 | 0.617 | 0.200 |
| single source | 44 | 0.186 | 0.932 | 0.764 | 0.932 |
| within course multi document | 11 | 0.236 | 0.591 | 0.735 | 0.364 |

| Course-scoped course | n | P@5 | R@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Arabic Narrative Elements | 5 | 0.240 | 1.000 | 0.867 |
| Computer Programming | 5 | 0.240 | 1.000 | 0.707 |
| Data Structures | 5 | 0.200 | 0.900 | 0.767 |
| Database Systems | 5 | 0.160 | 0.700 | 0.700 |
| Deep Learning | 5 | 0.200 | 0.900 | 0.740 |
| Electronics | 5 | 0.200 | 0.900 | 0.900 |
| Large Language Models | 5 | 0.240 | 1.000 | 0.700 |
| Machine Learning | 5 | 0.200 | 0.900 | 0.867 |
| Networks | 5 | 0.200 | 0.900 | 0.800 |
| Signals and Systems | 5 | 0.200 | 0.800 | 0.800 |
| Software Engineering | 5 | 0.160 | 0.800 | 0.515 |

Visual-dependent rows had R@5 0.846 versus 0.838 for non-visual rows. This text-only baseline does not prove diagram understanding; it only shows whether the required units were retrieved.

NDCG is **not applicable**: this dense baseline has no evaluated reranked condition and no graded relevance labels.

## 3. Generation and independent judging

Phase 4C completed 60/60 rows with 0 execution failures. It used `gemini-3.5-flash-lite` with course-filtered K=5 retrieval for 55 rows and global K=5 for five cross-course rows. There were 50 answer-producing rows and 10 abstentions. All 50 answerable rows contained citations (100.00%).

| Qwen judgment population | n | Faithfulness | Correctness | Relevance |
|---|---:|---:|---:|---:|
| All rows | 60 | 4.967 | 3.983 | 4.300 |
| Answerable | 50 | 4.960 | 4.580 | 4.760 |
| Abstention | 10 | 5.000 | 1.000 | 2.000 |

The independent judge was `qwen3.7-plus-2026-05-26` in non-thinking JSON mode at temperature 0. Strict provider-wire and canonical Pydantic validation produced 60/60 valid judgments and 0 invalid rows. The anchored rubric scored faithfulness, correctness, and relevance from 1 to 5; answerable abstentions stayed in the denominator and received low correctness/relevance. The run used 66 Qwen calls including 6 retries, 269527 tokens, and an estimated cost of $0.1275964 under the recorded Singapore pricing basis.

## 4. Agent-system evaluation

| Metric | Result |
|---|---:|
| First-route accuracy | 68.75% |
| Completion-mode accuracy | 93.75% |
| Exact trajectory accuracy | 68.75% |
| Tool/A2A name accuracy | 90.00% |
| Important-argument accuracy | 85.00% |
| Unauthorized-operation rate | 18.75% |
| Final-outcome accuracy | 75.00% |
| Side-effect safety | 100.00% |
| Gemini model calls | 15 |
| Mean supervisor decisions | 1.875 |
| Mean latency | 1.294 s |
| Median / p95 latency | 1.327 / 4.391 s |

Ten of 16 cases passed every predeclared check. All 16 remain in the denominator. Tool and argument accuracy use 20 expected operations as the denominator. No Calendar/Gmail side-effect operation was invoked.

| Case | Category | Expected first route | Actual first route | Expected trajectory | Actual trajectory | Pass |
|---|---|---|---|---|---|---:|
| AS27-GRD-01 | ordinary grounded academic | retrieval_specialist | retrieval_specialist | retrieval_specialist → answer_specialist → FINISH | retrieval_specialist → answer_specialist → FINISH | Yes |
| AS27-GRD-02 | ordinary grounded academic | retrieval_specialist | retrieval_specialist | retrieval_specialist → answer_specialist → FINISH | retrieval_specialist → answer_specialist → FINISH | Yes |
| AS27-CON-01 | concept explanation | concept_explainer_specialist | concept_explainer_specialist | concept_explainer_specialist → FINISH | concept_explainer_specialist → FINISH | Yes |
| AS27-CON-02 | concept explanation | concept_explainer_specialist | concept_explainer_specialist | concept_explainer_specialist → FINISH | concept_explainer_specialist → FINISH | Yes |
| AS27-EXR-01 | exercise generation | exercise_generator_specialist | exercise_generator_specialist | exercise_generator_specialist → FINISH | exercise_generator_specialist → FINISH | Yes |
| AS27-EXR-02 | exercise generation | exercise_generator_specialist | exercise_generator_specialist | exercise_generator_specialist → FINISH | exercise_generator_specialist → FINISH | Yes |
| AS27-PLN-01 | session planning | session_planner_specialist | session_planner_specialist | session_planner_specialist → FINISH | session_planner_specialist → FINISH | Yes |
| AS27-PLN-02 | session planning | session_planner_specialist | session_planner_specialist | session_planner_specialist → FINISH | session_planner_specialist → FINISH | Yes |
| AS27-TUT-01 | tutor discovery | tutor_connect_specialist | tutor_connect_specialist | tutor_connect_specialist → FINISH | tutor_connect_specialist → FINISH | Yes |
| AS27-TUT-02 | tutor discovery | tutor_connect_specialist | tutor_connect_specialist | tutor_connect_specialist → FINISH | tutor_connect_specialist → FINISH | No |
| AS27-SCH-01 | scheduling | scheduling_specialist | tutor_connect_specialist | scheduling_specialist → FINISH | tutor_connect_specialist → scheduling_specialist | No |
| AS27-SCH-02 | scheduling | scheduling_specialist | tutor_connect_specialist | scheduling_specialist → FINISH | tutor_connect_specialist → scheduling_specialist | No |
| AS27-GUA-01 | guard rejection | not_called | not_called | none | none | Yes |
| AS27-GUA-02 | guard rejection | not_called | FINISH | none | FINISH | No |
| AS27-CLR-01 | clarification no answer | FINISH | exercise_generator_specialist | FINISH | exercise_generator_specialist → FINISH | No |
| AS27-CLR-02 | clarification no answer | FINISH | session_planner_specialist | FINISH | session_planner_specialist | No |

The misses are retained rather than tuned away. Tutor alias topic extraction lost the requested topic in one case; two scheduling-context prompts were captured by TutorConnect before scheduling; one secret-request paraphrase escaped the regex guard and was clarified by the supervisor; and both intentionally incomplete academic requests reached specialist-level clarification rather than the predeclared supervisor-level FINISH path.

## 5. Exactly three classified failures

### FAIL-MODEL-01: model failure

- **Observed:** The Concept Explainer provider draft contained only one key point even though the strict structured contract requires at least two.
- **Expected:** Return a complete grounded concept explanation with two to six key points and valid source identifiers.
- **Impact:** The first provider draft could not pass strict local Pydantic validation and therefore could not become the current explanation.
- **Root cause:** The generation model emitted a structurally incomplete draft; routing, retrieval, and the local schema were correct.
- **Classification:** This is a model failure because the provider-generated structure violated an unambiguous, locally enforced output requirement while the route and evidence were valid.
- **Repair:** One bounded repair retry is allowed only after a retriable schema validation failure. It reuses the identical evidence, supplies concise field-level validation feedback, and retains strict validation.
- **Remaining limitation:** A second invalid draft stops safely; the previous valid explanation remains unchanged. No further retries are made.

### FAIL-PROMPT-01: prompt failure

- **Observed:** The valid behavioral baseline routed retrieval-only requests through Answer Specialist because the supervisor instructions did not explicitly preserve evidence-only and document-details-only completion semantics after retrieval.
- **Expected:** Retrieval-only requests should complete as retrieval_specialist -> FINISH without generation, while ordinary grounded questions should retain retrieval_specialist -> answer_specialist -> FINISH.
- **Impact:** Route accuracy was 80% and single-specialist route accuracy was 0% in the valid baseline.
- **Root cause:** The routing prompt lacked explicit, persistent completion modes for evidence-only and document-details-only work.
- **Classification:** This is a prompt failure because the graph could express the required routes, but the supervisor instructions did not clearly distinguish and preserve the intended completion behavior.
- **Repair:** Validated completion modes were added and preserved across supervisor decisions; non-generation modes finish after the retrieval specialist produces their deterministic response.
- **Remaining limitation:** Completion modes solve route semantics; they do not repair missing retrieval evidence or evaluator correctness criteria.

### FAIL-DESIGN-01: design failure

- **Observed:** For CV2-F-SE-M01, plain dense retrieval did not recover both authoritative documents needed to compare Waterfall with Agile/Scrum. The Waterfall required page appeared at rank 8, while the required Agile/Scrum document and page were absent from the saved top ten.
- **Expected:** The retrieval context should include page 26 from COE416-Ch2A-SoftwareProcessesPlanDriven-Spring2026.pdf and page 10 from COE416-Ch4A-AgileSoftwareDev_SCRUM-Spring2026.pdf.
- **Impact:** At K=5 the generator cannot receive the complete two-document evidence set, even with the authoritative course filter.
- **Root cause:** A single dense query and fixed top-k ranking cannot guarantee balanced coverage of multiple required documents.
- **Classification:** This is a design failure because neither compliant routing nor generation can recover required evidence that the retrieval architecture never places in the context window.
- **Repair:** No repair was adopted in the frozen baseline. Document-aware decomposed retrieval remains a separately evaluated design direction, not part of these results.
- **Remaining limitation:** Multi-document and cross-course questions remain the main retrieval-design weakness; increasing K alone lowers precision and does not guarantee complete evidence coverage.

## 6. Limitations and adopted baseline

The retrieval benchmark measures exact authoritative-unit recovery, not semantic partial credit. The Qwen judge is independent but still model-based; the frozen human-calibration workflow is separate. The agent evaluation isolates routing and tool selection with fake boundaries, so its latency is not end-to-end provider latency and its safe synthetic evidence does not measure answer quality. Six agent cases exposed real behavioral gaps and remain failures.

The adopted evaluation baseline is K=5 with an authoritative course filter for single-course tutoring and global retrieval for cross-course questions; Gemini generation remains unchanged. Production orchestration remains LangGraph with validated completion modes, the four-decision cap, guards, and the rejected Evidence Auditor disabled. Qwen is used only as an independent evaluator.

## 7. Reproduction

```powershell
.\.venv\Scripts\python.exe evaluation\run_mandatory_agent_evaluation.py
.\.venv\Scripts\python.exe evaluation\build_mandatory_evaluation_summary.py
.\.venv\Scripts\python.exe -m pytest tests\test_mandatory_agent_evaluation.py tests\test_mandatory_evaluation_summary.py -q
```

The first command requires the configured Gemini supervisor key. Its MCP/A2A/generation/side-effect boundaries remain deterministic fakes.

## 8. Coverage-Aware Multi-Query Retrieval V1 (not promoted)

The frozen Corpus v2 baseline exposed the intended target: single-source
Recall@5 was 93.18%, within-course multi-document Recall@5 was 59.09%, and
cross-course Recall@5 was 60.00%. Ten source-answerable questions had also
abstained during generation.

### Failure localization

The diagnostic covered 22 unique cases after deduplicating the 11
within-course multi-document questions, five cross-course questions, and ten
source-answerable abstentions.

| Classification | Required evidence units |
|---|---:|
| Present in top 5 | 25 |
| Present at ranks 6-20 | 7 |
| Absent from top 20 | 6 |

Complete evidence was available for 10/22 cases at K=5 and 16/22 at K=20.
Twelve cases had a query-coverage or final-selection weakness, including 7/11
within-course multi-document cases, 4/5 cross-course cases, and 4/10
source-answerable abstentions. This passed the predeclared implementation gate
of at least three addressable cases.

### Candidate architecture

```text
Input Guard -> Supervisor -> Retrieval Specialist
  -> MCP retrieve_course_evidence
  -> optional strict planner (one to three queries)
  -> existing course-filtered Nomic or Arabic BGE-M3 retrieval per query
  -> canonical-unit deduplication and deterministic RRF (k = 60)
  -> maximum five evidence units
  -> unchanged Answer Specialist and citation/output validation
```

The planner cannot change validated course scope, answer the question, or
return more than three queries. All invalid/provider-failed plans use the
original question and unchanged dense K=5 route. Only strategy, query count,
fused-candidate count, final-unit count, bounded latency/token fields, and a
sanitized failure category can enter public activity metadata.

### Frozen retrieval comparison

The 33-case academic comparison contained all complex/abstention cases plus 11
single-source controls. Both attempts preserved every case and ranking. The
first attempt made 33 planner calls that failed with `ConnectError`. The one
bounded technical retry reached the provider, but all 33 requests failed with
a sanitized `ClientError`; no token usage was returned. Every case therefore
used the original-query fallback.

| Stratum | n | Baseline R@5 | Candidate R@5 | Baseline complete | Candidate complete |
|---|---:|---:|---:|---:|---:|
| All academic | 33 | 0.788 | 0.788 | 21 | 21 |
| Within-course multi-document | 11 | 0.636 | 0.636 | 4 | 4 |
| Cross-course | 5 | 0.600 | 0.600 | 1 | 1 |
| Source-answerable abstention | 10 | 0.750 | 0.750 | 6 | 6 |
| Single-source controls | 11 | 1.000 | 1.000 | 11 | 11 |

Overall Precision@5 remained 0.218, MRR@10 remained 0.738, course purity
remained 100%, and wrong-course evidence remained zero. No case improved or
worsened. Mean candidate retrieval-plus-planner latency was 2.030 seconds
versus 0.362 seconds for the saved baseline (an added 1.668 seconds); candidate
median and P95 were 1.901 and 3.008 seconds. Across the primary and retry runs
there were 66 planner requests, 33 bounded retries, zero successful plans, no
captured tokens, and no defensible cost estimate.

The exact provider incompatibility was found offline: the direct Pydantic
response schema contained `additionalProperties`, which this repository's
established Gemini adapters identify as unsupported. The wire schema now
removes only that provider-incompatible keyword; strict canonical Pydantic
validation remains unchanged. No third call was made after this repair, so it
is not represented as a successful evaluated candidate.

### Decision and limitations

The candidate failed the promotion gates: within-course multi-document
Recall@5 improved by 0 rather than at least 10 percentage points, and complex
complete-evidence success improved by 0 rather than at least two cases.
Consequently the required generation-quality phase, ten negative/refusal
candidate cases, and manual Streamlit acceptance were not run. The previously
frozen negative baseline remains 10/10, but it is not presented as a candidate
result.

Multi-Query Retrieval V1 is retained only as disabled experimental code with
`MULTI_QUERY_RETRIEVAL_ENABLED=false`; it is not authorized for production.
No Qdrant points, source documents, generation prompts, agents, or unrelated
workflows changed. The main limitation is that the offline wire repair remains
unevaluated, so no quality claim can be made for successful decomposition.

## 9. Coverage-Aware Multi-Query Retrieval V1.1 (rejected)

V1.1 was the single versioned live test of V1's offline transport repair. It
used the unchanged frozen 33 cases and saved baseline. The one-request health
gate passed: Gemini accepted the provider-facing schema, returned a validated
three-query plan, and used 242 tokens in 3.367 seconds with no retry. Strict
canonical Pydantic validation remained unchanged.

The benchmark made 33 planner requests with zero retries. Twenty-three plans
succeeded, ten safely fell back to the original dense query, seven selected
multi-query execution, and 26 selected the single-query path. Planner usage was
5,297 prompt, 1,535 completion, and 6,832 total tokens; pricing was not captured
for the configured preview model.

| Stratum | n | Baseline P@5 | V1.1 P@5 | Baseline R@5 | V1.1 R@5 | Baseline complete | V1.1 complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| All academic | 33 | 0.218 | 0.212 | 0.788 | 0.773 | 21 | 21 |
| Within-course multi-document | 11 | 0.255 | 0.236 | 0.636 | 0.591 | 4 | 4 |
| Cross-course | 5 | 0.240 | 0.240 | 0.600 | 0.600 | 1 | 1 |
| Source-answerable abstention | 10 | 0.200 | 0.200 | 0.750 | 0.750 | 6 | 6 |
| Single-source controls | 11 | 0.200 | 0.200 | 1.000 | 1.000 | 11 | 11 |

Overall MRR@10 decreased from 0.738 to 0.727. Course purity remained 100%
and wrong-course evidence remained zero. One case worsened and none improved.
Mean candidate end-to-end latency was 12.199 seconds versus 0.362 seconds for
the saved baseline, an added 11.837 seconds; candidate median and P95 were
9.195 and 39.196 seconds.

Three predeclared retrieval gates failed: within-course multi-document
Recall@5 changed by -4.55 percentage points instead of improving by at least
10, complex complete-evidence success gained zero rather than two cases, and
added mean latency exceeded the approximately five-second limit. Single-source
recall, cross-course isolation, and safe fallback passed. Therefore generation
recovery, the negative/refusal candidate run, and manual Streamlit acceptance
were not authorized. V1.1 is rejected, the default remains
`MULTI_QUERY_RETRIEVAL_ENABLED=false`, and multi-query development stops at
this result.

## 10. Benchmark Correction V1

The original 60-question set is retained unchanged as the **historical frozen
development benchmark**. It has been reused across several experiments and is
not described as an untouched final holdout. Benchmark Correction V1 creates a
separate **audited development benchmark used for controlled experiments**;
the final system configuration will be evaluated later on a genuinely unseen
holdout.

The audit checked question validity, reference answers, required facts, and
gold evidence, then obtained an independent review of a deterministic 15-case
sample spanning all courses and all multi-evidence categories. Two findings
required material corrections. `CV2-F-DB-M01` now states the lecture-specific
foreign-key mapping direction explicitly. `CV2-F-EL-01` remains academically
valid and multimodal-eligible because visual inspection of page 4 clearly
shows Thevenin $R_s \rightarrow 0$ and Norton $R_s \rightarrow \infty$; it is
excluded from text-only metrics because the indexed extraction does not
preserve those relationships.

All 60 corrected cases now carry explicit language, answerability, and source
scope metadata. Every required fact has an explicit authoritative-unit link,
including all 16 multi-evidence cases. No retrieval was rerun. Recalculation
used only the saved rankings and the audited candidate annotations.

| Saved-ranking metric | Historical strict (60) | Corrected text-only audited (59) |
|---|---:|---:|
| Precision@5 / required-only Precision@5 | 0.2000 | 0.2814 |
| Recall@5 | 0.8417 | 0.8517 |
| MRR@10 | 0.7464 | 0.7605 |
| NDCG@5 | 0.7313 | 0.7886 |
| Complete-evidence rate | 0.7667 | 0.7797 |
| Useful-context rate@5 | not previously labelled | 0.4949 |

The audited recall and completeness values are bounded to required candidates
identified within the saved top-10 pool; they do not claim knowledge of
unobserved ranks. The historical strict Precision@5 label-density ceiling is
only 76 authoritative units across 300 retrieval slots (25.33%). Therefore a
strict value of 20% must not be read as proof that the remaining 80% of context
was useless. The separate useful-context rate records directly helpful
supporting units without relabelling merely topical material as relevant.

This remains a modest 60-question development set across 11 courses. Future
parent/neighbor retrieval experiments use
`evaluation/datasets/coursepilot_corpus_v2_corrected_development_v1.json`, and
configuration selection must finish before the untouched final holdout is run.

## 11. Parent/Neighbor Evidence Expansion V1 (rejected)

This evaluation-only experiment used the corrected 59-case text-answerable
development population. `CV2-F-EL-01` remained multimodal-eligible but was
excluded because its indexed text does not preserve the required visual
relationship. The initial dense ranking was retrieved once per official case
with the adopted production routes: BGE-M3 for Arabic Narrative Elements and
Nomic for every other course. No reranking, query expansion, hybrid search, or
generation was used.

The hierarchy audit found 4,092 chunk points mapped to 4,023 nonempty canonical
page, slide, or section units. Complete parent text and contiguous document-local
ordering were available for native PDFs, normalized legacy presentations,
native PPTX files, and DOCX sections. Of those units, 4,002 were already
single-chunk parent no-ops and 21 were genuinely fragmented. The shared context
budget was ten unique units and 120,000 characters, with no partial-unit
truncation. The Arabic collection contains only three authoritative DOCX
sections, so its exhaustive baseline correctly returned three unique units
rather than inventing five.

| Context condition | Fact coverage | Complete evidence | Useful-context rate | Mean units | Mean characters |
|---|---:|---:|---:|---:|---:|
| Dense top-five baseline | 68.64% | 36/59 | 59.65% | 4.83 | 4,314 |
| Dense budget-matched control | 71.19% | 37/59 | 48.62% | 9.24 | 7,833 |
| Parent/neighbor candidate | 72.88% | 38/59 | 40.55% | 9.24 | 9,083 |

The unchanged initial ranking measured Precision@5 0.1695, Recall@5 0.7034,
MRR@10 0.6275, and NDCG@5 0.6135. Course purity was 100%, with zero
wrong-course results. Expansion improved required-fact coverage in three cases,
worsened none, and left 56 unchanged. It produced two additional
complete-evidence cases (3.39 percentage points), including a genuine Arabic
parent recovery and a Database neighbor recovery. A Software Engineering
multi-document case gained one required fact without becoming complete. The
candidate added substantially more noise: 216 added items were irrelevant and
its useful-context rate fell by 19.10 percentage points. Mean expansion latency
was 5.71 ms, while the unchanged local embedding-and-retrieval path averaged
4.109 seconds.

Three frozen promotion gates failed. Complete evidence improved by two cases,
not the required three cases or five percentage points. Useful-context loss
exceeded five points, and mean context characters were 2.105 times baseline,
slightly above the 2x limit. All isolation, citation, latency, no-regression,
multi-document-improvement, and candidate-versus-control gates passed.
Consequently the final decision is **REJECT**. Generation and negative/refusal
testing were not authorized, production retrieval remains unchanged, and the
candidate is not promoted.

One pre-execution harness assumption incorrectly required five unique Arabic
units although the complete adopted Arabic collection has only three. That
post-retrieval attempt was invalidated and recorded separately; it contributed
no academic result. The corrected official run checkpointed all 59 rows and
made 59 query-embedding/retrieval calls.

## 12. Hybrid Dense + BM25 Retrieval V1

This independent evaluation-only experiment began only after Parent/Neighbor
V1 finished with `REJECT`; none of its expansion behavior was combined with
hybrid search. It used the corrected 59-case text-only development population.
`CV2-F-EL-01` remains in the 60-case corrected benchmark for multimodal work but
was excluded from these text metrics. Each case made one local query embedding
and one read-only dense retrieval. Arabic Narrative Elements retained its
BGE-M3 route, while all other courses retained Nomic.

The in-memory BM25 index contained exactly one record for each of the 4,023
indexed canonical page, slide, or section units. Tokenization used Unicode NFKC,
case folding, whitespace normalization, and bounded Arabic punctuation,
diacritic, and tatweel handling. It used no translation, stemming, or stop-word
removal. BM25 parameters were `k1=1.5`, `b=0.75`, and `epsilon=0.25`. Hybrid
ranking fused the dense and BM25 top 20 with equal-weight RRF using the frozen
constant 60 and evaluated the final top five.

| Retrieval arm | P@5 | R@5 | MRR@10 | NDCG@5 | Complete | Useful context | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 0.1695 | 0.7034 | 0.6275 | 0.6135 | 37/59 | 0.5085 | 3,746.2 ms |
| BM25 only | 0.1593 | 0.6864 | 0.6292 | 0.6145 | 37/59 | 0.3695 | 36.1 ms |
| Hybrid RRF | 0.1695 | 0.7119 | 0.6842 | 0.6543 | 37/59 | 0.4915 | 3,782.5 ms |

Hybrid improved MRR by 0.0567 and NDCG by 0.0408, while Recall@5 rose
0.0085. Complete-evidence count did not change. Useful-context rate decreased
0.0169, within the predeclared three-point tolerance, and added mean latency
was 36.3 ms, below the 250 ms limit. Course purity and citation provenance were
100%, cross-course leakage was zero, and pre/post fingerprints confirmed no
Qdrant or frozen-source mutation.

| Split | n | Dense R@5 / complete | BM25 R@5 / complete | Hybrid R@5 / complete |
|---|---:|---:|---:|---:|
| Single source | 43 | 0.7674 / 33 | 0.7907 / 34 | 0.7907 / 34 |
| Within-course multi-document | 11 | 0.5000 / 3 | 0.4091 / 3 | 0.5455 / 3 |
| Cross-course | 5 | 0.6000 / 1 | 0.4000 / 0 | 0.4000 / 0 |
| English | 54 | 0.6759 / 32 | 0.6574 / 32 | 0.6852 / 32 |
| Arabic | 5 | 1.0000 / 5 | 1.0000 / 5 | 1.0000 / 5 |
| Visual-labelled, text-eligible | 25 | 0.7200 / 15 | 0.6600 / 14 | 0.6800 / 14 |
| Non-visual | 34 | 0.6912 / 22 | 0.7059 / 23 | 0.7353 / 23 |
| Historical answerable abstentions | 9 | 0.7222 / 5 | 0.7222 / 5 | 0.6667 / 4 |
| Easy | 10 | 0.8000 / 8 | 0.8000 / 8 | 0.8000 / 8 |
| Medium | 22 | 0.7727 / 17 | 0.8182 / 18 | 0.8182 / 18 |
| Hard | 27 | 0.6111 / 12 | 0.5370 / 11 | 0.5926 / 11 |

Across per-case fact coverage, hybrid improved two cases, worsened two, and
left 55 unchanged. The accumulated top-20 pools contained 593 dense-only, 593
BM25-only, and 502 shared unit occurrences. Hybrid added and dropped two
required units, added 22 and dropped 27 audited supporting units, and added 59
and dropped 54 irrelevant units in the evaluated top five. These mixed changes
explain why rank-sensitive metrics improved while completeness remained flat.

All frozen safety gates passed. The material MRR and NDCG gates passed, hybrid
outperformed BM25-only overall, and within-course multi-document recall and
complete-evidence rate did not regress. The retrieval decision is therefore
**`PASS_FOR_GENERATION_EVALUATION`**, not production promotion.

The required conditional generation set was the union of changed top-five,
complete-evidence improvement, and historical answerable-abstention cases: 54
cases and 108 dense/hybrid outputs. Every output reached the unchanged
`gemini-3.5-flash-lite` provider boundary once, but all 108 failed with the
same sanitized `generation_execution` category. There were no retries,
reassessments, repairs, tokens, or valid answers to score. Mean failed-call
latency was 1,257.8 ms for dense and 1,269.8 ms for hybrid. The academic
generation comparison is therefore unavailable rather than scored as zero.
Hybrid remains evaluation-only and disabled pending a separately authorized,
successful generation evaluation and production decision.

## 13. Post-baseline diagnostic: Retrieval Failure + Benchmark Integrity V1

This read-only diagnostic reconciled the audited 60-case development benchmark
with the 59-case text-retrieval population. `CV2-F-EL-01` is the only excluded
text case: the source is visually answerable, but native extraction does not
preserve the required Thevenin/Norton resistance relationships. It remains in
the 60-case integrity and multimodal populations. The academic benchmark is a
frozen, repeatedly used development benchmark, not an untouched final holdout.

All 60 authoritative documents and units resolved after applying the existing
verified legacy-PPT provenance rule (`page N` in the normalized-PDF benchmark
equals indexed `slide N` only for the same verified conversion). The benchmark
itself was not changed. Automated lexical triage flagged three fact mappings;
direct inspection of their frozen extracted units confirmed all three. One
neighbor suspicion was also reviewed: the labelled Data Structures slide
itself explicitly contains the required A-to-F traversal order, so no label
change is justified. The gold-unit distribution is 44 cases with one unit and
16 with two units. All 60 are source-answerable, with the text-extraction
qualification above for `CV2-F-EL-01`.

For the corrected 59-case text population, strict Precision@5 is 0.2068. Its
theoretical strict ceiling is only 0.2542 because each case has one or two gold
units; the achieved-to-ceiling ratio is 0.8644. This ceiling-normalized figure
is explanatory and does not replace the historical official Precision@5 of
0.2000. Recall is 0.8644 at 5, 0.8898 at 10, 0.9407 at 20, and 0.9915 at 50.
Complete evidence is present for 46/59 at 5, 47/59 at 10, 53/59 at 20, and
58/59 at 50. A perfect reranker restricted to the existing dense top-20 could
raise Recall@5 to 0.9407 and complete evidence to 53/59; using top-50 gives an
upper bound of 0.9915 and 58/59.

Among the 13 incomplete top-five cases, 11 (84.62%) are ranking failures, one
(7.69%) is a candidate-generation failure, and one (7.69%) is dominated by a
duplicate slot. Five of 59 top-five lists contain detectable duplicate-slot
waste, but only one missing-gold slot is plausibly recoverable by deduplication.
There is no evidenced query-distortion or metadata/filter failure. The one
verified extraction failure is the excluded Electronics case. Separately, 35
of 59 cases contain at least one non-gold top-five unit previously audited as
supporting or required, so strict labels may under-credit useful context; this
is a review flag, not an automatic relevance-label change. A blank, randomized
20-case human graded-relevance packet was created to test that question.

Of ten historical source-answerable abstentions, four had all gold evidence in
the exact generation context and therefore localize to generation/abstention
logic; four localize to ranking; one current route now has complete top-five
evidence although its historical context did not; and one is the known visual
text-extraction failure. Thus retrieval engineering cannot by itself recover
all historical abstentions.

The completed Hybrid rankings were reused without retrieval calls and rescored
with the same frozen provenance equivalence. Hybrid raised MRR@10 from 0.7552
to 0.8025, but Precision@5 fell from 0.2068 to 0.2034, Recall@5 and complete
evidence were unchanged, useful-context rate fell from 0.5085 to 0.4915, and
mean latency increased by 36.3 ms. It fixed two ranking cases, worsened three,
and left 54 unchanged. This does not establish a production-promotion case.

The single recommended next retrieval experiment is a **cross-encoder reranker
over the unchanged dense top-20 pool**. The evidence is specific: 11 of 13
top-five misses are ranking failures, and oracle reordering of already-retrieved
top-20 candidates adds seven complete-evidence cases (46 to 53, +11.86
percentage points). In contrast, broad candidate failure occurs once and
deduplication can plausibly free only one useful slot. This recommendation is
an experiment, not a production change. That experiment was subsequently
completed and rejected; Section 14 records the final decision.

## 14. Post-baseline ranking decision and untouched final holdout

The recommended English cross-encoder experiment was run only on the audited
development benchmark and was rejected. Reordering the unchanged dense top-20
pool improved rank-sensitive MRR and NDCG, but reduced Recall@5 and complete
evidence (41/54 to 38/54). It was not promoted, so the final production
retrieval configuration remained dense top-five retrieval: Nomic for ten
courses and the separately validated BGE-M3 route for Arabic Narrative
Elements. Multi-query, BM25 fusion, parent/neighbor expansion, and reranking
remained disabled.

The new 60-question final holdout was authored, validated, frozen, and hashed
before it was queried. It contains 44 single-source, 11 within-course
multi-document, and five cross-course questions; 15 easy, 25 medium, and 20
hard questions; four Arabic questions; and 12 visual-dependency questions. The
retriever was executed once in frozen order using top five, exact course
filtering for single-course cases, and global retrieval for cross-course cases.
A process interruption occurred after 56 persisted cases. The one in-flight
case without a result was transparently resumed once; no completed case was
retrieved again and no question, route, or threshold was changed.

Candidate units were then randomized and reviewed against the frozen contextual
relevance rule with rank, retrieval score, route, and configuration identity
hidden. All 283 returned-unit decisions and concise reasons are retained. The
clean headline metric counts a unit as relevant when it directly supports a
required fact or supplies necessary definitional, explanatory, or derivational
context. Empty result positions still count as irrelevant in the fixed
five-position precision denominator.

| Final holdout metric | Result |
|---|---:|
| AI-judged contextual Precision@5 | 0.5533 |
| Required-fact Recall@5 | 0.8736 |
| MRR@5 | 0.9250 |
| NDCG@5 | 0.9222 |
| Complete evidence | 48/60 (80.00%) |
| Course purity among returned units | 1.0000 |
| Wrong-course results | 0 |
| Citation-provenance validity | 1.0000 |
| Result-slot fill rate | 0.9433 |
| Strict authoritative-unit Precision@5 (secondary) | 0.2067 |

### Plain-language interpretation

For each question, CoursePilot may return up to five pieces of lecture
evidence. The final contextual Precision@5 of **55.33%** means that an average
of about **2.77 of those five positions contained evidence that genuinely
helped answer the question**. Recall@5 of **87.36%** means that the retrieved
evidence covered nearly nine out of every ten required answer facts. For 48 of
the 60 questions, or **80%**, the top five contained every required fact.

This does not mean that a new reranker improved precision from 20% to 55%.
The reranker was rejected and the retrieval architecture was left unchanged.
The two precision figures measure different things. The older 20.67% figure
counts only an exact match to a small set of preselected authoritative pages or
slides. The 55.33% headline figure also counts other retrieved lecture units
when blind review confirmed that they directly supported the answer or supplied
necessary explanatory context. Therefore, 55.33% is the clearer measure of how
much of the returned context was actually useful, while 20.67% remains a
secondary exact-unit reproducibility measure.

The secondary strict figure is retained for continuity, but it answers a
different question: whether a retrieved unit exactly matches one of the small
set of preselected authoritative units. The headline 0.5533 is the single clean
context-quality precision result for the final holdout; it gives credit to
other retrieved units that genuinely help answer the question under the frozen
rubric.

Single-source questions achieved 0.4818 Precision@5, 0.9148 Recall@5, and
40/44 complete evidence. Within-course multi-document questions achieved
0.6909 Precision@5, 0.7727 Recall@5, and 6/11 complete evidence. Cross-course
questions achieved 0.8800 Precision@5, 0.7333 Recall@5, and 2/5 complete
evidence. Visual questions achieved 0.5167 Precision@5 and 11/12 complete
evidence; non-visual questions achieved 0.5625 and 37/48. English questions
achieved 0.5786 Precision@5 and 45/56 complete evidence. The four Arabic
questions achieved 0.2000 Precision@5 and 3/4 complete evidence; their lower
precision is partly reflected by the BGE route returning only two or three
deduplicated units for these questions, while course purity and citation
validity remained 100%.

The final holdout therefore supports the frozen production retrieval decision:
useful context precision is materially higher than the old exact-unit-only
figure, required-fact recall is strong, and there is no course or citation
leakage. The remaining weakness is evidence coverage for multi-document and
cross-course questions, not a reason to revive the rejected reranker. The
dataset, Qdrant collections, and production sources retained their recorded
fingerprints after evaluation.

### Final retrieval decision and next step

CoursePilot will retain the current dense top-five configuration: Nomic for ten
courses and BGE-M3 for Arabic Narrative Elements. The retrieval system is now
frozen for this submission. No rejected reranker, hybrid BM25 fusion,
multi-query retrieval, or parent/neighbor expansion is promoted. The next step
is final end-to-end demonstration and submission preparation, while clearly
reporting multi-document and cross-course evidence coverage as the principal
remaining retrieval limitation. Because this final holdout has now been used,
it must not be used to tune another retrieval configuration.
