# CoursePilot mandatory evaluation execution plan

This plan implements the official final-project requirements using the Session 11 methodology. It is a plan, not a new evaluation result. The frozen inputs remain authoritative and are referenced by path and SHA-256 in [`mandatory_evaluation_audit.json`](../evaluation/results/mandatory_evaluation_audit.json).

## 1. Freeze and provenance rules

- Keep the 60-question Corpus v2 benchmark unchanged: `fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b`.
- Keep the raw retrieval result and provenance-scored result unchanged.
- Record dataset, corpus-manifest, retrieval-result, scoring-policy, prompt, model, and code/configuration hashes in every new result.
- Freeze any new agent labels before the first real-model run.
- Change one variable per comparison and average over the full applicable set.
- Save every completed row immediately. Resume only missing rows when all input hashes match.

## 2. Final test-set contract

The 60 academic rows already provide a genuine concise answer in `concise_reference_answer`, a fact checklist in `reference_factual_claims`, and authoritative documents/units in `expected_document_ids`, `expected_filenames`, and `required_units`. These semantic fields are complete for 60/60 rows.

Do not rewrite that dataset to add agent labels. Create a versioned agent sidecar containing explicit `answerability`, `expected_route`, `expected_tool_name`, `expected_tool_arguments`, `expected_trajectory`, and `expected_outcome`. No-answer/adversarial guard cases belong in that agent sidecar rather than being manufactured inside the source-verified academic set.

## 3. Retrieval scoring, offline first

The saved result contains the top 10 results for each query under global retrieval and, for the 55 single-course questions, authoritative course filtering. Use those stored rankings and the frozen scoring policy; do not query Qdrant.

For each condition and K in `{3, 5}`:

- `Precision@K = relevant retrieved units in top K / K`.
- `Recall@K = relevant retrieved units in top K / all required relevant units`.
- `MRR@10 = reciprocal rank of the first required unit, or 0`.
- Aggregate over the complete applicable query set, not only successful rows.

Relevance is exact document/unit equality, with one exception: a verified normalized legacy PPT represented as PDF may match frozen page N to indexed slide N only when the document ID and N agree and the normalization manifest proves one page per slide. No fuzzy matching is permitted.

NDCG is omitted for the plain binary-relevance baseline. Add it only if a future reranker supplies genuine graded relevance.

### Controlled comparisons

| Comparison | Applicable rows | Only changed variable |
|---|---:|---|
| K=3 vs K=5 | 60 | Prefix length from the same stored ranking |
| Global vs course-filtered | 55 | Authoritative course filter |

The five cross-course questions remain global and are not included in the paired course-filter comparison.

## 4. Final academic generation run

Declare the final condition before execution: course-filtered K=5 for 55 single-course rows and global K=5 for five cross-course rows. Generate exactly one CoursePilot answer per frozen question using the fixed production generation path.

Persist per row:

- query ID and immutable question/reference hashes;
- evidence/citation IDs, rank, course, document ID, and unit used;
- public answer and citations;
- generation latency and safe failure category;
- no prompts, credentials, or hidden reasoning.

Expected primary call count: 60 generation calls. A single retry may be used only for a transient transport/provider failure, never to improve content after observing it.

## 5. Judge design

Use an injectable judge, preferably from a model family different from Gemini. One call evaluates all three dimensions for one row. Every dimension is an integer from 1 through 5.

### Faithfulness

| Score | Anchor |
|---:|---|
| 1 | Largely fabricated, materially contradicts the evidence, or essentially unsupported. |
| 2 | Several material unsupported claims, or one central contradiction. |
| 3 | Mostly grounded with one material unsupported or overstated claim. |
| 4 | Every material claim is supported; only minor connective/nonfactual phrasing lacks direct support. |
| 5 | Every factual claim is supported and none contradicts the evidence. |

### Correctness

| Score | Anchor |
|---:|---|
| 1 | Fails the fact checklist, is mostly wrong, or refuses an answerable question. |
| 2 | Few required facts and multiple material errors/omissions. |
| 3 | Correct core subset or majority, but one material fact is wrong or missing. |
| 4 | All core facts are correct with one minor omission/imprecision. |
| 5 | Every required fact is correct and complete, with no factual error. |

### Relevance

| Score | Anchor |
|---:|---|
| 1 | Irrelevant or a non-answer to an answerable question. |
| 2 | Adjacent topic only, or most requested parts are missing. |
| 3 | Main request addressed, but one requested aspect is missing or drift is noticeable. |
| 4 | All requested parts answered with only minor redundancy/drift. |
| 5 | Direct, concise, and complete response to the requested question. |

### Strict JSON output

```json
{
  "schema_version": "1.0",
  "query_id": "CV2-F-001",
  "faithfulness": {
    "score": 5,
    "reason": "Short reason.",
    "unsupported_claims": []
  },
  "correctness": {
    "score": 5,
    "reason": "Short reason.",
    "missing_or_incorrect_facts": []
  },
  "relevance": {
    "score": 5,
    "reason": "Short reason.",
    "irrelevant_or_missing_focus": []
  },
  "overall_reason": "Short summary."
}
```

Reject unknown fields, non-integer/out-of-range scores, mismatched query IDs, excessive reason lengths, and malformed lists. Retry at most once for transport/rate-limit, invalid JSON, or schema failure using the identical evaluation inputs. Do not retry a low score. If the retry fails, persist the sanitized failure, set `judge_valid=false`, exclude it from means, and report `valid_rows / attempted_rows` plus failure reasons.

## 6. Human calibration

Before viewing agreement, freeze 30 rows stratified by course, difficulty, visual dependency, single/multi-document status, and score distribution. Have humans apply the identical anchors while blinded to judge scores. Prefer two independent raters and save their labels before adjudication.

Report quadratic-weighted Cohen's kappa for each dimension against adjudicated human labels, exact agreement, and the 5x5 confusion matrix. Spearman correlation may supplement but not replace ordinal agreement.

## 7. Production-agent evaluation

The 10-query adopted result is genuine production LangGraph evidence, but it predates five current specialists. The 36-case paraphrase result is deterministic contract testing and must never be called real-model accuracy.

Freeze a compact 16-case set before execution: two existing natural cases for each of academic answer, concept explanation, exercise generation, session planning, tutor discovery, scheduling, guard rejection, and clarification/no-answer. Each row must label:

- expected validated route and in-order trajectory;
- expected tool name;
- important arguments, scored independently from tool name;
- expected task outcome and whether a side effect is allowed;
- answerability and guard expectation.

Run the production graph sequentially with the real supervisor. Keep Calendar/Gmail side effects fake or stop before confirmation. Compute:

- routing accuracy and a full expected-vs-actual confusion matrix;
- tool-name accuracy;
- important-argument accuracy;
- invented-tool rate;
- in-order trajectory match, allowing harmless framework bookkeeping;
- task completion, supervisor decisions/steps, and latency.

Estimated calls are 16 full graph runs and roughly 32-48 supervisor decisions. Record actual specialist/tool/generation calls rather than estimating them in the result.

## 8. Required failure analyses

Use genuine saved failures; do not relabel a case just to fill a category.

1. **Prompt failure — AGENT-002 route:** the baseline instructions failed to preserve an evidence-only completion request. Explicit completion modes changed the route from `retrieval -> answer -> FINISH` to `retrieval -> FINISH`. Its historical incorrect answer score was later identified separately as an evaluation-design/checker mismatch.
2. **Design failure — AGENT-001:** the baseline graph could not express useful document-details-only completion. The adopted completion mode fixed the route. Keep AGENT-008 visible as a remaining retrieval-design failure: required cross-document evidence did not enter the top five.
3. **Model failure — ADK-STATE-006:** the real ADK coordinator selected `answer_specialist` instead of `FINISH` for a completed grounded answer. The ADK candidate was rejected and LangGraph retained. This is honest model-failure evidence, but not a same-candidate repaired after-run; label that before/after requirement partial until a directly comparable run exists.

Every write-up must show the saved input/state, expected and actual behavior, root cause, single repair variable, before/after metric, and limitations.

## 9. Execution order and resumability

1. Offline materialize missing Precision@3/@5 and the two comparison tables from saved rankings.
2. Freeze the 16-case agent sidecar and hashes.
3. Run the 60 generation rows sequentially; save after each row.
4. Run the judge sequentially; save after each valid or terminally failed row.
5. Run the 16 production-agent cases sequentially; save after each case.
6. Freeze and label the 30-row human calibration sample.
7. Produce the final requirement matrix and failure analyses from immutable artifacts.

Approximate external execution time is 15-30 minutes for generation, 10-25 minutes for judging, 6-12 minutes for agent runs, and 60-120 minutes for human calibration. Provider quotas can extend elapsed time. Each runner must persist configuration/input hashes first and refuse resume when they differ.

## 10. Claims that are not permitted

- Do not call deterministic injected-router tests real-model routing accuracy.
- Do not treat missing judge rows as zero or silently omit them.
- Do not report global and course-filtered results as paired over 60 rows.
- Do not use fuzzy evidence matching or alter frozen relevance labels.
- Do not present the rejected ADK or document-balanced retrieval candidates as production.
- Do not tune questions, prompts, K, or filters after seeing final results.
