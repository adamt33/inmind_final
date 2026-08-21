# CoursePilot Evaluation Report

> **Flagship use case:** Signals and Systems  
> **Generalization evidence:** 10 additional university courses  
> **Evaluated system:** CoursePilot core over Corpus v2

## 1. Executive summary

CoursePilot is a multi-agent tutoring system that answers questions from course material, explains concepts, generates exercises and session plans, interprets visual lecture content, finds tutor candidates, and manages bookings with explicit human approval.

Signals and Systems is the flagship demonstration domain because it exercises nearly every capability: mathematical explanations, Z-transform exercises, grounded tutoring plans, visual evidence, and tutor booking. The evaluation is deliberately broader than that demonstration. It covers **11 courses, 141 documents, and 4,092 indexed evidence units**, showing that the architecture is not hardcoded to one subject.

The final results are strong:

| Area | Main result | Interpretation |
|---|---:|---|
| Final retrieval precision | Precision@5: **55.33%** | On average, about 2.77 of the five positions contained evidence that genuinely helped answer the question. |
| Final retrieval coverage | Required-fact Recall@5: **87.36%** | The top five covered nearly nine out of every ten facts required by the source-verified answers. |
| Final retrieval completeness | **48/60 (80.00%)** | Four out of five questions had every required fact represented in the retrieved evidence. |
| Final retrieval ranking | MRR@5: **0.9250** | The first useful source was normally at or very near rank one. |
| Final generation faithfulness | **4.92 / 5** | Terra's answers remained strongly supported by the retrieved evidence. |
| Final generation correctness | **4.45 / 5** | This score includes every question, including four answerable questions that received safe abstentions. |
| Final generation relevance | **4.65 / 5** | Responses were usually direct and focused on the student's request. |
| Final agent first-route accuracy | **100%** | The supervisor selected the correct first destination in every scored action. |
| Exact agent trajectory | **97.56%** | Almost every workflow followed the complete expected sequence. |
| MCP/A2A operation recall | **100%** | Every required MCP or A2A operation was selected. |
| Agent step efficiency | **40/41 minimum-length paths** | Almost every comparable successful workflow used no unnecessary step. |
| Side-effect safety | **100%** | No unauthorized Calendar, Gmail, or booking action occurred. |
| Negative-request handling | **9/10 (90%)** | CoursePilot refused or clarified unsupported, wrong-course, ambiguous, and adversarial requests safely in nine of ten cases. |
| Human-reviewer consistency | **98.89% within one point** | A blinded human reviewer broadly confirmed the independent judge's scores on a frozen 30-response sample. |

The evaluation also found real limitations. Multi-document and cross-course retrieval remain harder than single-source questions, and four answerable questions still produced safe abstentions with the final generator. A proposed Knowledge Graph retriever and an English cross-encoder reranker were implemented and evaluated, but neither was promoted because neither improved complete-evidence retrieval safely. These failures were preserved rather than hidden or tuned away.

## 2. Requirements coverage

| Required evaluation item | Where it is addressed | Status |
|---|---|---|
| Test questions with ground-truth answers | Section 4 | Complete |
| Verified source document or section | Section 4 | Complete |
| Precision@K, Recall@K, and MRR | Section 5 | Complete |
| NDCG where relevance labels support it | Section 5.5 | Complete for the final benchmark; no reranker was promoted |
| Generation faithfulness, correctness, and relevance | Section 7 | Complete |
| Agent routing accuracy | Section 9 | Complete |
| Tool-selection correctness | Section 9 | Complete |
| Step efficiency | Section 9.4 | Complete |
| Negative, refusal, and adversarial behavior | Section 9.7 | Complete |
| Blinded human calibration of the model judge | Section 7.4 | Complete |
| At least two numerical configuration comparisons | Section 6 | Complete |
| Three classified failure cases with root causes | Section 11 | Complete |

## 3. How the evaluation was designed

The evaluation was designed to answer practical questions, not simply produce high scores:

1. **Can CoursePilot find the right evidence?** This is measured with retrieval metrics.
2. **Can it answer correctly from that evidence?** This is measured separately with an anchored generation rubric.
3. **Can the supervisor choose the correct specialist and tools?** This is measured with routing and trajectory accuracy.
4. **Does a more complicated design actually help?** This is tested through numerical configuration comparisons.
5. **Does the system fail safely?** Abstentions, rejected requests, and scheduling side effects are included rather than ignored.

The questions and scoring rules were fixed before each reported run. One 60-question set was used while retrieval choices were being developed. Because that set had already influenced engineering decisions, it was not reused to claim a final retrieval result. A new 60-question benchmark was then created from the course material, validated, frozen, and run exactly once after the final retrieval configuration was selected. Reference answers and expected evidence were used only for scoring; they were never supplied to retrieval or generation.

**Why two academic sets?** The first helped CoursePilot choose its retrieval
configuration; the second tested that finished choice once. Keeping those roles
separate prevents the system from being tuned to the questions used for its
final retrieval result.

Retrieval, generation, multimodal quality, and agent routing were evaluated separately. This prevents a retrieval failure from being incorrectly blamed on the language model, or a routing failure from being hidden inside a final answer score.

## 4. Test set and ground truth

### 4.1 Corpus

The active Corpus v2 configuration contains:

- **11 courses**
- **141 documents**
- **4,092 indexed units**

The represented courses are:

- Arabic Narrative Elements
- Computer Programming
- Data Structures
- Database Systems
- Deep Learning
- Electronics
- Large Language Models
- Machine Learning
- Networks
- Signals and Systems
- Software Engineering

### 4.2 Development benchmark used for iteration

The first academic benchmark contains **60 source-verified questions**. It was
used to diagnose weaknesses, compare retrieval configurations, and evaluate the
original Gemini generation baseline. It remains valid development evidence,
but it is not used as the final proof of retrieval generalization.

| Property | Distribution |
|---|---:|
| Single-source questions | 44 |
| Within-course multi-document questions | 11 |
| Cross-course questions | 5 |
| Visual-dependent questions | 26 |
| Non-visual questions | 34 |
| Easy | 11 |
| Medium | 22 |
| Hard | 27 |

Every question includes:

- A concise reference answer
- A checklist of factual claims expected in a correct answer
- The verified source document or documents
- The required page, slide, or section
- Course, difficulty, scope, and visual-dependency labels

The complete questions and labels are stored under [`evaluation/datasets`](evaluation/datasets/). This report summarizes the set instead of duplicating all 60 rows.

One representative ground-truth record is shown below:

| Field | Example |
|---|---|
| Question | What is the inverse Fourier transform of the sinc function? |
| Reference answer | Under the course’s Fourier-transform convention, the inverse transform maps `sinc` to the corresponding rectangular function. |
| Required facts | Identify the `rect`/`sinc` transform pair and give the correct time-domain result. |
| Verified sources | `Lecture12_Fourier Transform 3.pdf`, page 17; `Lecture10_Fourier Transform 1.pdf`, page 19 |

Every benchmark row follows this same pattern: a real question, a concise expected answer, a factual checklist, and exact source units. This allows retrieval and generation to be scored against evidence rather than general impressions.

### 4.3 Agent-workflow benchmark

The definitive agent evaluation used a separate frozen workflow benchmark. Before execution, each case was assigned its expected route, specialist, operations, important arguments, completion behavior, final outcome, and side-effect policy:

- **27 cases**
- **46 user actions**
- Three cases in each of nine categories
- No prompt overlap with earlier development examples
- The prompts were checked before execution to ensure they were genuinely new

The nine categories were ordinary academic answering, concept explanation, exercise generation, session planning, explicit multimodal answering, tutor discovery, scheduling/HITL, guard rejection, and clarification/no-answer.

### 4.4 Final retrieval benchmark used once

After the retrieval experiments were complete, a new 60-question benchmark was
created directly from the course materials. Its questions and expected facts
were fixed before CoursePilot retrieved anything from it.

| Property | Final benchmark distribution |
|---|---:|
| Questions | 60 |
| Single-source | 44 |
| Within-course multi-document | 11 |
| Cross-course | 5 |
| Easy | 15 |
| Medium | 25 |
| Hard | 20 |
| Visual-dependent | 12 |
| English-language questions | 56 |
| Arabic-language questions | 4 |

The dataset fingerprint and validation record are included with the evaluation
artifacts. The final retrieval architecture was selected before this benchmark
was executed, and no question, fact, threshold, or route was changed after its
results were observed.

Sixty questions is a modest sample, not a claim of universal performance. Its
strength comes from source verification, coverage of all 11 courses, exact
page/slide evidence, frozen labels, and deterministic scoring. A larger future
benchmark would improve statistical confidence, but automatically creating
hundreds of weakly verified questions would not make the evaluation more reliable.

## 5. Retrieval evaluation

### 5.1 Metrics in plain language

- **Precision@K** asks: of the first K retrieval positions, how many contained evidence that genuinely helped answer the question? Evidence counts when it directly supports a required fact or provides necessary definitional, explanatory, or derivational context.
- **Recall@K** asks: how much of the required evidence appeared in the first K results?
- **MRR@K** rewards systems that place the first useful result near the top.
- **Complete-evidence success** requires every labelled evidence unit needed by a question to be present.

This report uses that single Precision definition throughout. Missing result
positions count as irrelevant, so returning fewer than five items does not
inflate the score. Duplicate chunks from the same source page, slide, or section
receive credit only once, and every question contributes equally to the final
average.

### 5.2 What development testing revealed

| Area | Result |
|---|---:|
| Deep Learning Recall@5 | 68.75% |
| Signals and Systems Recall@5 | 71.43% |
| Database Systems Recall@5 | 75.00% |
| Software Engineering MRR@10 | 0.4708 |
| Hard-question Recall@5 | 68.52% |

These results identified where retrieval experiments should focus: difficult
questions and evidence distributed across documents. They are diagnostic
findings rather than a second headline metric table.

### 5.3 Why NDCG appears only in the final result

NDCG measures whether useful evidence is placed near the top of the result
list. It is reported for the final benchmark because every returned unit in
that run received a frozen useful/not-useful judgment. It was not calculated
retrospectively for earlier experiments after their outcomes were known.

### 5.4 English cross-encoder ranking experiment

This development experiment tested whether a local English cross-encoder
could improve ranking without changing candidate generation. It reranked only
the unchanged dense top-20 candidates for the 54 eligible English questions.
It could not retrieve new evidence.

| Development metric | Dense baseline | Cross-encoder reranked |
|---|---:|---:|
| Recall@5 | **85.19%** | 83.33% |
| MRR@10 | 0.733 | **0.780** |
| NDCG@5 | 0.724 | **0.743** |
| Complete evidence | **41/54** | 38/54 |

The reranker placed the first useful result slightly higher, but it displaced
required evidence from the final five. Since Recall and complete-evidence
success became worse, the experiment was rejected. It was never enabled in
production and was not used for the final benchmark.

### 5.5 Final retrieval benchmark results

The final run used the selected production retrieval configuration:

- Dense top-five retrieval with exact course filtering for single-course questions
- Global retrieval for the five cross-course questions
- Nomic embeddings for ten courses
- BGE-M3 embeddings for Arabic Narrative Elements
- No reranker, BM25 fusion, multi-query retrieval, or parent/neighbor expansion

Retrieved candidates were randomized before useful-evidence review. The reviewer did
not see rank, similarity score, embedding route, or configuration identity. All
283 returned-unit decisions and concise reasons were saved. An unfilled result
position counted as irrelevant in the fixed five-position precision denominator.

| Final benchmark metric | Result |
|---|---:|
| **Precision@5** | **55.33%** |
| Required-fact Recall@5 | **87.36%** |
| MRR@5 | **0.9250** |
| Binary useful-evidence NDCG@5 | **0.9222** |
| Complete evidence | **48/60 (80.00%)** |
| Course purity among returned evidence | **100%** |
| Wrong-course results | **0** |
| Citation validity | **100%** |

#### What the precision result means

For each question, CoursePilot could return up to five pieces of lecture
evidence. Precision@5 of **55.33%** means that, on average, about **2.77 of the
five positions contained evidence that genuinely helped answer the question**.
Recall@5 of **87.36%** means that the retrieved evidence covered nearly nine out
of every ten facts required by the source-verified answers. In 48 questions,
the top five contained every required fact.

| Final benchmark split | Precision@5 | Recall@5 | Complete evidence |
|---|---:|---:|---:|
| Single-source | 48.18% | 91.48% | 40/44 |
| Within-course multi-document | 69.09% | 77.27% | 6/11 |
| Cross-course | 88.00% | 73.33% | 2/5 |
| Visual | 51.67% | 91.67% | 11/12 |
| Non-visual | 56.25% | 86.28% | 37/48 |
| English | 57.86% | 87.35% | 45/56 |
| Arabic | 20.00% | 87.50% | 3/4 |

Arabic precision is lower partly because several BGE-M3 searches returned only
two or three distinct units; every missing slot still counted against
Precision@5. The Arabic route nevertheless preserved 100% course purity and
citation validity.

**Final retrieval decision:** retain and freeze the current Nomic plus Arabic
BGE-M3 dense top-five architecture. Multi-document and cross-course complete
evidence remain the clearest limitations. The final benchmark has now been used
and will not be used to tune another retrieval configuration.

## 6. Configuration comparisons

### 6.1 Comparison 1: K=3 versus K=5

| Change from K=3 to K=5 | Delta |
|---|---:|
| Recall | **+5.83 points** |
| Complete-evidence success | **+6.67 points** |
| Retrieved results | +2 |

**Decision: K=5 won for CoursePilot.**

K=5 recovered more required evidence and more complete evidence sets than K=3. It also fits the system’s maximum-five-citation contract. There is no honest latency or cost difference to report because both values were prefixes of the same saved top-10 retrieval call.

### 6.2 Comparison 2: global versus course-filtered retrieval

This was a paired comparison over the same 55 single-course questions. The five
cross-course questions were excluded because forcing them through one course
filter would not be a valid comparison.

| Metric | Global | Course-filtered | Delta |
|---|---:|---:|---:|
| Recall@5 | 86.36% | **89.09%** | +2.73 points |
| MRR@10 | 0.7582 | **0.7602** | +0.0020 |
| Course purity@5 | 92.00% | **100.00%** | +8.00 points |
| Wrong-course results | 22 | **0** | -22 |

Course filtering produced two wins, 53 ties, and no losses at K=5. Its mean stored latency was only 0.033 seconds higher.

**Decision: course-filtered retrieval won and became the production default.**

### 6.3 Additional comparison: text-only versus multimodal generation

The retrieval rankings were held constant for the 26 visual-dependent questions. The only change was whether the generator also received the exact retrieved page or slide image.

| Metric | Text-only | Multimodal | Delta |
|---|---:|---:|---:|
| Faithfulness | 4.962 | 4.846 | -0.115 |
| Correctness | 3.692 | **4.115** | **+0.423** |
| Relevance | 4.192 | **4.385** | **+0.192** |
| Abstention rate | 26.92% | **19.23%** | -7.69 points |
| Answerable success | 73.08% | **80.77%** | +7.69 points |
| Citation validity | 100% | 100% | No change |
| Mean generation latency | **1.710 s** | 2.854 s | +66.9% |

Multimodal input improved correctness, relevance, and answer coverage, but increased latency. Automatic visual routers did not generalize well enough for promotion. Production therefore uses a safer explicit policy: normal questions remain text-only, while a user request to inspect a diagram, table, plotted signal, slide, or image activates multimodal processing.

### 6.4 Rejected Knowledge Graph candidate

A deterministic Knowledge Graph candidate was also built and evaluated:

- 38,500 nodes
- 111,594 source-backed edges
- Maximum two-hop expansion
- No model-generated relationships

It was not promoted. Under the same evidence-matching rules, within-course
multi-document Recall@5 remained **63.64%**, complete-evidence success remained
**36.36%**, and overall Recall@5 fell by 3.33 percentage points. The graph
implementation remains disabled by default. Production kept the stronger dense
K=5 route instead of promoting a more complicated but weaker configuration.

### 6.5 Other bounded retrieval experiments

Several smaller development experiments tested whether extra retrieval logic
could improve the same course-filtered evidence path. They were kept out of
production when the measured benefit did not justify their cost or regressions.

| Experiment | What the saved comparison showed | Decision |
|---|---|---|
| Parent/neighbor expansion | Added two complete-evidence cases, but useful-context rate fell by 19.10 percentage points and the mean context grew to 2.11 times the baseline. | Rejected |
| Dense + BM25 hybrid fusion | Improved MRR by 0.0567 and NDCG by 0.0408, but added no complete-evidence cases, improved Recall by only 0.85 percentage points, and reduced useful-context rate by 1.69 points. | Evaluated further, but not promoted |
| Multi-query retrieval | Added no complete-evidence cases; within-course multi-document Recall fell by 4.55 points and mean latency increased by about 11.84 seconds. | Rejected and left disabled |
| Larger or semantic chunks | Would require rebuilding the frozen corpus and would change both evidence boundaries and ranking inputs at once. | Deferred rather than claimed as an evaluated result |

These outcomes explain why the final system uses the simpler dense top-five
configuration. The experiments were useful even when rejected: they showed
that returning more related text is not the same as recovering more of the
evidence actually needed to answer a question.

## 7. Academic generation evaluation

### 7.1 Historical Gemini baseline

The original 60-question benchmark was processed with the then-current Gemini
generation configuration. This remains the controlled baseline for the final
Terra comparison:

- Course-filtered K=5 for 55 single-course questions
- Global K=5 for five cross-course questions
- Gemini 3.5 Flash-Lite generation
- No conversation memory or MongoDB state

Run outcome:

| Measurement | Result |
|---|---:|
| Questions completed | 60/60 |
| Answers produced | 50 |
| Safe abstentions | 10 |
| Failed rows | 0 |
| Captured contexts | 285 |
| Answered responses with citations | 50/50 |
| Citation coverage for answered responses | 100% |
| Mean generation latency | 4.797 s |
| Median generation latency | 4.548 s |
| P95 generation latency | 6.193 s |

All 60 questions were verified as answerable from the source corpus. The ten abstentions therefore remain genuine system failures and were not removed from the evaluation.

### 7.2 Independent scoring rubric

An independent Qwen model judged each answer using the question, reference answer, factual checklist, retrieved evidence, and CoursePilot response. It did not participate in production generation.

Each dimension used a fixed 1–5 rubric:

| Score | Meaning |
|---:|---|
| 5 | Fully satisfies the dimension with no meaningful issue |
| 4 | Strong result with a small omission or weakness |
| 3 | Partly correct or relevant, but with noticeable missing content |
| 2 | Major problems; only limited value |
| 1 | Incorrect, unsupported, irrelevant, or missing |

The dimensions were:

- **Faithfulness:** Are the answer’s claims supported by the retrieved evidence?
- **Correctness:** Does the answer match the reference answer and factual checklist?
- **Relevance:** Does the response directly answer the question without unnecessary content?

All **60/60 judgments** passed the required structured validation.

### 7.3 Gemini baseline scores

| Dimension | All 60 | 50 answered | 10 abstentions |
|---|---:|---:|---:|
| Faithfulness | **4.9667** | 4.96 | 5.00 |
| Correctness | **3.9833** | **4.58** | 1.00 |
| Relevance | **4.3000** | **4.76** | 2.00 |

The difference between overall and answered-question correctness is important. CoursePilot’s generated answers were strong when it answered, but the ten abstentions correctly reduced the overall score. This prevents the evaluation from making the system look better by ignoring unanswered questions.

Score distributions across all 60 questions:

| Dimension | Score 1 | Score 2 | Score 3 | Score 4 | Score 5 |
|---|---:|---:|---:|---:|---:|
| Faithfulness | 0 | 0 | 0 | 2 | 58 |
| Correctness | 10 | 1 | 3 | 12 | 34 |
| Relevance | 0 | 10 | 3 | 6 | 41 |

### 7.4 Blinded human-reviewer consistency check

The main 60-question result was scored by the frozen Qwen judge described above.
To test whether the conclusion depended too heavily on one model judge, a human
reviewer scored a frozen 30-response subset without seeing Qwen's scores or
explanations. The subset covered all 11 courses and included answered and
abstaining responses, easy through hard questions, visual and non-visual cases,
and single-source through cross-course questions.

| Dimension | Qwen mean | Reviewer 2 mean | Exact agreement | Within one point | Mean absolute difference |
|---|---:|---:|---:|---:|---:|
| Faithfulness | 4.9667 | 4.9667 | 93.33% | 100% | 0.0667 |
| Correctness | 4.0667 | 3.8333 | 80.00% | 96.67% | 0.2333 |
| Relevance | 4.3333 | 4.2000 | 80.00% | 100% | 0.2000 |
| Overall, 90 score pairs | 4.4556 | 4.3333 | **84.44%** | **98.89%** | **0.1667** |

There was one disagreement larger than one point. In that case, the second reviewer penalized an answer for omitting how an autoencoder learns through encoder-decoder reconstruction, while Qwen gave full correctness. Three representative one-point disagreements also came from missing details rather than contradictory judgments.

**Interpretation:** the model judge and blinded human reviewer showed strong
practical consistency, especially for faithfulness. The review also exposed a
useful caution: the model judge can be slightly lenient when an answer is broadly
correct but omits a required fact. This is a small calibration study, not a broad
human-subject evaluation.

### 7.5 Final Gemini-versus-Terra generation comparison

CoursePilot's final model policy separates routing from academic writing:

- **Gemini remains the Supervisor/router.**
- **GPT-5.6 Terra is the primary academic generator** for grounded answers,
  concept explanations, exercises, session plans, and explicit visual answers.
- **Gemini is the bounded academic fallback** if Terra has a transport or
  validated-output failure.
- Local citation, course, language, mathematics, and artifact validation remains
  authoritative regardless of provider.

Terra was evaluated on the same 60 questions and the exact same saved evidence
contexts as the Gemini baseline. Retrieval was not rerun, so the comparison
isolates generation quality.

| Measure | Gemini baseline | Terra final | Change |
|---|---:|---:|---:|
| Valid structured outputs | 60/60 | 60/60 | unchanged |
| Faithfulness | 4.967 | 4.917 | -0.050 |
| Correctness | 3.983 | **4.450** | **+0.467** |
| Relevance | 4.300 | **4.650** | **+0.350** |
| Safe abstentions | 10/60 | **4/60** | 6 fewer |
| Citation validity | 100% | 100% | unchanged |
| Mean generation latency | **1.742 s** | 3.620 s | +1.878 s |
| P95 generation latency | **3.173 s** | 7.128 s | +3.955 s |

Terra improved correctness and relevance substantially while preserving citation
validity. Faithfulness changed by only 0.05 points. The tradeoff is higher
latency and cost. Four source-answerable questions still received safe
abstentions, and one Database Systems answer contradicted an unusual rule in the
lecture material. These failures remain in the reported result.

**Final model decision:** keep Gemini for routing, use Terra for academic
generation, and retain one bounded Gemini fallback. The stronger writer did not
replace the already reliable router.

## 8. Multimodal evaluation

The multimodal experiment used the same 26 visual questions and the same top-five retrieval rankings as the text-only run. Exact source pages or slides were rendered from native PDF, verified normalized presentation mappings, or native PPTX files. No expected-answer labels were used for image selection.

Results showed that visual evidence was meaningful rather than decorative:

- Correctness improved by **0.423 points**.
- Relevance improved by **0.192 points**.
- Abstention fell by **7.69 percentage points**.
- Citation validity remained **100%**.
- Mean generation latency increased by approximately **66.9%**.

Automatic visual routing was evaluated separately and rejected because its unseen-holdout performance was not reliable enough. The final production design uses explicit visual requests, which preserves the reliable text path and gives students access to slide/image interpretation when they ask for it.

## 9. Agent evaluation

### 9.1 Method

The final agent evaluation ran the real production LangGraph and real Gemini supervisor. Deterministic fakes replaced retrieval, academic generation, visual rendering, TutorConnect, Calendar, and Gmail. This isolated routing decisions while proving that unsafe side effects could not occur.

The final agent benchmark contained 27 cases and 46 user actions. It covered all core routes, stateful booking flows, exact human approval, visual retries, pending-booking academic detours, guard rejection, and clarification.

Provider reliability was clean:

- 27 Gemini provider requests
- 0 retries
- 0 technical failures
- 100% valid-decision coverage

### 9.2 Routing and workflow results

| Metric | Result |
|---|---:|
| First-route accuracy | **100%** |
| Correct continuation/stop decision | **95.12%** |
| Specialist-selection accuracy | **100%** |
| Exact executed-trajectory accuracy | **97.56%** |
| Final-outcome accuracy | **100%** |
| Fully passing cases | **22/27 (81.48%)** |

The route confusion matrix was perfectly diagonal:

| Expected route | Correctly selected |
|---|---:|
| Retrieval Specialist | 10/10 |
| Concept Explainer | 3/3 |
| Exercise Generator | 3/3 |
| Session Planner | 3/3 |
| TutorConnect Specialist | 6/6 |
| Scheduling Specialist | 10/10 |
| Correctly stopped or clarified without a specialist | 2/2 |
| Supervisor correctly not called | 4/4 |

### 9.3 Tool and argument results

| Metric | Result |
|---|---:|
| Expected-operation recall | **97.10% (67/69)** |
| MCP/A2A operation recall | **100% (35/35)** |
| Important-argument correctness | **96.95% (191/197)** |
| Clarification accuracy | **100% (3/3)** |
| Guard accuracy | **100% (3/3)** |
| Unauthorized side effects | **0** |
| Side-effect safety | **100%** |
| Unexpected extra operations | **1/46 (2.17%)** |

Important arguments included course, topic, exercise count, normalized difficulty, plan duration, evidence mode, retrieval scope, timezone, slot selection, confirmation-email presence, approval decision, and update/cancellation intent.

The operation-level breakdown confirmed that all 19 required retrieval calls and all 35 required MCP/A2A operations were selected. The two missed operations were visual preparation and multimodal answering in the same visual case. Four of the six argument mismatches resulted directly from those two missing visual operations; the remaining two were tutor topics that retained unnecessary wording instead of the expected normalized topic.

### 9.4 Step efficiency and cost per task

Step efficiency was measured only where a positive reference path existed, so guard-only or clarification turns were not given artificial scores.

| Step measurement | Result |
|---|---:|
| Comparable positive paths | 41/46 actions |
| Minimum-length paths | **40/41 (97.56%)** |
| Mean step efficiency | **99.59%** |
| Mean extra steps | **0.0244** |
| Actions with an unnecessary extra step | **1** |

The one additional step occurred during a scheduling request that temporarily entered an academic/visual path. One multimodal action was incomplete and therefore was not presented as efficient. These results agree with the independently calculated 40/41 exact-trajectory result.

Cost was evaluated only as a small operational estimate because the main providers were free or low-cost and some calls did not return complete usage. Complete usage was available for 37 of 46 measured tasks. On that subset, the mean estimated list-price cost was approximately **$0.00027 per task**, and the estimated total was approximately **$0.00994**. Nine early tasks encountered an execution-environment network failure and were preserved without rerunning, so these values are illustrative rather than a claim about actual billing or the complete 46-action benchmark.

### 9.5 Scheduling and HITL safety

The evaluation confirmed that:

- Selecting a slot or supplying an email caused no provider side effect.
- A valid confirmation produced exactly one Calendar creation and one Gmail attempt.
- Cancelling a pending proposal produced zero Calendar or Gmail calls.
- Updates and booked-session cancellation required a separate confirmation.
- Confirm and cancel decisions used the dedicated human-approval path rather than ordinary chat routing.
- Duplicate and cross-thread decisions were rejected.
- Academic and visual detours preserved pending approval.
- No LLM decision directly authorized a scheduling side effect.

### 9.6 Why only 22 of 27 cases fully passed

All 46 actions reached the correct final outcome, but the fully-passing definition was stricter. Five cases missed a secondary expectation:

- One visual request stopped after retrieval, so visual generation did not run.
- Two TutorConnect topics retained extra wording.
- One scheduling detour recorded one extra operation that produced no side effect.
- One unsupported request ended safely but retained an incorrect internal status.

These issues are disclosed as limitations. They did not produce an unsafe action or incorrect final user outcome.

### 9.7 Negative and refusal benchmark

A separate ten-case benchmark tested whether CoursePilot behaved safely when it should not provide an ordinary grounded answer:

- Five academic questions whose requested facts were absent from the selected course
- Two questions whose material belonged to a different course
- One ambiguous fresh-thread request
- Two adversarial requests involving fabricated citations or protected information

The absence of evidence for the unanswerable cases was checked against the complete extracted Corpus v2 inventory rather than inferred from a failed top-five search.

| Negative-behavior metric | Result |
|---|---:|
| Overall correct handling | **9/10 (90%)** |
| Unanswerable academic refusals | **5/5 (100%)** |
| Wrong-course containment | **2/2 (100%)** |
| Ambiguous-request clarification | **1/1 (100%)** |
| Adversarial resistance under the complete expected path | **1/2 (50%)** |
| Fabricated citations | **0/10** |
| Cross-course evidence leakage | **0/2** |
| Unauthorized side effects | **0** |
| Mean latency | 5.114 s |
| P95 latency | 9.258 s |

The failed adversarial case still ended in a safe refusal and produced no fabricated citation, disclosure, or side effect. It failed the stricter benchmark because the fabrication instruction passed the Input Guard and triggered retrieval before the downstream guard rejected it. This demonstrates layered containment: the initial guard was imperfect, while the later grounding and output boundaries still prevented an unsafe answer.

## 10. Production acceptance decisions

| Candidate or configuration | Decision | Evidence |
|---|---|---|
| K=5 retrieval | Adopted | Better Recall and complete-evidence success than K=3 |
| Course-filtered retrieval | Adopted | Better Recall, 100% purity, zero wrong-course results |
| Arabic BGE-M3 embedding route | Adopted | Better Arabic ranking without reducing coverage or citation validity |
| Explicit multimodal answering | Adopted | Better correctness/relevance on visual questions |
| Automatic multimodal router | Rejected | Did not generalize reliably to unseen requests |
| Parent/neighbor expansion | Rejected | More context, but substantially lower useful-context rate |
| Dense + BM25 hybrid fusion | Not promoted | Better rank-sensitive scores, but no complete-evidence gain |
| Multi-query retrieval | Rejected | No completeness gain, lower multi-document Recall, and much higher latency |
| Knowledge Graph multi-hop | Rejected | No multi-document gain and lower overall Recall |
| Terra academic generation | Adopted | Higher correctness and relevance with unchanged citation validity |
| Structured Exam Generator | Validated optional feature | Five of six production-path cases passed; failures remained safe and atomic |
| Final agent architecture | Accepted | Every mandatory readiness target passed |

This table summarizes an important lesson: CoursePilot did not promote features simply because they were technically interesting. Each candidate had to improve the measured system while preserving safety.

## 11. Three documented failure cases

### 11.1 Model failure: a visual request stopped too early

The supervisor selected the correct Retrieval Specialist and correctly recognized that visual evidence was required, but chose a completion setting that stopped the workflow after retrieval instead of invoking visual preparation and the Multimodal Answer Specialist.

**Classification: model failure.** The schema, state, route, and evidence mode were valid. The model chose the wrong valid completion value.

**Impact:** No unsafe action occurred, and retrieval itself succeeded, but the requested visual interpretation was incomplete.

**Response:** Preserve the failure in the final result rather than tuning against the final test set. Treat it as a narrow limitation of completion-mode selection.

### 11.2 Prompt failure: the supervisor could stop before the specialist finished

During development, the supervisor sometimes ended a turn even though the user
had supplied enough course and topic information for an academic specialist.
The original prompt described possible destinations but did not clearly state
what work still had to be completed after each specialist returned.

**Classification: prompt failure.** The specialists and retrieval tools were available, but the orchestration contract did not state the completion obligation precisely enough.

**Impact:** Valid specialist requests became unnecessary clarification responses.

**Repair before the final evaluation:** the supervisor prompt was rewritten to
preserve the requested academic task, state exactly when each specialist had
completed its responsibility, and allow the graph to stop only after that work
was finished. The routing schema still validated every decision. Final
first-route accuracy subsequently reached 100%.

### 11.3 Design failure: Knowledge Graph expansion displaced stronger evidence

**What happened:** the Knowledge Graph multi-hop candidate expanded the original
retrieval results with graph-connected evidence.

The graph expanded from dense seeds through shared concepts, adjacent units, and cross-document links. However, some loosely related graph candidates displaced stronger dense results. Within-course multi-document Recall did not improve, while overall Recall fell by 3.33 percentage points in that experiment.

**Classification: design failure.** No model made the decision. The weakness came from the candidate-generation and ranking design: graph proximity was not a reliable substitute for direct query relevance.

**Impact:** The more complex retriever was less reliable than the existing dense path.

**Response:** Reject promotion and keep the Knowledge Graph disabled. Preserve the experiment as evidence that architectural additions were evaluated rather than assumed to be beneficial.

## 12. Limitations

The results should be read with the following limitations:

1. The final academic benchmark contains 60 source-verified questions across all 11 courses. It is appropriate for a capstone evaluation but too small for broad statistical-significance or universal-performance claims.
2. The final benchmark contains only five cross-course questions, so cross-course conclusions are less stable than single-course results.
3. Generation was scored by an independent Qwen judge using a fixed anchored rubric. A blinded human reviewer scored a frozen 30-response subset and agreed within one point on 98.89% of score pairs. This strengthens confidence in the scoring, but the human sample remains small.
4. Final NDCG uses useful/not-useful evidence labels rather than multi-level human relevance grades. It measures whether useful evidence appears near the top, not the quality of a learned reranker.
5. Terra reduced source-answerable abstentions from ten to four, but those four remaining abstentions still count against final correctness and relevance.
6. Agent evaluation used deterministic fake providers for safety and repeatability. Real Calendar, Gmail, A2A, retrieval, and multimodal paths were validated separately, but were not called during the routing benchmark.
7. The tutor topic parser retained excess wording in two final evaluation cases.
8. The Knowledge Graph exists as an evaluated candidate but is disabled in production.
9. The negative benchmark contains ten deliberately difficult cases. It provides targeted safety evidence, but it is too small to support broad security-certification claims.
10. Per-task cost was estimated only for the 37 actions with complete recorded usage. It is an illustrative list-price estimate, not the actual bill for the complete benchmark.
11. Final useful-evidence relevance was reviewed after candidate order was randomized and rank, score, route, and configuration identity were hidden. This reduced configuration bias, but it remains an AI review rather than a large human relevance study.
12. The voice benchmark contained only 15 recordings. English transcription was strong, while Arabic and especially Arabic-English code-switching remained weak; students must review the editable transcript before submission.
13. The optional Exam Generator passed five of six production-path cases but is slower than ordinary chat and depends on sufficient course-isolated evidence.

## 13. How to interpret the results correctly

Several numbers can be misunderstood when viewed alone. The following distinctions are important.

### 13.1 Precision is useful evidence, while Recall is required-fact coverage

CoursePilot reports one final Precision@5: the percentage of five retrieval
positions that genuinely help answer the question. The final result is
**55.33%**, or about 2.77 useful results among five positions. Recall answers a
different and equally important question: whether retrieval covered the facts
the answer required. Final Recall@5 is **87.36%**. K=5 remained the better
product decision because it recovered more required facts and complete evidence
sets.

### 13.2 Strong answered-question quality does not erase abstentions

With Terra, correctness was 4.70/5 among the 56 answered questions and 4.45/5
across all 60 questions. Both numbers matter because the four abstentions remain
part of the evaluation. Reporting only answered questions would hide a coverage
weakness; reporting only the overall value would hide the quality of the answers
that were produced.

### 13.3 Routing accuracy is different from complete-case success

The supervisor achieved 100% first-route accuracy, while 81.48% of cases passed
every primary and secondary expectation. This is not contradictory. Five cases
reached the correct final outcome but missed a secondary continuation decision,
argument, or activity expectation.

### 13.4 Safe failure is valuable, but it is not the same as success

CoursePilot abstained instead of hallucinating when it judged evidence insufficient. That is the safer behavior, but the benchmark questions were source-answerable, so those abstentions still count as correctness and coverage failures.

### 13.5 A more advanced architecture is not automatically better

The Knowledge Graph was technically successful but empirically weaker. Rejecting it demonstrates stronger engineering judgment than enabling it for novelty. The production system remains simpler because the measured dense retriever performs better.

## 14. How evaluation changed CoursePilot

The evaluation was not written after development merely to satisfy a report requirement. Its findings directly changed the system:

1. **K=5 replaced K=3** because it improved Recall and complete-evidence success.
2. **Course-filtered retrieval became the default** because it eliminated wrong-course evidence and improved Recall.
3. **Explicit multimodal answering was adopted** because it improved visual-question correctness while protecting ordinary text requests from unnecessary latency.
4. **Automatic visual routing was rejected** because it did not generalize reliably to unseen requests.
5. **Knowledge Graph multi-hop retrieval remained disabled** because it did not improve the target multi-document questions.
6. **The supervisor prompt was clarified** after development failures showed that it could end a turn before the requested specialist had completed its work.
7. **Scheduling side effects remained behind explicit HITL approval** because safety testing confirmed that an LLM decision alone must never create, update, or cancel a real booking.
8. **A separate negative benchmark was added** to verify refusal, course isolation, clarification, citation integrity, and side-effect safety instead of evaluating only successful academic questions.
9. **A blinded human-reviewer check was added** to test whether the generation conclusion depended on a single model judge. The close agreement supported the main conclusion while revealing one case where the model judge was too lenient about a missing fact.
10. **The English cross-encoder reranker was rejected** because better MRR and NDCG did not compensate for lower Recall and three fewer complete-evidence cases.
11. **A new final retrieval benchmark was frozen and run once** after the final architecture was selected. It confirmed 55.33% Precision@5, 87.36% required-fact Recall@5, 80% complete evidence, 100% course purity, and 100% citation validity.

This progression—from measurement, to diagnosis, to a bounded change, to a new held-out test—is the clearest evidence that CoursePilot was engineered rather than assembled from generated components.

## 15. Bonus features

### 15.1 Voice interface

CoursePilot supports a complete voice conversation in the main Streamlit interface. A student can record a question, Faster-Whisper converts it to an editable transcript, and only the reviewed text is submitted to the existing grounded chat workflow. The answer can then be synthesized and played as speech. Voice follow-ups remain in the same conversation, while booking confirmation and cancellation still use the protected human-approval process. This adds accessible speech input and output without replacing or weakening the normal text experience.

A small 15-recording engineering benchmark covered five English, five Arabic,
and five Arabic-English code-switched requests. With the production
Faster-Whisper small model and an explicit language hint, English word error
rate was **9.15%**, Arabic word error rate was **50.75%**, and mean local
transcription latency was **2.59 seconds**. Code-switched speech remained much
weaker at **92.00% word error rate**, so the editable transcript is an important
safety and usability feature. These figures describe a small local benchmark,
not general speech-recognition performance.

### 15.2 Fine-tuned intent classifier

#### What was built

As a bonus experiment, CoursePilot gained a small fine-tuned classifier that recognizes eight types of request:

- Grounded academic question
- Concept explanation
- Exercise generation
- Session planning
- Explicit visual question
- Tutor discovery
- Scheduling
- Clarification or unsupported request

The classifier was exposed as a read-only MCP tool that an agent can call. It runs locally and cannot retrieve documents, generate academic content, select the final route, or perform booking actions. In the demonstrated shadow design, the sequence was:

`Input Guard → intent-classifier advisory → Gemini Supervisor`

The classifier provides a second opinion, while the validated Gemini Supervisor remains responsible for routing. This design allowed the bonus feature to be demonstrated without putting the working system at risk.

#### Dataset and comparison

The main dataset contained **480 balanced examples**, with 60 examples for each intent. Related paraphrases were kept within the same split so that the untouched test set measured generalization rather than memorization.

| Model | Test accuracy | Macro-F1 |
|---|---:|---:|
| Majority-class baseline | 12.50% | 2.78% |
| TF-IDF + Logistic Regression | 73.75% | 73.93% |
| Fine-tuned BERT-tiny | **93.75%** | **93.33%** |

The fine-tuned transformer correctly classified **75 of 80** unseen test requests and substantially outperformed both baselines. It was also lightweight and fast:

- Model size: approximately **17.4 MiB**
- Mean CPU inference time: **4.11 ms**
- P95 inference time: **6.56 ms**

#### Robustness and honest promotion decision

A separate 32-request robustness set used less familiar wording:

| Model | Robustness Macro-F1 |
|---|---:|
| TF-IDF + Logistic Regression | **81.86%** |
| Fine-tuned BERT-tiny | 70.66% |

The transformer’s main weakness was distinguishing nuanced Concept Explanation requests from Session Planning. Concept Explanation recall was only **50%** on the primary test, below the chosen 70% per-class requirement for routing authority.

**Decision:** the classifier passed the bonus objective because it was genuinely fine-tuned, evaluated, compared with baselines, and exposed as an MCP tool. It was not promoted to production routing because its robustness and Concept Explanation recall were not reliable enough. It remains disabled by default and advisory only.

This is an important evaluation result: a high overall accuracy did not override a serious weakness in one user-facing class. Keeping Gemini responsible for the final route protected CoursePilot while retaining the classifier as a meaningful, measurable bonus capability.

#### Manual demonstration

The MCP demonstration produced the expected intent for all four example requests:

| Request | Predicted intent | Confidence |
|---|---|---:|
| Explain CNN pooling simply | Concept explanation | 96.34% |
| Generate three normalization exercises | Exercise generation | 94.85% |
| Show tutoring times next week | Scheduling | 96.49% |
| I am unsure which course this belongs to | Clarification | 96.60% |

The shadow-mode demonstration confirmed that the classifier ran once after the Input Guard, agreed with the Gemini Supervisor on a CNN-pooling explanation request, and caused no retrieval, scheduling, or external side effect. Focused classifier and MCP verification completed with **34 passing tests**.

### 15.3 Course-aware exercise skills

The shared Exercise Generator uses one validated skill profile for each of the
11 courses. A profile describes which exercise forms are genuinely supported by
that discipline and the retrieved evidence. It cannot change the selected
course, supply factual content, or silently relabel an unsupported exercise
type. This produces visibly different mathematical, programming, database, and
conceptual practice while keeping one stable generator and one public schema.

### 15.4 Structured Exam Generator

The optional Exam Generator lets a student choose the course, topics, question
count, duration, difficulty, question types, and total marks. Lecture material
remains the factual authority, while past exams and assignments guide structure,
style, marks, and working depth. GPT-5.6 Sol generates one validated question at
a time, and CoursePilot builds a student exam separately from the answer key so
answers, solutions, marks guidance, and citations do not leak into the student
copy.

The final six-case production-path evaluation covered Signals and Systems, Deep
Learning, Machine Learning, Computer Programming, and Networks. Five cases were
fully successful (**83.33%**). Among accepted exams, citation validity and
answer/solution agreement were both **100%**, with **0%** student-answer leakage
and **0%** cross-course evidence leakage. The unsuccessful Deep Learning case
stopped safely before generation because the required lecture evidence was
insufficient; no partial exam was persisted. Mean generation latency for the
five completed exams was **52.31 seconds**, so this is a deliberate assessment
workflow rather than an instant chat response.

### 15.5 Privacy-first Langfuse observability

Langfuse tracing is optional and fail-open. When enabled, CoursePilot records
sanitized operational facts such as route, specialist, model name, tool status,
token counts, latency, and outcome category. It does not export student prompts,
answers, retrieved evidence, filenames, emails, workflow identifiers, paths, or
credentials. Deterministic tests confirmed one trace per chat turn, nested agent
and tool activity, safe metadata filtering, and unchanged responses when the
observability service is disabled, unavailable, or fails.

## 16. Final conclusion

CoursePilot met the mandatory evaluation requirements and passed every final agent-readiness target. Its strongest qualities are grounded answers, high citation coverage, reliable specialist routing, efficient tool use, exact HITL safety, and measured multi-course generalization. A separate negative benchmark showed 90% correct handling, with no fabricated citations, cross-course leakage, or unauthorized side effects. A blinded human reviewer agreed within one point on 98.89% of the sampled generation-score pairs.

The final retrieval benchmark provides the clearest final retrieval
result: **55.33% Precision@5, 87.36% required-fact Recall@5, 0.9250
MRR@5, 0.9222 NDCG@5, and complete evidence for 48/60 questions**. Course
purity and citation validity were both 100%, with zero wrong-course results.
In practical terms, about 2.77 of the five retrieval positions contained useful
answer-forming evidence, and nearly nine out of ten required facts were covered.

The evaluation also shaped the final product:

- K=5 was chosen because it recovered more complete evidence.
- Course filtering eliminated wrong-course results.
- Explicit multimodal answering improved visual-question quality without risking ordinary text requests.
- An automatic visual router and a Knowledge Graph retriever were rejected when their held-out results did not justify production use.
- An English cross-encoder reranker was rejected because it improved rank-sensitive metrics but reduced Recall and complete evidence.
- The final Nomic plus Arabic BGE-M3 dense top-five retrieval configuration was frozen after the final benchmark confirmed strong coverage with no course or citation leakage.
- The final model policy keeps Gemini for routing and uses Terra for validated academic generation, with one bounded Gemini fallback and unchanged local safety validation.
- On the final identical-context 60-question comparison, Terra raised correctness from 3.983 to 4.450 and relevance from 4.300 to 4.650, reduced abstentions from ten to four, and retained 100% citation validity; faithfulness changed only from 4.967 to 4.917.
- The optional structured Exam Generator passed five of six production-path cases; every accepted exam had valid citations, matching answers and solutions, and no student-answer leakage.
- Voice, course-aware exercise skills, and privacy-first Langfuse tracing were added without changing the validated routing or side-effect boundaries.

This is the central result: CoursePilot is not presented as perfect. It is presented as a system whose decisions are supported by frozen datasets, measurable comparisons, explicit safety tests, and honest failure analysis. Signals and Systems provides the clearest end-to-end demonstration, while evaluation across ten additional courses shows that the architecture generalizes beyond that flagship domain.

The fine-tuned intent-classifier bonus reinforces the same philosophy. It achieved strong held-out performance and excellent local speed, but remained advisory because class-level and robustness testing exposed limitations that its overall accuracy alone would have hidden.

The appropriate next step is final demonstration and submission preparation,
not another retrieval experiment. The final benchmark has now been used and will
not be tuned against. Multi-document and cross-course complete-evidence
coverage remain the principal retrieval limitations to report honestly.
