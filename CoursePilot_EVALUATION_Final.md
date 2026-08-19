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
| Generation faithfulness | **4.97 / 5** | Answers were very well supported by retrieved evidence. |
| Answered-question correctness | **4.58 / 5** | When CoursePilot answered, the content was usually correct. |
| Answered-question relevance | **4.76 / 5** | Answers stayed focused on the question. |
| Final agent first-route accuracy | **100%** | The supervisor selected the correct first destination in every scored action. |
| Exact agent trajectory | **97.56%** | Almost every workflow followed the complete expected sequence. |
| MCP/A2A operation recall | **100%** | Every required MCP or A2A operation was selected. |
| Agent step efficiency | **40/41 minimum-length paths** | Almost every comparable successful workflow used no unnecessary step. |
| Side-effect safety | **100%** | No unauthorized Calendar, Gmail, or booking action occurred. |
| Negative-request handling | **9/10 (90%)** | CoursePilot refused or clarified unsupported, wrong-course, ambiguous, and adversarial requests safely in nine of ten cases. |
| Independent reviewer consistency | **98.89% within one point** | A second independent reviewer broadly confirmed the anchored generation scores on a frozen 30-case sample. |

The evaluation also found real limitations. Multi-document and cross-course retrieval remain harder than single-source questions. Ten answerable development-benchmark questions produced safe abstentions. A proposed Knowledge Graph retriever and a later English cross-encoder reranker were implemented and evaluated, but neither was promoted because neither improved complete-evidence retrieval safely. These failures were preserved rather than hidden or tuned away.

## 2. Requirements coverage

| Required evaluation item | Where it is addressed | Status |
|---|---|---|
| Test questions with ground-truth answers | Section 4 | Complete |
| Verified source document or section | Section 4 | Complete |
| Precision@K, Recall@K, and MRR | Section 5 | Complete |
| NDCG where relevance labels support it | Section 5.7 | Complete for the final useful-evidence holdout; no reranker was promoted |
| Generation faithfulness, correctness, and relevance | Section 7 | Complete |
| Agent routing accuracy | Section 9 | Complete |
| Tool-selection correctness | Section 9 | Complete |
| Step efficiency | Section 9.4 | Complete |
| Negative, refusal, and adversarial behavior | Section 9.7 | Complete |
| Independent judge consistency check | Section 7.4 | Complete |
| At least two numerical configuration comparisons | Section 6 | Complete |
| Three classified failure cases with root causes | Section 11 | Complete |

## 3. How the evaluation was designed

The evaluation was designed to answer practical questions, not simply produce high scores:

1. **Can CoursePilot find the right evidence?** This is measured with retrieval metrics.
2. **Can it answer correctly from that evidence?** This is measured separately with an anchored generation rubric.
3. **Can the supervisor choose the correct specialist and tools?** This is measured with routing and trajectory accuracy.
4. **Does a more complicated design actually help?** This is tested through numerical configuration comparisons.
5. **Does the system fail safely?** Abstentions, rejected requests, and scheduling side effects are included rather than ignored.

The datasets and scoring rules were fixed before each reported run. The original 60-question academic set became development evidence after it had been used for retrieval experiments. A separate 60-question retrieval holdout was therefore created, validated, hashed, and frozen before the final retrieval configuration was run on it once. Reference answers and required evidence were used only for scoring; they were never supplied to the retriever or answer generator.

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

### 4.2 Historical academic development benchmark

The original academic benchmark contains **60 source-verified questions**. It
remains the historical benchmark for the generation evaluation and the earlier
retrieval comparisons. Because it was repeatedly used during retrieval
development, it is not presented as the untouched final retrieval holdout.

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

### 4.3 Agent-routing holdout

The definitive agent evaluation used a separate frozen holdout. Before execution, each case was assigned its expected route, specialist, operations, important arguments, completion mode, final outcome, and side-effect policy:

- **27 cases**
- **46 user actions**
- Three cases in each of nine categories
- Zero normalized prompt overlap with earlier routing datasets and development canaries
- The prompts were checked to ensure they did not repeat earlier development cases

The nine categories were ordinary academic answering, concept explanation, exercise generation, session planning, explicit multimodal answering, tutor discovery, scheduling/HITL, guard rejection, and clarification/no-answer.

### 4.4 Untouched final retrieval holdout

After the retrieval experiments were complete, a new 60-question benchmark was
created directly from the course materials. Its questions and expected facts
were fixed before CoursePilot retrieved anything from it.

| Property | Final holdout distribution |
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

The dataset was frozen with SHA-256
`d937382f3dea73f3750a393189e9b4d3b000f9fb01e5b9a22d4c729534ad671e`.
The final retrieval architecture was selected before the holdout was executed,
and no question, fact, threshold, or route was changed after seeing its results.

## 5. Retrieval evaluation

### 5.1 Metrics in plain language

- **Precision@K** asks: of the first K retrieval positions, how many contained evidence that genuinely helped answer the question? Evidence counts when it directly supports a required fact or provides necessary definitional, explanatory, or derivational context.
- **Recall@K** asks: how much of the required evidence appeared in the first K results?
- **MRR@K** rewards systems that place the first relevant result near the top. The development run reports MRR@10; the final top-five run reports MRR@5.
- **Complete-evidence success** requires every labelled evidence unit needed by a question to be present.

This report uses that single Precision definition throughout its development and final results. Missing result positions count as irrelevant, so returning fewer than five items does not inflate the score. Duplicate chunks from the same source page, slide, or section receive credit only once, and the primary results are macro-averaged so every question has equal weight.

### 5.2 Audited development-benchmark retrieval results

The saved production-dense rankings for the corrected development benchmark were rescored offline with the same useful-evidence definition used by the final holdout. No retrieval or model call was repeated. One visual-only Electronics case was excluded from text retrieval because its required relationship is absent from the indexed text.

| Development metric | Result |
|---|---:|
| **Precision@5** | **51.53% (152/295 positions)** |
| Required-fact Recall@5 | **86.44%** |
| MRR@10 | **0.7552** |
| Complete evidence | **46/59 (77.97%)** |
| Result-slot fill rate | 96.61% |

The source-content audit had already classified 282 of the 285 returned units. The remaining three were reviewed from the same saved evidence: two were relevant and one was irrelevant. The scorer verified all frozen input hashes and wrote versioned labels and metrics without changing the benchmark or rankings.

### 5.3 Development Precision@5 by question type

| Development split | Precision@5 |
|---|---:|
| Single source | 53.49% |
| Within-course multi-document | 45.45% |
| Cross-course | 48.00% |
| Visual but text-eligible | 60.00% |
| Non-visual | 45.29% |
| English | 53.70% |
| Arabic | 28.00% |

Multi-document questions remained the most difficult scope because the top five had to cover several facts from different sources. Arabic Precision was also lower because the BGE-M3 route sometimes returned fewer than five distinct results; the fixed five-position denominator correctly counted those empty positions as non-relevant.

### 5.4 Weakest areas

| Area | Result |
|---|---:|
| Deep Learning Recall@5 | 68.75% |
| Signals and Systems Recall@5 | 71.43% |
| Database Systems Recall@5 | 75.00% |
| Software Engineering MRR@10 | 0.4708 |
| Hard-question Recall@5 | 68.52% |

These results are useful development evidence. They show exactly where future retrieval work should focus: difficult questions and evidence distributed across documents.

### 5.5 Why NDCG was not added retrospectively to the development result

The development rescore provides binary useful-evidence labels for Precision@5, but it was not used to construct a new graded-ranking benchmark after experiments had already been observed. NDCG was therefore not added retrospectively. Precision, Recall, MRR, and complete-evidence success remain the appropriate development metrics.

The later final holdout is different: each returned unit received a frozen
binary useful-evidence judgment. That supports binary NDCG@5 for the final
run without claiming a graded-relevance reranker evaluation.

### 5.6 Final English cross-encoder experiment

The last development experiment tested whether a local English cross-encoder
could improve ranking without changing candidate generation. It reranked only
the unchanged dense top-20 candidates for the 54 eligible English questions.
It could not retrieve new evidence.

| Development metric | Dense baseline | Cross-encoder reranked |
|---|---:|---:|
| Recall@5 | **85.19%** | 83.33% |
| MRR | 0.733 | **0.780** |
| NDCG | 0.724 | **0.743** |
| Complete evidence | **41/54** | 38/54 |

The reranker placed the first useful result slightly higher, but it displaced
required evidence from the final five. Since Recall and complete-evidence
success became worse, the experiment was rejected. It was never enabled in
production and was not used for the final holdout.

### 5.7 Final untouched-holdout retrieval results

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

| Final holdout metric | Result |
|---|---:|
| **Precision@5** | **55.33%** |
| Required-fact Recall@5 | **87.36%** |
| MRR@5 | **0.9250** |
| Binary useful-evidence NDCG@5 | **0.9222** |
| Complete evidence | **48/60 (80.00%)** |
| Course purity among returned evidence | **100%** |
| Wrong-course results | **0** |
| Citation-provenance validity | **100%** |
| Result-slot fill rate | 94.33% |

#### What the precision result means

For each question, CoursePilot could return up to five pieces of lecture
evidence. Precision@5 of **55.33%** means that, on average, about **2.77 of the
five positions contained evidence that genuinely helped answer the question**.
Recall@5 of **87.36%** means that the retrieved evidence covered nearly nine out
of every ten facts required by the source-verified answers. In 48 questions,
the top five contained every required fact.

The audited development benchmark produced **51.53% Precision@5** under the
same relevance rule, while this untouched final holdout produced **55.33%**.
Because these are different question sets, the 3.80-point difference is
corroborating evidence rather than a claim of improvement caused by a new
retriever.

| Final holdout split | Precision@5 | Recall@5 | Complete evidence |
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
evidence remain the clearest limitations. The final holdout has now been used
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

This was a paired comparison over the same 55 non-cross-course questions.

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

It was not promoted. Within-course multi-document Recall@5 remained **63.64%** under that comparison’s frozen provenance policy, complete-evidence success remained **36.36%**, and overall Recall@5 fell by 3.33 percentage points. The graph implementation remains disabled by default. This was the correct engineering decision: production kept the stronger dense K=5 route instead of promoting a more complicated but weaker configuration.

## 7. Generation evaluation

### 7.1 Evaluation setup

All 60 benchmark questions were processed using the fixed production configuration:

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

### 7.2 Judge and anchored rubric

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

The strict final judge run produced **60/60 valid judgments**.

### 7.3 Generation scores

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

### 7.4 Independent reviewer consistency check

The main 60-question result was scored by the frozen Qwen judge described above. To test whether the conclusion depended too heavily on one judge, a second independent reviewer scored a frozen 30-case subset without seeing Qwen's scores or explanations. The subset covered all 11 courses and included answered and abstaining responses, easy through hard questions, visual and non-visual cases, and single-source through cross-course questions.

| Dimension | Qwen mean | Reviewer 2 mean | Exact agreement | Within one point | Mean absolute difference |
|---|---:|---:|---:|---:|---:|
| Faithfulness | 4.9667 | 4.9667 | 93.33% | 100% | 0.0667 |
| Correctness | 4.0667 | 3.8333 | 80.00% | 96.67% | 0.2333 |
| Relevance | 4.3333 | 4.2000 | 80.00% | 100% | 0.2000 |
| Overall, 90 score pairs | 4.4556 | 4.3333 | **84.44%** | **98.89%** | **0.1667** |

There was one disagreement larger than one point. In that case, the second reviewer penalized an answer for omitting how an autoencoder learns through encoder-decoder reconstruction, while Qwen gave full correctness. Three representative one-point disagreements also came from missing details rather than contradictory judgments.

**Interpretation:** the two reviewers showed strong practical consistency, especially for faithfulness. The check also exposed a useful caution: the primary judge can be slightly lenient when an answer is broadly correct but omits a required fact. This is an independent second-model consistency check, not a human study, and no human-agreement statistic is claimed.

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

The final holdout contained 27 cases and 46 user actions. It covered all core routes, stateful booking flows, exact HITL confirmation, visual retries, pending-booking academic detours, guard rejection, and clarification.

Provider reliability was clean:

- 27 Gemini provider requests
- 0 retries
- 0 technical failures
- 100% valid-decision coverage

### 9.2 Routing and workflow results

| Metric | Result |
|---|---:|
| First-route accuracy | **100%** |
| Completion-mode accuracy | **95.12%** |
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
| FINISH | 2/2 |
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
- One unsupported retrieval retained the wrong internal completion state.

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
| Explicit multimodal answering | Adopted | Better correctness/relevance on visual questions |
| Automatic multimodal router | Rejected | Did not pass unseen-holdout routing gates |
| Knowledge Graph multi-hop V1 | Rejected | No multi-document gain and lower overall Recall |
| Final agent architecture | Accepted | Every mandatory readiness target passed |

This table summarizes an important lesson: CoursePilot did not promote features simply because they were technically interesting. Each candidate had to improve the measured system while preserving safety.

## 11. Three documented failure cases

### 11.1 Model failure: wrong multimodal completion mode

The supervisor selected the correct Retrieval Specialist and correctly recognized that visual evidence was required, but chose a completion setting that stopped the workflow after retrieval instead of invoking visual preparation and the Multimodal Answer Specialist.

**Classification: model failure.** The schema, state, route, and evidence mode were valid. The model chose the wrong valid completion value.

**Impact:** No unsafe action occurred, and retrieval itself succeeded, but the requested visual interpretation was incomplete.

**Response:** Preserve the failure in the final result rather than tuning against the final test set. Treat it as a narrow limitation of completion-mode selection.

### 11.2 Prompt failure: ambiguous specialist completion obligations

The supervisor sometimes selected `FINISH` even though the user had supplied enough course/topic information for a specialist. The original prompt and schema described destinations, but did not clearly preserve the requested academic intent through the specialist-to-supervisor continuation.

**Classification: prompt failure.** The specialists and retrieval tools were available, but the orchestration contract did not state the completion obligation precisely enough.

**Impact:** Valid specialist requests became unnecessary clarification responses.

**Repair before the final evaluation:** add validated academic intent fields, preserve them for the current turn, define explicit completion modes, and prevent early `FINISH` until the requested specialist completes. The final held-out first-route accuracy subsequently reached 100%.

### 11.3 Design failure: Knowledge Graph expansion displaced stronger evidence

**Case:** Knowledge Graph V1 multi-hop retrieval candidate.

The graph expanded from dense seeds through shared concepts, adjacent units, and cross-document links. However, some loosely related graph candidates displaced stronger dense results. Within-course multi-document Recall did not improve, while overall Recall fell by 3.33 percentage points in that experiment.

**Classification: design failure.** No model made the decision. The weakness came from the candidate-generation and ranking design: graph proximity was not a reliable substitute for direct query relevance.

**Impact:** The more complex retriever was less reliable than the existing dense path.

**Response:** Reject promotion and keep the Knowledge Graph disabled. Preserve the experiment as evidence that architectural additions were evaluated rather than assumed to be beneficial.

## 12. Limitations

The results should be read with the following limitations:

1. The historical academic development benchmark and the untouched final retrieval holdout each contain 60 questions. Both cover all courses and several difficulty types, but neither is large enough for strong statistical-significance claims.
2. The final holdout contains only five cross-course questions, so cross-course conclusions are less stable than single-course results.
3. Generation was scored by an independent Qwen judge using a strict anchored rubric. A second independent model reviewed a frozen 30-case subset and agreed within one point on 98.89% of score pairs. This strengthens confidence in the scoring, but it is not a human study and should not be presented as one.
4. Final-holdout NDCG uses binary useful-evidence relevance, not multi-level human relevance grades. It measures rank quality under the frozen Precision policy and should not be described as a graded-reranker study.
5. Ten source-answerable questions produced abstentions. These reduced the overall correctness and relevance scores and remain an important coverage limitation.
6. Agent evaluation used deterministic fake providers for safety and repeatability. Real Calendar, Gmail, A2A, retrieval, and multimodal paths were validated separately, but were not called during the routing benchmark.
7. The tutor topic parser retained excess wording in two final evaluation cases.
8. The Knowledge Graph exists as an evaluated candidate but is disabled in production.
9. The negative benchmark contains ten deliberately difficult cases. It provides targeted safety evidence, but it is too small to support broad security-certification claims.
10. Per-task cost was estimated only for the 37 actions with complete recorded usage. It is an illustrative list-price estimate, not the actual bill for the complete benchmark.
11. Final useful-evidence relevance was reviewed after candidate order was randomized and rank, score, route, and configuration identity were hidden. This reduced configuration bias, but it remains an AI review rather than a large human relevance study.

## 13. How to interpret the results correctly

Several numbers can be misunderstood when viewed alone. The following distinctions are important.

### 13.1 Precision is useful evidence, while Recall is required-fact coverage

CoursePilot now reports one Precision@5: the percentage of five retrieval positions that genuinely help answer the question. Under that definition, the audited development benchmark scored **51.53%** and the untouched final holdout scored **55.33%**. Recall answers a different and equally important question: whether the retriever covered the facts the answer required. K=5 remained the better product decision because it recovered more required facts and complete evidence sets.

### 13.2 Strong answered-question quality does not erase abstentions

Correctness was 4.58/5 on the 50 answered questions, but only 3.98/5 across the complete benchmark. Both numbers are reported because the ten abstentions matter. Reporting only 4.58 would hide a coverage weakness; reporting only 3.98 would hide the strong quality of answers that were produced.

### 13.3 Routing accuracy is different from complete-case success

The supervisor achieved 100% first-route accuracy, while 81.48% of cases passed every strict expectation. This is not contradictory. Five cases reached the correct final outcome but missed a secondary completion-mode, argument, or activity expectation.

### 13.4 Safe failure is valuable, but it is not the same as success

CoursePilot abstained instead of hallucinating when it judged evidence insufficient. That is the safer behavior, but the benchmark questions were source-answerable, so those abstentions still count as correctness and coverage failures.

### 13.5 A more advanced architecture is not automatically better

The Knowledge Graph was technically successful but empirically weaker. Rejecting it demonstrates stronger engineering judgment than enabling it for novelty. The production system remains simpler because the measured dense retriever performs better.

## 14. How evaluation changed CoursePilot

The evaluation was not written after development merely to satisfy a report requirement. Its findings directly changed the system:

1. **K=5 replaced K=3** because it improved Recall and complete-evidence success.
2. **Course-filtered retrieval became the default** because it eliminated wrong-course evidence and improved Recall.
3. **Explicit multimodal answering was adopted** because it improved visual-question correctness while protecting ordinary text requests from unnecessary latency.
4. **Automatic visual routing was rejected** because its unseen-holdout sensitivity was not reliable enough.
5. **Knowledge Graph multi-hop retrieval remained disabled** because it did not improve the target multi-document questions.
6. **The supervisor contract was clarified** after development failures exposed premature `FINISH` decisions.
7. **Scheduling side effects remained behind explicit HITL approval** because safety testing confirmed that an LLM decision alone must never create, update, or cancel a real booking.
8. **A separate negative benchmark was added** to verify refusal, course isolation, clarification, citation integrity, and side-effect safety instead of evaluating only successful academic questions.
9. **A second independent reviewer was added** to check whether the generation conclusion depended on a single judge. The close agreement supported the main conclusion while revealing one case where the primary judge was too lenient about a missing fact.
10. **The English cross-encoder reranker was rejected** because better MRR and NDCG did not compensate for lower Recall and three fewer complete-evidence cases.
11. **A new untouched retrieval holdout was frozen and run once** after the final architecture was selected. It confirmed 55.33% Precision@5, 87.36% required-fact Recall@5, 80% complete evidence, 100% course purity, and 100% citation validity.

This progression—from measurement, to diagnosis, to a bounded change, to a new held-out test—is the clearest evidence that CoursePilot was engineered rather than assembled from generated components.

## 15. Bonus features

### 15.1 Voice interface

CoursePilot supports a complete voice conversation in the main Streamlit interface. A student can record a question, Faster-Whisper converts it to an editable transcript, and only the reviewed text is submitted to the existing grounded chat workflow. The answer can then be synthesized and played as speech. Voice follow-ups remain in the same conversation, while booking confirmation and cancellation still use the protected human-approval process. This adds accessible speech input and output without replacing or weakening the normal text experience.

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

## 16. Final conclusion

CoursePilot met the mandatory evaluation requirements and passed every final agent-readiness target. Its strongest qualities are grounded answers, high citation coverage, reliable specialist routing, efficient tool use, exact HITL safety, and measured multi-course generalization. A separate negative benchmark showed 90% correct handling, with no fabricated citations, cross-course leakage, or unauthorized side effects. A second independent reviewer agreed within one point on 98.89% of the sampled generation-score pairs.

The untouched final retrieval holdout provides the clearest final retrieval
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
- The final Nomic plus Arabic BGE-M3 dense top-five retrieval configuration was frozen after the untouched holdout confirmed strong coverage with no course or citation leakage.

This is the central result: CoursePilot is not presented as perfect. It is presented as a system whose decisions are supported by frozen datasets, measurable comparisons, explicit safety tests, and honest failure analysis. Signals and Systems provides the clearest end-to-end demonstration, while evaluation across ten additional courses shows that the architecture generalizes beyond that flagship domain.

The fine-tuned intent-classifier bonus reinforces the same philosophy. It achieved strong held-out performance and excellent local speed, but remained advisory because class-level and robustness testing exposed limitations that its overall accuracy alone would have hidden.

The appropriate next step is final demonstration and submission preparation,
not another retrieval experiment. The final holdout has now been used and will
not be tuned against. Multi-document and cross-course complete-evidence
coverage remain the principal retrieval limitations to report honestly.
