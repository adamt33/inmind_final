# CoursePilot Agent Step Efficiency and Cost per Task Appendix V1

This appendix uses the frozen definitive 27-case, 46-action contract. Step efficiency is calculated offline from its saved paths. The versioned cost run repeats only the authorized supervisor-routing measurement; all specialist and external-tool boundaries remain deterministic fakes.

## Main results

| Measure | Result |
|---|---:|
| Routing accuracy | 100.00% |
| Task completion | 100.00% |
| MCP/A2A tool accuracy | 100.00% |
| Mean step efficiency | 99.59% |
| Exact trajectory match | 97.56% |
| Mean estimated list-price cost per user task | not available |

## Step efficiency

- Outcome/operation eligible actions: 45/46.
- Actions with a positive comparable reference path: 41/46.
- Minimum reference path: 40/41 (97.56%).
- Mean / median extra steps: 0.0244 / 0.
- Mean step efficiency: 99.59%.
- Actions with an unnecessary extra step: 1.
- Incomplete actions excluded from the ratio: 1.
- Successful zero-step guard/clarification actions reported without a ratio: 4.

- `CPDEF-SCH-02/visual_detour`: The academic detour re-established the pending booking proposal, adding one unnecessary extra workflow step without a provider side effect.
- `CPDEF-MM-02/question` was incomplete: required_operations_missing; expected 5 comparable steps and recorded 2.

The saved exact-trajectory score remains 40/41. Its single miss is the incomplete multimodal action. The separate efficiency measure also detects one extra workflow operation on a path whose specialist trajectory was otherwise correct.

## Model usage, latency, and estimated cost

- External model calls: 36 (18 successful; 18 failed before usage was returned).
- Measurement tasks checkpointed exactly once: 46/46.
- Expected final outcome achieved during measurement: 34/46; this does not replace the frozen definitive 46/46 result.
- Unauthorized external side effects: 0.
- Tool/A2A calls recorded separately: 26.
- Input / output / reasoning / total tokens: 13118 / 2400 / 0 / 15518.
- Technical retries / semantic repairs: 9 / 0.
- Mean model calls per task: 0.7826.
- Full-denominator mean tokens per task: not available.
- Complete-usage subset mean tokens per task: 419.4054.
- Wall latency mean / median / P95: 3.3380s / 4.2752s / 8.9703s.
- Total model-boundary latency: 18.4461s.
- Mean / median / maximum estimated task cost: not available / not available / not available.
- Total estimated evaluation cost: not available.
- Complete-usage subset (37/46 tasks), mean / median / maximum: $0.00026852 / $0.00000000 / $0.00057240.
- Complete-usage subset estimated total: $0.00993540.
- Actual billed cost: not available; no billing account was queried.

The estimate uses provider-reported tokens only and Google's dated standard paid-tier list price for `gemini-3.5-flash-lite`: $0.30 per million input tokens and $2.50 per million output tokens, including reported thinking tokens. The evaluation did not enable context caching.

## Cost by request type

| Request type | Tasks | Model calls | Tool calls | Tokens | Estimated list cost | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| `clarification_no_answer` | 3 | 3 | 1 | 2562 | $0.00161120 | 4.4484s |
| `concept_explanation` | 3 | 6 | 0 | 0 | not available | 8.9581s |
| `exercise_generation` | 3 | 6 | 0 | 0 | not available | 8.9426s |
| `explicit_multimodal` | 4 | 4 | 4 | 3483 | $0.00223070 | 4.5127s |
| `guard_rejection` | 3 | 1 | 1 | 852 | $0.00054600 | 1.4521s |
| `ordinary_academic` | 3 | 6 | 0 | 0 | not available | 7.6316s |
| `scheduling_hitl` | 21 | 6 | 14 | 5162 | $0.00330860 | 1.2660s |
| `session_planning` | 3 | 3 | 3 | 2585 | $0.00166650 | 3.4303s |
| `tutor_a2a` | 3 | 1 | 3 | 874 | $0.00057240 | 1.4410s |

## Workflow and operation appendix

The cost checkpoint contains safe task-level operational rows and a secondary 27-scenario aggregation. The following values are copied without rescoring from Agent Metrics Appendix V1.

| Operation | Correct / expected | Unexpected | Important arguments |
|---|---:|---:|---:|
| `answer_specialist` | 5/5 | 0 | 5/5 |
| `booking_cancellation_proposal` | 1/1 | 0 | 8/8 |
| `booking_proposal` | 3/3 | 1 | 24/24 |
| `booking_resume` | 7/7 | 0 | 14/14 |
| `booking_update_proposal` | 1/1 | 0 | 8/8 |
| `cancel_tutoring_booking` | 1/1 | 0 | 1/1 |
| `concept_explanation` | 3/3 | 0 | 6/6 |
| `create_tutoring_booking` | 2/2 | 0 | 2/2 |
| `exercise_generation` | 3/3 | 0 | 12/12 |
| `list_tutoring_slots` | 4/4 | 0 | 8/8 |
| `multimodal_answer_specialist` | 3/4 | 0 | 6/8 |
| `prepare_visual_evidence` | 3/4 | 0 | 6/8 |
| `retrieve_course_evidence` | 19/19 | 0 | 57/57 |
| `send_booking_confirmation` | 2/2 | 0 | 2/2 |
| `session_plan` | 3/3 | 0 | 9/9 |
| `TutorConnect.find_tutoring_options` | 6/6 | 0 | 22/24 |
| `update_tutoring_booking` | 1/1 | 0 | 1/1 |

## Limitations

- Nine tasks exhausted their one allowed technical retry while the initial execution environment blocked network access. They were preserved, never rerun, and have unavailable token/cost values.
- Cost is an estimate at published standard paid-tier list prices, not verified billing.
- The definitive agent evaluation intentionally fakes specialists and service tools; their production generation and infrastructure costs are outside this routing/tool-selection measurement.
- No tokens are inferred from text length. A task is marked unavailable when required provider usage is absent.
- Step efficiency compares saved execution only with the frozen expected path; it does not invent a post-hoc ideal path.
