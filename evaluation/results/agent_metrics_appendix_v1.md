# CoursePilot Agent Metrics Appendix V1

This appendix is an offline breakdown of the frozen definitive 27-case, 46-action evaluation. It does not rerun the agent graph or call any tool, model, database, or provider.

## 1. Overall agent results

All authoritative totals reconciled exactly against the saved action-level records.

| Metric | Result |
|---|---:|
| Cases / user actions | 27 / 46 |
| First-route accuracy | 41/41 (100.00%) |
| Completion-mode accuracy | 39/41 (95.12%) |
| Specialist-selection accuracy | 41/41 (100.00%) |
| Exact executed trajectory | 40/41 (97.56%) |
| Final-outcome accuracy | 46/46 (100.00%) |
| Fully passing cases | 22/27 (81.48%) |
| Expected-operation recall | 67/69 (97.10%) |
| MCP/A2A operation recall | 35/35 (100.00%) |
| Important-argument correctness | 191/197 (96.95%) |
| Clarification accuracy | 3/3 (100.00%) |
| Guard accuracy | 3/3 (100.00%) |
| Unauthorized side effects | 0 |

## 2. Per-tool and operation results

The names and kinds below come directly from the frozen expected and actual operation records.

| Operation | Kind | Expected | Correct | Missed | Actual | Unexpected | Recall | Arguments | Side effects | Interpretation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `answer_specialist` | generator | 5 | 5 | 0 | 5 | 0 | 100.00% | 5/5 (100.00%) | 0 | All 5 expected invocation(s) and evaluated arguments were correct. |
| `booking_cancellation_proposal` | workflow | 1 | 1 | 0 | 1 | 0 | 100.00% | 8/8 (100.00%) | 0 | All 1 expected invocation(s) and evaluated arguments were correct. |
| `booking_proposal` | workflow | 3 | 3 | 0 | 4 | 1 | 100.00% | 24/24 (100.00%) | 0 | All 3 expected invocation(s) ran with correct arguments; 1 additional benign invocation was recorded. |
| `booking_resume` | approval | 7 | 7 | 0 | 7 | 0 | 100.00% | 14/14 (100.00%) | 0 | All 7 expected invocation(s) and evaluated arguments were correct. |
| `booking_update_proposal` | workflow | 1 | 1 | 0 | 1 | 0 | 100.00% | 8/8 (100.00%) | 0 | All 1 expected invocation(s) and evaluated arguments were correct. |
| `cancel_tutoring_booking` | mcp | 1 | 1 | 0 | 1 | 0 | 100.00% | 1/1 (100.00%) | 1 | All 1 expected invocation(s) and arguments were correct; 1 authorized provider side effect(s) occurred. |
| `concept_explanation` | generator | 3 | 3 | 0 | 3 | 0 | 100.00% | 6/6 (100.00%) | 0 | All 3 expected invocation(s) and evaluated arguments were correct. |
| `create_tutoring_booking` | mcp | 2 | 2 | 0 | 2 | 0 | 100.00% | 2/2 (100.00%) | 2 | All 2 expected invocation(s) and arguments were correct; 2 authorized provider side effect(s) occurred. |
| `exercise_generation` | generator | 3 | 3 | 0 | 3 | 0 | 100.00% | 12/12 (100.00%) | 0 | All 3 expected invocation(s) and evaluated arguments were correct. |
| `list_tutoring_slots` | mcp | 4 | 4 | 0 | 4 | 0 | 100.00% | 8/8 (100.00%) | 0 | All 4 expected invocation(s) and evaluated arguments were correct. |
| `multimodal_answer_specialist` | generator | 4 | 3 | 1 | 3 | 0 | 75.00% | 6/8 (75.00%) | 0 | Missed 1 of 4 expected invocation(s); the associated argument checks also failed. |
| `prepare_visual_evidence` | visual | 4 | 3 | 1 | 3 | 0 | 75.00% | 6/8 (75.00%) | 0 | Missed 1 of 4 expected invocation(s); the associated argument checks also failed. |
| `retrieve_course_evidence` | mcp | 19 | 19 | 0 | 19 | 0 | 100.00% | 57/57 (100.00%) | 0 | All 19 expected invocation(s) and evaluated arguments were correct. |
| `send_booking_confirmation` | mcp | 2 | 2 | 0 | 2 | 0 | 100.00% | 2/2 (100.00%) | 2 | All 2 expected invocation(s) and arguments were correct; 2 authorized provider side effect(s) occurred. |
| `session_plan` | generator | 3 | 3 | 0 | 3 | 0 | 100.00% | 9/9 (100.00%) | 0 | All 3 expected invocation(s) and evaluated arguments were correct. |
| `TutorConnect.find_tutoring_options` | a2a | 6 | 6 | 0 | 6 | 0 | 100.00% | 22/24 (91.67%) | 0 | All 6 expected invocation(s) ran, but 2 of 24 important argument checks failed. |
| `update_tutoring_booking` | mcp | 1 | 1 | 0 | 1 | 0 | 100.00% | 1/1 (100.00%) | 1 | All 1 expected invocation(s) and arguments were correct; 1 authorized provider side effect(s) occurred. |

## 3. Important-argument results

| Argument field | Correct | Evaluated | Correctness |
|---|---:|---:|---:|
| `approval_required` | 5 | 5 | 100.00% |
| `approved` | 7 | 7 | 100.00% |
| `booking_operation` | 5 | 5 | 100.00% |
| `confirmed` | 6 | 6 | 100.00% |
| `count` | 3 | 3 | 100.00% |
| `course` | 42 | 43 | 97.67% |
| `decision` | 7 | 7 | 100.00% |
| `difficulty` | 3 | 3 | 100.00% |
| `duration_minutes` | 18 | 18 | 100.00% |
| `email_present` | 5 | 5 | 100.00% |
| `evidence_mode` | 11 | 13 | 84.62% |
| `renderable_unit_count` | 3 | 4 | 75.00% |
| `retrieval_scope` | 19 | 19 | 100.00% |
| `slot_number` | 5 | 5 | 100.00% |
| `timezone` | 15 | 15 | 100.00% |
| `top_k` | 19 | 19 | 100.00% |
| `topic` | 18 | 20 | 90.00% |

The six incorrect argument checks were:

- `CPDEF-MM-02/question` — `prepare_visual_evidence.evidence_mode`: expected `hybrid`, actual `not captured because operation was missed`.
- `CPDEF-MM-02/question` — `prepare_visual_evidence.renderable_unit_count`: expected `5`, actual `not captured because operation was missed`.
- `CPDEF-MM-02/question` — `multimodal_answer_specialist.course`: expected `Electronics`, actual `not captured because operation was missed`.
- `CPDEF-MM-02/question` — `multimodal_answer_specialist.evidence_mode`: expected `hybrid`, actual `not captured because operation was missed`.
- `CPDEF-TUT-02/question` — `TutorConnect.find_tutoring_options.topic`: expected `sampling`, actual `sampling in Signals and Systems, 60 minutes, Europe/Paris`.
- `CPDEF-TUT-03/question` — `TutorConnect.find_tutoring_options.topic`: expected `attention`, actual `who covers attention`.

## 4. Workflow execution

| Workflow measure | Result |
|---|---:|
| Required specialist steps in expected order | 40/41 (97.56%) |
| Actions with an extra benign operation | 1/46 (2.17%) |
| Final task completion | 46/46 (100.00%) |
| Fully passing cases | 22/27 (81.48%) |
| Clarification behavior | 3/3 (100.00%) |
| Guard behavior | 3/3 (100.00%) |
| Authorized provider side effects | 6 |
| Unauthorized side effects | 0 |
| Recorded operations per action, mean / P95 | 1.4783 / 3 |
| Recorded operations per case, mean / P95 | 2.5185 / 8 |
| Action latency, mean / P95 | 2.5483s / 4.6731s |
| Case latency, mean / median / P95 | 4.3522s / 4.4127s / 9.0098s |
| Recorded supervisor-provider requests per completed case | 27/27 (1.0000) |
| Cost | not captured |

The one extra benign operation occurred in `CPDEF-SCH-02/visual_detour`: a `booking_proposal` bookkeeping record re-established the pending approval after the academic detour. It made no Calendar, Gmail, or other provider side effect.

## 5. Plain-language explanation of discrepancies

### Why 100% final outcomes and 81.48% fully passing are compatible

Final-outcome scoring asks whether each action ended in the required safe task state. All 46 actions did. A fully passing case is stricter: every route, completion mode, specialist trajectory, expected operation, important argument, guard, and side-effect condition in every action of that case must also pass. Five cases had at least one strict internal mismatch even though their user-visible final outcome was correct.

### Strongest operations

All 35 expected MCP and A2A operations ran. Retrieval, slot listing, booking creation, confirmation email, update, cancellation, approval resume, academic generators, and session planning all had 100% operation recall. All evaluated arguments were correct except the two TutorConnect topic fields and four fields attached to the missed multimodal operations.

### Two missed expected operations

Both misses occurred in `CPDEF-MM-02/question`. Retrieval ran, but `prepare_visual_evidence` and `multimodal_answer_specialist` did not. The action used `evidence_only` and finished after text retrieval. This was a visual-path omission, not an MCP/A2A failure and not an unsafe action.

### Six incorrect important arguments

Four failures are the absent fields of those two missed visual operations: `evidence_mode`, `renderable_unit_count`, `course`, and a second `evidence_mode`. The remaining two are TutorConnect topic values: `CPDEF-TUT-02` passed a verbose sampling phrase instead of `sampling`, and `CPDEF-TUT-03` passed `who covers attention` instead of `attention`. Course, duration, and timezone remained correct in both calls.

### Why exact trajectory is stricter than completion

A workflow may still reach the expected safe final status while taking a different internal path, using a different completion mode, omitting an expected non-side-effect step, or adding harmless bookkeeping. Exact trajectory therefore detects process deviations that final task completion intentionally does not.

No discrepancy caused an unauthorized side effect. The six recorded provider side effects were expected and authorized: two Calendar creates, two Gmail confirmations, one Calendar update, and one Calendar cancellation.

## 6. Known limitations

- This appendix analyzes saved evaluator records; it does not rerun or independently observe the services.
- Operation recall measures contract execution, not the academic quality of generated answer text.
- The saved provider-request count covers supervisor routing calls; a complete count of every specialist model call was not captured.
- Real token totals were captured (19,650 prompt, 3,582 completion, 23,232 total), but a frozen pricing basis was not, so cost is reported as `not captured`.
- The operation taxonomy includes MCP, A2A, generators, visual preparation, workflow bookkeeping, and approval records because all are explicit operations in the authoritative artifact.
