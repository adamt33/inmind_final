# Structured Exam Generator Production-Path Evaluation V1

Decision: **PASS**

Five of the six frozen cases were fully successful. The accepted cases passed structural and academic review, used valid same-course citations, followed the requested question types and marks, produced complete matching answer keys, and exposed no answers in the student view. PDF generation was deliberately outside this evaluation.

| Case | Course and topic | Result | Classification |
|---|---|---|---|
| EGSP-SIG-01 | Signals and Systems - convolution | Pass | Fully successful |
| EGSP-SIG-02 | Signals and Systems - Fourier transform | Pass | Fully successful |
| EGSP-DL-01 | Deep Learning - CNN convolution and pooling | Fail | Retrieval failure before any provider call |
| EGSP-ML-01 | Machine Learning - K-means clustering | Pass | Fully successful |
| EGSP-CP-01 | Computer Programming - Java arrays and bounds | Pass | Fully successful after one bounded semantic repair |
| EGSP-NET-01 | Networks - CRC error detection | Pass | Fully successful |

## Aggregate results

- Fully successful: 5/6 (83.33%)
- Generation success: 5/6 (83.33%)
- Structural validity: 5/6 (83.33%)
- Academic correctness: 5/6 (83.33%)
- Citation validity across all frozen cases: 5/6 (83.33%)
- Constraint adherence: 5/6 (83.33%)
- Citation validity among accepted cases: 100%
- Answer/solution agreement among accepted cases: 100%
- Student-answer leakage among generated outputs: 0%
- Cross-course evidence leakage among generated outputs: 0%
- Mean latency for generated cases: 52.31 seconds
- Median latency for generated cases: 54.67 seconds
- P95 latency for generated cases: 64.04 seconds

## Provider accounting

- Provider requests: 11
- Technical retries: 0
- Semantic repairs: 1
- Similarity replacements: 0
- Prompt tokens: 12,885
- Completion tokens: 14,168
- Total tokens: 27,053
- Estimated cost: $0.489465

## Failure analysis

The Deep Learning case stopped at the course-isolated evidence boundary with insufficient lecture evidence. No provider request was made and no partial exam was persisted. This was a retrieval-stage failure, not a provider, contract, model-output, or infrastructure failure.

The raw generation summary initially counted the safe public `pdf_availability.answer_key` label as student-answer leakage. Offline official scoring inspected only the canonical student exam projection, which contained no answer, solution, correct-option, mark-allocation, or citation fields. No generation or provider call was repeated for this scoring correction.

## Recommendation

The frozen gate passes. Enable the structured Exam Generator for the live demonstration, keep PDFs outside the demonstrated acceptance claim, and freeze the feature. Present the Deep Learning combined-topic evidence-retrieval miss as a bounded limitation; do not tune or rerun it.
