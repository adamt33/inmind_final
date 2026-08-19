# CoursePilot Reviewer Agreement Calibration V1

## What was compared

Reviewer 2 scored the frozen 30-case blind sample without seeing Qwen's row-level judgments. This report joins the two sets of ratings strictly by case ID and reports simple descriptive agreement only. It does not use kappa, correlation, significance tests, confidence intervals, or a new model.

Validation: **PASS**. The label file contains 30 unique frozen case IDs and all 90 required ratings are integer values from 1 to 5. No IDs were missing, duplicated, or unknown.

## Agreement results

Exact agreement means both reviewers chose the same score. Within-one agreement means their scores differed by no more than one point. A major disagreement means a difference of at least two points.

| Dimension | Qwen mean | Reviewer 2 mean | Exact agreement | Within one | Mean absolute difference | Major disagreements |
|---|---:|---:|---:|---:|---:|---:|
| Faithfulness | 4.9667 | 4.9667 | 28/30 (93.33%) | 30/30 (100.00%) | 0.0667 | 0 |
| Correctness | 4.0667 | 3.8333 | 24/30 (80.00%) | 29/30 (96.67%) | 0.2333 | 1 |
| Relevance | 4.3333 | 4.2 | 24/30 (80.00%) | 30/30 (100.00%) | 0.2 | 0 |
| All 90 pairs | 4.4556 | 4.3333 | 76/90 (84.44%) | 89/90 (98.89%) | 0.1667 | 1 |

## Score-comparison tables

Rows are Qwen scores and columns are Reviewer 2 scores. Values are case counts.

### Faithfulness

| Qwen \ Reviewer 2 | 1 | 2 | 3 | 4 | 5 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 1 |
| 5 | 0 | 0 | 0 | 1 | 28 |

### Correctness

| Qwen \ Reviewer 2 | 1 | 2 | 3 | 4 | 5 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 1 | 0 | 0 |
| 4 | 0 | 0 | 4 | 2 | 0 |
| 5 | 0 | 0 | 1 | 1 | 16 |

### Relevance

| Qwen \ Reviewer 2 | 1 | 2 | 3 | 4 | 5 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 5 | 0 | 0 | 0 |
| 3 | 0 | 0 | 1 | 0 | 0 |
| 4 | 0 | 0 | 2 | 0 | 1 |
| 5 | 0 | 0 | 0 | 3 | 18 |

## Major disagreements

There was **1** major disagreement among the 90 rating pairs.

- **CV2-F-XC-02 — correctness**: Qwen 5, Reviewer 2 3. Reviewer note: Correct representations but omits reconstruction training for the autoencoder

## Representative disagreement review

Because only one major disagreement exists, this section reviews that case and three clearly labeled one-point disagreements. This avoids misrepresenting minor differences as major ones.

### CV2-F-XC-02 (major disagreement)

**Question:** PCA and an autoencoder can both reduce dimensionality. What representation does each produce, and how is it obtained?

**Scores:** Faithfulness Qwen 5 / Reviewer 2 5, Correctness Qwen 5 / Reviewer 2 3, Relevance Qwen 5 / Reviewer 2 4.

**Reviewer note:** Correct representations but omits reconstruction training for the autoencoder

**Required fact/evidence issue:** The answer correctly contrasted PCA's linear principal components with an autoencoder's nonlinear bottleneck, but it omitted the required fact that the encoder and decoder learn that representation by minimizing reconstruction error.

**Relative strictness:** Qwen appears more lenient on correctness: it awarded 5 while Reviewer 2 awarded 3 for the missing training mechanism.

**Effect on the system conclusion:** This is the only two-point disagreement in all 90 rating pairs, so it does not change the overall agreement conclusion. It does show that Qwen may under-penalize an omitted required fact in a two-part answer.

### CV2-F-EL-03 (one-point disagreement)

**Question:** How does the center-tapped full-wave rectifier use the two input half-cycles to produce a unipolar output?

**Scores:** Faithfulness Qwen 4 / Reviewer 2 5, Correctness Qwen 4 / Reviewer 2 3, Relevance Qwen 5 / Reviewer 2 4.

**Reviewer note:** Correct same-polarity result but omits alternate diode conduction mechanism

**Required fact/evidence issue:** The response gave the correct same-polarity output result, but did not state that the two diodes conduct on alternate half-cycles, which was an explicit required fact and was visible in the retrieved evidence.

**Relative strictness:** Reviewer 2 was stricter on correctness and relevance, while Qwen was slightly stricter on faithfulness. The differences are all one point.

**Effect on the system conclusion:** This identifies a small difference in how completeness is weighted; it does not overturn the shared judgment that the response was useful but incomplete.

### CV2-F-NET-03 (one-point disagreement)

**Question:** How does the receiver use the agreed CRC generator to detect a corrupted frame?

**Scores:** Faithfulness Qwen 5 / Reviewer 2 4, Correctness Qwen 4 / Reviewer 2 3, Relevance Qwen 5 / Reviewer 2 5.

**Reviewer note:** Correct receiver method but omits sender construction and uses imprecise remainder wording

**Required fact/evidence issue:** The response described the receiver dividing by the agreed generator, but omitted the sender's construction of CRC bits that makes the frame divisible by G. Its phrase 'non-zero remainder or any remainder' was also less precise than the required nonzero-remainder condition.

**Relative strictness:** Qwen appears one point more lenient on both faithfulness and correctness; both reviewers agreed fully on relevance.

**Effect on the system conclusion:** The disagreement is minor and concerns completeness and precision, not the core receiver-side CRC method, so it does not change the overall system conclusion.

### CV2-F-LLM-03 (one-point disagreement)

**Question:** What is prompt engineering optimizing when the underlying language model is accessed through an API?

**Scores:** Faithfulness Qwen 5 / Reviewer 2 5, Correctness Qwen 4 / Reviewer 2 4, Relevance Qwen 4 / Reviewer 2 5.

**Reviewer note:** Correct prompt optimization idea with minor omission of the how-versus-what distinction

**Required fact/evidence issue:** The response accurately described refining prompts without changing model weights, but did not explicitly state the lecture's distinction that optimization concerns how the request is communicated rather than only what is said.

**Relative strictness:** Qwen was stricter on relevance (4 versus 5); both reviewers gave the same faithfulness and correctness scores.

**Effect on the system conclusion:** This is a small difference about directness. Both reviewers still treated the answer as strong, so it does not change the overall conclusion.

## Conservative interpretation

**Strong practical agreement.**

Across all 90 rating pairs, exact agreement was 84.44%, within-one-point agreement was 98.89%, mean absolute difference was 0.1667, and 1 pair had a difference of at least two points.

This wording follows the interpretation bands recorded before score inspection. The high exact and within-one agreement and very small mean difference support the conclusion, while the one major correctness disagreement remains an identifiable caution about omissions in multi-part answers.

## Scope and preservation

This was an offline comparison of saved ratings. No retrieval, generation, judge, model, database, MCP, or external-provider call was made. Existing evaluation artifacts and production code were not modified.
