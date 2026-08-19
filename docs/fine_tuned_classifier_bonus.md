# Fine-Tuned Intent Classifier Bonus

## Purpose and safety boundary

CoursePilot fine-tunes a small local transformer to predict which existing
capability a student request appears to need. Intent classification was chosen
because it is a bounded domain task with eight meaningful labels, and because
the prediction can be evaluated independently without granting the model any
academic or transactional authority.

The classifier is advisory. It does not replace the Input Guard, Gemini
Supervisor, route allowlists, LangGraph state validation, or deterministic
booking approval. It cannot authorize Calendar, Gmail, booking, update, or
cancellation operations. `INTENT_CLASSIFIER_SHADOW_ENABLED` defaults to
`false`.

The labels are:

- `grounded_academic_answer`
- `concept_explanation`
- `exercise_generation`
- `session_planning`
- `explicit_visual_question`
- `tutor_discovery`
- `scheduling`
- `clarification_or_unsupported`

Only four context flags are accepted: `has_course_context`,
`has_tutor_context`, `has_pending_booking`, and
`has_prior_academic_context`. Raw history, evidence, email addresses, booking
identifiers, provider metadata, and credentials are excluded.

## Dataset and leakage prevention

The frozen dataset is
`evaluation/datasets/coursepilot_intent_classifier_v1.json` (SHA-256
`ab35660bd36cffa12ba480ffd28882aab0c3a82795c062138bd364b16311b2a7`).
It contains 480 balanced main examples: 60 per intent. Each class has 40
training, 10 validation, and 10 untouched test examples. A separate robustness
subset contains 32 difficult examples, four per class.

Messages use human-authored semantic families with deterministic substitution
of safe courses, topics, and visual nouns. All variants of a family stay in one
partition. The split therefore has 64 training families, 16 validation
families, and 16 test families; the 32 robustness items use separate families.
The builder checks exact normalized prompts against the repository's frozen
agent-routing datasets and found zero overlap. No LLM labeled or generated the
dataset, and no course evidence, personal data, paths, or secrets are present.

## Model and training

The preferred 67M-parameter DistilBERT checkpoint was not a reasonably bounded
choice for this CPU-only run at the measured large-file transfer rate. Before
training or opening the test set, the documented BERT-family fallback
`prajjwal1/bert-tiny` was selected. It uses the compatible BERT uncased
WordPiece tokenizer from `distilbert/distilbert-base-uncased`.

Training used CPU only, seed 20260812, maximum length 96, batch size 16,
AdamW learning rate 0.0002, weight decay 0.01, at most 20 epochs, and early
stopping patience 5. The best checkpoint was selected only by validation
macro-F1; epoch 16 produced the best validation macro-F1 of 0.7417. The final
test split was evaluated once after these decisions were frozen. Training took
56.64 seconds for the final run.

The saved classifier has 4,386,952 parameters. Its complete saved directory is
18,270,266 bytes (about 17.42 MiB), including tokenizer and metadata; the model
weights are 17,552,408 bytes.

## Evaluation

The predeclared policy is in
`evaluation/results/intent_classifier_evaluation_plan.json`. The complete
result is
`evaluation/results/coursepilot_intent_classifier_evaluation.json` (SHA-256
`e67fff275de3f683e24f1ab6152a31b70e9377d9837fbe5510a132767cde495d`).

| Condition | Split | Accuracy | Macro precision | Macro recall | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|
| Majority class | Test | 0.1250 | 0.0156 | 0.1250 | 0.0278 | 0.0278 |
| TF-IDF + logistic regression | Test | 0.7375 | 0.7969 | 0.7375 | 0.7393 | 0.7393 |
| Fine-tuned BERT-tiny | Test | 0.9375 | 0.9583 | 0.9375 | 0.9333 | 0.9333 |
| Majority class | Robustness | 0.1250 | 0.0156 | 0.1250 | 0.0278 | 0.0278 |
| TF-IDF + logistic regression | Robustness | 0.8125 | 0.8527 | 0.8125 | 0.8186 | 0.8186 |
| Fine-tuned BERT-tiny | Robustness | 0.7188 | 0.7771 | 0.7188 | 0.7066 | 0.7066 |

### Transformer test results by class

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| grounded_academic_answer | 1.000 | 1.000 | 1.000 | 10 |
| concept_explanation | 1.000 | 0.500 | 0.667 | 10 |
| exercise_generation | 1.000 | 1.000 | 1.000 | 10 |
| session_planning | 0.667 | 1.000 | 0.800 | 10 |
| explicit_visual_question | 1.000 | 1.000 | 1.000 | 10 |
| tutor_discovery | 1.000 | 1.000 | 1.000 | 10 |
| scheduling | 1.000 | 1.000 | 1.000 | 10 |
| clarification_or_unsupported | 1.000 | 1.000 | 1.000 | 10 |

Confusion-matrix label order is the table order above:

```text
[[10, 0,  0,  0, 0,  0,  0,  0],
 [ 0, 5,  0,  5, 0,  0,  0,  0],
 [ 0, 0, 10,  0, 0,  0,  0,  0],
 [ 0, 0,  0, 10, 0,  0,  0,  0],
 [ 0, 0,  0,  0,10,  0,  0,  0],
 [ 0, 0,  0,  0, 0, 10,  0,  0],
 [ 0, 0,  0,  0, 0,  0, 10,  0],
 [ 0, 0,  0,  0, 0,  0,  0, 10]]
```

The easiest test intents were grounded answers, exercises, explicit visual
questions, tutor discovery, scheduling, and clarification: all achieved F1
1.0. The only test confusion was five Concept Explainer requests classified as
Session Planning. On the deliberately difficult robustness subset, the
transformer was weaker than TF-IDF, especially for clarification and nuanced
concept/exercise wording. This limits claims about broad paraphrase
generalization.

Test CPU inference latency, including tokenization, was 4.11 ms mean, 3.69 ms
median, and 6.56 ms P95 after model loading. This is bounded enough for local
shadow use.

## Evaluation gates

The bonus-success gate passes: a genuine transformer was fine-tuned, its test
macro-F1 is reported, it substantially exceeds the majority baseline, it is
exposed as an MCP tool, and the safety/integration tests pass.

The production-advisory gate fails. Overall test macro-F1 is above 0.85, the
transformer exceeds TF-IDF, explicit-visual recall is 1.0, tutor/scheduling
cross-confusion is zero, and latency is bounded. However, Concept Explainer
recall is 0.50, below the predeclared 0.70 minimum per-class recall. Therefore
the classifier remains an evaluated bonus tool and is not used for production
routing.

## MCP contract

The existing FastMCP server exposes the read-only tool:

```text
classify_coursepilot_intent(
    message,
    has_course_context=false,
    has_tutor_context=false,
    has_pending_booking=false,
    has_prior_academic_context=false
)
```

It returns only predicted intent, confidence, model version, low-confidence
flag, clarification recommendation, and safe inference latency. It never
returns logits, embeddings, training rows, paths, prompts, reasoning, or
credentials.

`coursepilot://intent-classifier` exposes safe model family/version, labels,
split sizes, final metrics, confidence threshold, intended use, and known
limitations.

## Shadow-mode architecture and demonstration

When `INTENT_CLASSIFIER_SHADOW_ENABLED=true`, the graph order is:

```text
Input Guard -> classifier MCP advisory -> Gemini Supervisor -> validated route
```

The classifier executes only on the first supervisor decision for a turn. Its
safe activity entry contains tool name, intent, rounded confidence,
low-confidence flag, version, and latency. The prediction cannot change the
Supervisor result. Exact pending-booking `confirm` and `cancel` bypass it.

The local MCP verification classified all eight requested demo messages as the
expected intent, with confidence 0.936–0.976. Deterministic graph tests also
prove that a deliberately conflicting classifier prediction does not change
the injected Supervisor route. A live Gemini demo was not run because this
bonus task prohibits Gemini evaluation calls; the commands below allow that
separate manual demonstration. The repository and `.env.example` finish with
shadow mode disabled.

## Commands

```powershell
# Build and validate the family-isolated dataset.
.\.venv\Scripts\python.exe evaluation\build_intent_classifier_dataset.py `
  --output evaluation\datasets\coursepilot_intent_classifier_v1.json

# Install classifier-only dependencies if needed.
.\.venv\Scripts\python.exe -m pip install -e ".[classifier]"

# Train from the fixed base model; add --resume only for a matching checkpoint.
.\.venv\Scripts\python.exe evaluation\train_intent_classifier.py `
  --dataset evaluation\datasets\coursepilot_intent_classifier_v1.json `
  --output-dir evaluation\models\coursepilot_intent_classifier_v1 `
  --base-model prajjwal1/bert-tiny

# Evaluate majority, TF-IDF, and the frozen best transformer checkpoint once.
.\.venv\Scripts\python.exe evaluation\evaluate_intent_classifier.py `
  --dataset evaluation\datasets\coursepilot_intent_classifier_v1.json `
  --model-dir evaluation\models\coursepilot_intent_classifier_v1 `
  --output evaluation\results\coursepilot_intent_classifier_evaluation.json

# Verify MCP discovery from the existing server.
opencode.cmd mcp list

# Optional live shadow demonstration: set only in the launching shell, restart
# FastAPI, submit the eight documented prompts through POST /chat, inspect the
# classifier and supervisor activity entries, then disable and restart.
$env:INTENT_CLASSIFIER_SHADOW_ENABLED="true"
.\.venv\Scripts\python.exe -m uvicorn app.chat_api:create_app --factory `
  --host 127.0.0.1 --port 8000
$env:INTENT_CLASSIFIER_SHADOW_ENABLED="false"
```

Do not place the flag in `.env` for normal use. The model is intentionally not
promoted to classifier-driven routing.
