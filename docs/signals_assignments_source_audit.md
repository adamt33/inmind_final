# Signals Assignments — Phase 2A addendum

## Scope and method

This addendum audits the 14 local PDFs in `data/source_documents/Signals Assignments`. It supplements, but does not replace, the Phase 2A all-course and past-exam audit.

Inspection was read-only and local. It used file hashes, PDF metadata, native text, page/image/drawing counts and bounded structural pattern counts. No OCR, retrieval, embedding, ingestion, model or provider was used. Historical question text and personal identifiers are not reproduced here.

## Separation from lecture evidence

The assignment set is separate from the 141-document Corpus v2 lecture collection:

- zero assignment filenames occur in the frozen manifest;
- zero assignment SHA-256 values occur in the frozen manifest;
- zero canonical ingestion paths contain `Signals Assignments`; and
- zero assignment identities appear in the safe production catalog.

Assignments therefore cannot be retrieved as factual lecture evidence. Phase 2B must keep the folder outside Qdrant and expose only a sanitized, aggregate style profile.

## Complete inventory

Filename pairing supports seven assignment/solution pairs. All files open as unencrypted PDFs and all pages contain native extractable text. There are no rubric files and no exact or high-overlap duplicate files.

| Assignment sheet | Pages | Exercises | Paired solution artifact | Pages | Classification and provenance |
|---|---:|---:|---|---:|---|
| `Assignment01.pdf` | 3 | 9 | `Assignment01_solution.pdf` | 30 | sheet + unverified solution artifact |
| `Assignment02.pdf` | 2 | 6 | `Assignment02_solution.pdf` | 32 | sheet + unverified solution artifact |
| `Assignment03.pdf` | 3 | 10 | `Assignment03_solution.pdf` | 37 | sheet + unverified solution artifact |
| `Assignment04.pdf` | 5 | 23 | `Assignment04_solution.pdf` | 60 | sheet + unverified solution artifact |
| `Assignment05.pdf` | 2 | 4 | `Assignment05_solution.pdf` | 15 | sheet + unverified solution artifact |
| `Assignment06.pdf` | 3 | 8 | `Assignment06_solution.pdf` | 29 | sheet + unverified solution artifact |
| `Assignment07.pdf` | 3 | 10 | `Assignment07_solution.pdf` | 27 | sheet + unverified solution artifact |

The mapping is supported by the shared assignment number in each filename. The word `solution` supports classification as a solution/answer artifact, but not official provenance. Each solution PDF includes author/contact metadata or text; those values are deliberately omitted. No student ID or grade field was reproduced. Until provenance is independently verified, these files are not official answer keys and cannot establish correctness.

## Structural findings

### Topic progression

The sheets collectively cover:

- signal transformations;
- system properties;
- energy and power;
- impulse and convolution;
- Fourier series and Fourier transform;
- sampling;
- Laplace transform; and
- Z-transform.

This sequence is consistent with the lecture corpus, but topic facts and formulas must still come from the corresponding lecture units.

### Question and working style

- Sheets contain 4–23 numbered exercises, normally organized as a topical practice set rather than a timed formal exam.
- Explicit letter/roman subparts appear in several sheets; other exercises still require multi-stage transformations or calculations.
- Calculate/find/determine operations dominate. Plot/sketch/draw, derivation/proof and explanation/classification also occur.
- Plots, signal diagrams and mathematical layout are material to multiple sheets.
- No assignment marks were extractable. The future profile must not invent or derive assignment weighting.
- Solutions are much longer than their sheets (15–60 versus 2–5 pages), demonstrating detailed intermediate working, plots and derivation steps as a formatting/depth signal only.
- Difficulty rises through multi-operation exercises and later transform topics, but no labelled difficulty scale exists. Phase 2B must calibrate difficulty without assigning unsupported historical labels.

### Assignment versus past-exam style

| Dimension | Assignments | Past exams | Governing rule |
|---|---|---|---|
| Purpose | topical practice and working depth | formal examination | past exams control the exam blueprint |
| Size | 4–23 exercises | 8–12 problems | requested count plus deterministic validator controls output |
| Marks | none reliably extracted | 100/105 totals with subpart marks | past-exam profile may inform marks |
| Topic mix | often concentrated practice progression | broader mixed assessment | assignments inform individual construction only |
| Working | paired artifacts are 15–60 pages | shorter marked solution artifacts | assignments may inform desired step detail, never correctness |
| Timing | no reliable duration | no reliable duration extracted | requested duration and plausibility validator control output |

If the two style sources conflict, the past-exam profile controls formal structure and marks; the assignment profile may influence an individual problem's practice pattern, subparts and working depth.

## Solution authority and privacy

The seven solution artifacts have unverified origin. They may be used only to derive aggregate formatting and working-depth characteristics. They cannot:

- establish a fact, formula, numerical result or correct answer;
- supply a lecture citation;
- override a lecture-grounded solution; or
- be exposed through public state or generated artifacts.

Personal/contact metadata detected in the solution set must be stripped before any private profiling stage. Student-written or otherwise unverified working is excluded from correctness validation.

## Frozen evidence hierarchy

1. **Signals lectures** — sole factual authority for generated questions, answers, worked solutions and citations.
2. **Signals past exams** — formal blueprint, organization, wording style, marks, expected depth and difficulty characteristics only.
3. **Signals assignments** — practice patterns, subpart structure, working depth and difficulty characteristics only.

Neither exams nor assignments independently justify any academic claim or answer.

## Anti-copy inventory for Phase 2B

The private inventory must store a one-way fingerprint and bounded normalized representation per historical question, tagged only with source category and safe structural features. It must detect:

- exact normalized reuse;
- high lexical overlap;
- repeated mathematical/operator structure with only trivial numerical substitutions; and
- duplicates or near duplicates within the generated exam.

Exact matches are rejected. Lexical and structural thresholds must be calibrated on a small frozen development set before final evaluation. A rejected generated question receives one replacement attempt using unchanged lecture evidence. A second failure produces a truthful limitation. Full historical questions, personal metadata and private similarity representations never enter public graph state or artifacts.

## Future Exercise Generator policy

The existing Exercise Generator remains the same agent and is unchanged by this audit. A later Signals-only opt-in may supply the sanitized assignment style profile to influence question type, subparts, difficulty characteristics and working depth. Lecture evidence continues to ground every question and solution. Other courses retain current behavior.

## Phase 2B consequence

The first production Exam Generator scope is Signals and Systems only. Its shared contracts retain all 11-course capability metadata for future extension, but the initial UI and route must not enable other courses. The implementation consumes:

- lecture evidence for all academic content;
- a safe past-exam style profile for formal structure; and
- a safe assignment style profile for problem construction.

Concept Explainer and the existing Exercise Generator remain explicitly unchanged.

