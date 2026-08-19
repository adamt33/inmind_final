# CoursePilot Exam Generator — Phase 2A source audit

## Scope and method

This audit freezes the evidence and design boundary for a future shared Exam Generator Specialist. It used only local, read-only inspection of:

- the authoritative CoursePilot catalog;
- `evaluation/results/coursepilot_corpus_v2_manifest.json`;
- candidate extraction/chunk metadata already produced for Corpus v2; and
- the 13 PDFs in `data/source_documents/Signals Exams`.

No retrieval, embedding, ingestion, OCR, model, or provider call was made. No exam was generated. Source content was inspected transiently; this document contains structural summaries rather than historical question text.

## Source separation

The Signals exam folder is separate from lecture evidence.

- Corpus v2 contains 141 lecture documents across 11 courses.
- The current safe catalog also exposes 141 documents across 11 courses.
- No Signals exam filename occurs in either set.
- No Signals exam SHA-256 occurs in the frozen Corpus v2 manifest.
- No canonical ingestion path contains `Signals Exams`.

Therefore, the audited past exams are not factual evidence in the production lecture-retrieval collection. This is not a blocker. Phase 2B must preserve this separation.

## Signals past-exam inventory

All 13 files are PDFs. Nine are exam papers and four are solution/answer-key artifacts. There are no standalone rubric files. Hash comparison found no exact duplicate, and a bounded normalized-text comparison found no high-overlap alternate copy among text-readable files.

| File | Role | Pages | Readability | Safe structural finding |
|---|---:|---:|---|---|
| `Exam1_Spring2016.pdf` | exam | 4 | native text | 8 problems, 105 points |
| `Exam1_Spring2017.pdf` | exam | 4 | native text | 9 problems, 105 points |
| `Exam1_Spring2018.pdf` | exam | 3 | native text | 10 problems, 105 points |
| `Exam1_Spring2019.pdf` | exam | 12 | native text | 10 problems, 100 points |
| `Exam1_Spring2022.pdf` | exam | 13 | native text | 9 problems, 100 points |
| `Exam2_Spring2016.pdf` | exam | 4 | native text | 11 problems, 100 points |
| `Exam2_Spring2017.pdf` | exam | 4 | native text | 12 problems, 105 points |
| `Exam2_Spring2018.pdf` | exam | 4 | native text | 10 problems, 100 points |
| `Exam2_Spring2019.pdf` | exam | 13 | native text | 11 problems, 100 points |
| `Exam1_solution.pdf` | worked solution | 14 | native text | 10 marked problem solutions, 100 points |
| `Exam1_Spring2023_solution.pdf` | worked solution | 12 | native text | 7 marked problem solutions, 100 points |
| `Exam2_Solution.pdf` | worked solution | 12 | image-only | readable as pages, but no native text; OCR was not used |
| `Exam2_Spring2023_solution.pdf` | worked solution | 12 | native text | 9 marked problem solutions, 100 points |

The two generic solution filenames do not establish a reliable year pairing and must not be guessed. The image-only `Exam2_Solution.pdf` may inform visual layout later only after separately authorized OCR/manual profiling; it cannot contribute native-text style statistics in Phase 2A.

## Signals structure and style

The nine exam papers consistently use many separately marked problems rather than a small number of long essay sections:

- Exam 1 papers contain 8–10 problems.
- Exam 2 papers contain 10–12 problems.
- Totals are 100 or 105 points.
- Problems commonly contain explicitly allocated subparts.
- The dominant instruction operations are calculate/compute/determine (69 observed occurrences), followed by sketch/plot/draw (26) and classify/explain/justify (19). Derive/prove wording is present but uncommon (2).
- Native pages contain mathematical notation, signal plots and diagrams. Expected work ranges from short classifications to multi-step calculations with plotted or transformed signals.
- Topic evidence found in the exam set includes signal transformations, system properties, energy and power, impulse/convolution, Fourier series and transforms, and sampling. Later-transform coverage must be learned only from exam artifacts that actually contain it; the style profile must not assume a topic from the lecture syllabus.
- No reliable duration statement was extractable from the audited native text. The future generator must not infer historical time pressure from these files.

The solution artifacts provide worked steps and mark patterns, but they are not factual authority. They may calibrate expected solution detail only when the same fact and operation are independently supported by lecture evidence.

## Corpus v2 lecture capability summary

Canonical labels below normalize the source-manifest compatibility labels (`Data structures`, `Database`, `Deep learning`, `LLMs`, and `software engineering`) without changing the frozen manifest.

| Course | Docs / chunks | Source-backed topic groups | Safely supported formats | Conditional formats and limitations |
|---|---:|---|---|---|
| Arabic Narrative Elements | 3 / 21 | narrative art; narrative elements; space, description, plot and perspective | MCQ, conceptual, short answer | Structured passage analysis only when the supplied unit contains the passage; no calculation, derivation, diagram or code claim |
| Computer Programming | 16 / 388 | Java, arrays, object-oriented concepts, inheritance, polymorphism, files and algorithms | MCQ, conceptual, short answer, code/structured response | Trace/calculation and diagrams only where a cited slide supplies the construct; legacy PPTs are normalized PDFs |
| Data Structures | 15 / 239 | complexity, recursion, linked lists, stacks, queues, trees, sets/maps, hashing and sorting | MCQ, conceptual, short answer, code/pseudocode, structured technical response | Complexity calculations and diagrams only with supporting slides; native PPTX citations are slides |
| Database Systems | 7 / 522 | ER modeling, relational model/algebra, SQL manipulation/definition, constraints and normalization | MCQ, conceptual, short answer, SQL/relational-algebra response, diagram interpretation | Normalization/relational derivations must be bounded by cited examples; no general-purpose programming questions |
| Deep Learning | 8 / 370 | neural-network fundamentals, backpropagation, CNN/pooling, transfer learning, RNN, LSTM/GRU, unsupervised learning and XAI | MCQ, conceptual, short answer, calculation, visual interpretation | Derivation and code are conditional on exact cited units; no past-exam style is available |
| Electronics | 15 / 328 | op amps, difference amplifiers, diodes/rectifiers, semiconductor theory, BJTs, MOS transistors and amplifiers | MCQ, conceptual, short answer, calculation, derivation, circuit/diagram interpretation | Reliable solutions require complete circuit values and conventions from the cited unit; text-only evidence may be insufficient for visual problems |
| Large Language Models | 12 / 499 | tokenization, embeddings, attention/Transformers, language models, prompting, RAG and evaluation | MCQ, conceptual, short answer, structured technical response | Calculation, derivation, code and architecture interpretation only when the cited unit contains the needed formula/code/figure |
| Machine Learning | 11 / 412 | regression, classification, decision trees/forests, KNN, SVM, Naive Bayes, clustering, PCA and feature selection | MCQ, conceptual, short answer, calculation, derivation | Code and plot/decision-boundary interpretation are conditional on cited units and complete data |
| Networks | 20 / 528 | layered models, application/transport/network/data-link topics, TCP/UDP, HTTP/DNS, addressing, routing and congestion | MCQ, conceptual, short answer, calculation, protocol/diagram interpretation | Code is conditional; legacy PPTs are normalized PDFs and use slide-equivalent citations |
| Signals and Systems | 17 / 390 | transformations, system characteristics, energy/power, impulse, LTI/convolution, Fourier series/transform, sampling, Laplace and Z transforms | MCQ, conceptual, short answer, calculation, derivation, plot/waveform interpretation | Code is not a primary format; visual questions require the exact renderable page; past-exam style is available under the separation policy |
| Software Engineering | 17 / 395 | software processes, Agile/Scrum/Kanban/XP/Lean, UML, requirements, COCOMO and V-model/SDLC | MCQ, conceptual, short answer, structured technical response, UML/diagram interpretation | COCOMO calculations are supported only from cited units; code generation is outside the strongest source coverage |

### Evidence richness

- Strong broad coverage: Database Systems, Deep Learning, Electronics, Large Language Models, Machine Learning, Networks, Signals and Systems, and Software Engineering.
- Strong but format-focused coverage: Computer Programming and Data Structures, where code/trace questions must preserve exact language and slide context.
- Narrowest coverage: Arabic Narrative Elements, with three DOCX sources and 21 chunks. It supports grounded textual assessment, not quantitative or code formats.
- MCQs are permitted as a deterministic presentation format when one lecture-grounded correct option and defensible distractors can be validated. The absence of historical MCQ examples is not treated as past-exam evidence.

## Deeper lecture findings

### Signals and Systems

Seventeen lecture PDFs cover a coherent progression from signal/system fundamentals through Fourier, sampling, Laplace and Z-transform material. The 390 indexed chunks contain extensive equation and worked-example indicators. Source pages also contain plots and dense vector drawings. Calculation, derivation and visual interpretation are defensible, but a visual question is safe only when the exact cited page is renderable and the required graphical information is complete.

Past-exam style can influence problem count, marks, subpart organization, action wording, depth and plot/calculation balance. It cannot introduce facts, solutions, formulas or expected results absent from the lecture evidence.

### Deep Learning

Eight lecture PDFs provide 370 chunks over foundations, CNNs, transfer learning, recurrent models, LSTM/GRU, unsupervised methods and XAI. The sources contain equations, worked examples and many embedded images. Conceptual, calculation and visual questions are well supported. Derivations and code remain conditional because not every topic/unit includes complete mathematical steps or executable code. Deep Learning has no authorized past-exam corpus and must never be labelled past-exam-aware.

## Frozen source-separation policy

1. Lecture materials are the only factual authority for every question, answer and worked solution.
2. Signals past exams may influence only structure, wording style, question-type balance, marks, expected depth and observed difficulty characteristics.
3. A historical exam citation can never satisfy lecture-grounding or answer correctness.
4. Signals exam content stays outside production lecture retrieval and outside public graph state.
5. Other courses, including Deep Learning, cannot enable or claim past-exam style.

## Frozen anti-copy policy

1. Historical and generated question text is normalized privately for comparison.
2. Exact normalized matches are always rejected.
3. Lexical overlap and structural similarity are measured by deterministic validators over bounded question representations.
4. Thresholds are not frozen from intuition. Phase 2B must calibrate them on a small, frozen development set containing labelled copy, paraphrase and legitimately distinct pairs before final evaluation.
5. A rejected question may be regenerated once with the same lecture evidence. At most two questions in one exam may use this replacement path.
6. A second similarity failure returns a truthful limitation; it never weakens the threshold or copies the historical item.
7. Public state stores only the check status, safe band and rule version—not historical question text or similarity internals.

## Shared architecture

```mermaid
flowchart LR
    UI[Explicit Exam mode] --> S[Supervisor]
    S --> E[Exam Generator Specialist]
    E --> L[Lecture evidence tool]
    E -. Signals only .-> P[Safe exam-style profile]
    E --> B[Blueprint validator]
    E --> G[Gemini structured generation]
    G --> V[Question/solution validator]
    V --> C[Similarity checker]
    C --> A[Student exam + answer key artifacts]
    A --> PDF1[Student PDF renderer]
    A --> PDF2[Answer-key PDF renderer]
```

Only structured generation is model-driven. Catalog lookup, capability checks, counts, marks, type balance, citation membership, answer separation, duplication/similarity checks, persistence and PDF rendering are deterministic. The model never receives arbitrary file-write authority.

## Important limitations

- One generic solution PDF is image-only and was not OCRed.
- Two generic solution filenames cannot be reliably paired to a year.
- Historical duration is unknown from extracted text.
- Visual and equation-heavy questions require exact source-unit rendering; text extraction alone cannot validate all graphical facts.
- The capability matrix says what may be attempted. A concrete request still fails safely when its retrieved evidence is insufficient.

