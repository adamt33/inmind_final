# CoursePilot Project Journal

## Project overview

CoursePilot is a retrieval-augmented generation system designed for university
course material. Its purpose is not simply to answer questions from lecture
PDFs, but to show where every answer came from and to remain honest when the
uploaded material does not contain enough evidence.

I built the project gradually. I first used six Deep Learning lectures to
create and evaluate a simple text-only baseline. Once every stage worked, I
expanded the system to Large Language Models and Database Systems. The current
corpus contains 25 PDFs and 1,334 pages across the three courses.

The project has now reached the following stage:

| Component | Current status |
| --- | --- |
| REST API | Working FastAPI endpoints for health checks, ingestion, retrieval, and grounded queries |
| Document ingestion | Native page-level PDF extraction with explicit empty- and low-text detection |
| Chunking | Page-aware chunks of at most 200 words with 40-word overlap |
| Embeddings | Local `nomic-embed-text:latest` embeddings through Ollama |
| Vector database | Persistent local Qdrant collections using cosine similarity |
| Retrieval | Dense retrieval with optional course filtering; MMR is available as an experimental alternative |
| Generation | Grounded Gemini Flash-Lite answers with validated page citations |
| Evaluation | Separate Deep Learning and balanced multicourse evaluation sets |
| Multimodal/OCR | Not implemented yet; the data and evaluations show that it is the next necessary improvement |

The most important result so far is that the simple text baseline is already
strong. On the balanced multicourse evaluation, dense retrieval found at least
one correct source within the first five results for 95.83% of answerable
questions. This did not mean the system was complete, however. It was much less
consistent at gathering *all* the pages required for multi-page answers, and
native text extraction could not represent several tables, diagrams, equations,
or pages with no extractable text.

Those failures shaped the next experiments. Course filtering was tested because
the corpus had grown from one course to three. It produced only a small
improvement, showing that cross-course confusion was not a major problem. MMR
reranking was then tested because dense retrieval often returned closely related
evidence. MMR increased document variety, but it did not improve the target
multi-page recall metric, so I did not adopt it as the default. This is an
important part of the project story: an advanced method was tested, measured,
and rejected when the evidence did not support it.

The next major stage is OCR and multimodal enrichment. This is justified by
real corpus failures rather than added only to make the architecture look more
advanced.

---

## 1. Starting with the data and the evaluation

The assignment emphasized that the architecture should follow the data and the
evaluation. I therefore avoided beginning with a large framework or an
overcomplicated retrieval strategy. Instead, I first inspected the documents
and asked what the system would actually need to handle.

The lecture material has several useful characteristics for a RAG project:

- It is divided into courses, lectures, and pages, which provides natural source
  metadata.
- Many pages are ordinary explanatory text.
- Other pages contain tables, equations, diagrams, schemas, and code examples.
- Some answers are located on one page, while others require evidence from
  several pages.
- Some plausible questions cannot be answered from the uploaded material and
  should be refused.

These characteristics led to two evaluation datasets.

### Deep Learning baseline evaluation

The first dataset contains 30 questions over the six Deep Learning PDFs:

- 20 development questions
- 10 held-out test questions
- 26 answerable questions
- 4 deliberately unanswerable questions

It includes direct facts, explanations, comparisons, multi-page reasoning,
equations or diagrams, and abstention cases. The development questions were
used to understand failures. The held-out questions were reported separately
and were not used to tune the baseline.

### Balanced multicourse evaluation

After the corpus was expanded, I created a separate balanced set of 30
questions:

- 10 Deep Learning questions
- 10 Large Language Models questions
- 10 Database Systems questions

Each course contributes eight answerable and two unanswerable questions, with
seven development and three held-out questions. Each course also contains three
questions that depend on a table, diagram, equation, schema, or code example.
This balance prevents the largest course from dominating the overall score.

The original Deep Learning evaluation remains unchanged. This matters because
the two evaluations answer different questions. The Deep Learning set measures
the first single-course baseline in depth, while the multicourse set measures
balanced behavior across the expanded system. Their overall scores should not
be treated as a perfectly controlled comparison of corpus size because the
question sets are different.

### How to read the retrieval metrics

Several metrics are needed because no single number describes retrieval
quality:

- **Hit@1** asks whether the first result is correct.
- **Hit@3** asks whether at least one correct result appears in the first three.
- **Hit@5** asks the same question over the first five.
- **MRR@5** rewards systems that place the first correct result nearer the top.
- **Page Recall@5** measures how many of all expected supporting pages appear in
  the first five.

The distinction between Hit@5 and page recall is central to this project. A
question may count as a Hit@5 success after retrieving one correct page, even
if its full answer requires five additional pages. Hit@5 therefore measures
whether retrieval found *some* useful evidence; page recall measures how
complete that evidence is.

---

## 2. Initial architecture

The first architecture was deliberately simple:

1. A PDF is uploaded through `POST /ingest`.
2. PyMuPDF extracts every page separately.
3. Empty and low-text pages are recorded explicitly.
4. Each non-empty page is divided into page-aware chunks.
5. Ollama generates a local Nomic embedding for every chunk.
6. Qdrant stores the vector together with its course, document, page, and chunk
   metadata.
7. A question is embedded and matched against the stored vectors.
8. The five retrieved excerpts are sent to Gemini Flash-Lite.
9. The model returns an answer and source identifiers.
10. The API validates those identifiers and builds citations from Qdrant
    metadata rather than trusting model-written filenames or page numbers.

The main technology choices were:

| Stage | Choice | Reason |
| --- | --- | --- |
| API | FastAPI | Simple REST endpoints, file uploads, validation, and clear testing |
| Native PDF parsing | PyMuPDF | Fast page-level extraction with reliable page numbering |
| Embeddings | `nomic-embed-text:latest` | Local, private, and suitable for semantic search |
| Vector database | Qdrant local mode | Persistent cosine search with metadata filtering |
| Generation | Gemini Flash-Lite | Structured grounded answers with manageable quota use |

I did not use LangChain or LlamaIndex. This was intentional. Direct Python made
it easier to inspect each stage, understand failures, and keep the project at an
appropriate level for a computer engineering capstone. It also prevented
framework behavior from hiding important implementation decisions.

The privacy boundary is straightforward. PDFs, extracted pages, chunks,
embeddings, and the Qdrant database stay local. Gemini receives only the
question and the five retrieved excerpts required to answer it. Secrets are
loaded from an ignored `.env` file and are not stored in source code or
evaluation results.

---

## 3. Phase one: native PDF ingestion

### Implementation

The ingestion endpoint stores each uploaded PDF under a UUID and extracts it
one page at a time with PyMuPDF. Page numbers are kept as 1-based values so
citations match the pages a student sees in a PDF reader. Extracted text and
page metadata are persisted as JSON for later chunking and indexing.

A document parser can appear to succeed even when a scanned page returns an
empty string. To avoid this silent failure, the pipeline classifies every page:

- A normal page contains enough native text.
- A low-text page is retained but flagged for inspection.
- An empty page is recorded as requiring OCR.

If any page is empty, the document status becomes `needs_ocr`. Low-text pages
produce `extracted_with_warnings`. At this baseline stage, flagged pages are
reported rather than repaired. This is not yet full OCR support, but it ensures
that missing text is visible and measurable.

### Deep Learning ingestion results

The first six PDFs were uploaded through the real API rather than passed
directly to a private script.

| PDF | Pages | Extracted characters | Normal pages | Low-text | Empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Introduction to Deep Learning | 51 | 28,280 | 51 | 0 | 0 |
| Fundamentals of Neural Networks | 77 | 63,636 | 77 | 0 | 0 |
| Convolutional Neural Network | 72 | 43,935 | 72 | 0 | 0 |
| Transfer Learning | 25 | 20,496 | 25 | 0 | 0 |
| Recurrent Neural Network | 64 | 37,542 | 64 | 0 | 0 |
| LSTM and GRU | 24 | 21,717 | 24 | 0 | 0 |
| **Total** | **313** | **215,606** | **313** | **0** | **0** |

All six documents produced native text on every page. This made PyMuPDF a
reasonable primary parser for the baseline. However, this result required a
careful interpretation. A page can contain enough selectable headings and
labels to pass the character threshold while its most important diagram or
equation remains invisible to the text extractor. Therefore, “zero empty
pages” does not mean “all meaning was captured.”

My conclusion was to keep native parsing as the fast default path while
planning a separate fallback for pages whose content is mainly visual. This
keeps normal documents efficient without pretending that text extraction alone
solves the hard cases.

---

## 4. Chunking, embeddings, and vector storage

### Why the chunks stay inside one page

Each page is chunked independently with a maximum of 200 whitespace-delimited
words and a 40-word sliding overlap. A chunk is never allowed to cross a page
boundary.

This design was chosen primarily for source attribution. If a chunk contained
text from two pages, the API would either have to cite both pages or risk giving
an inaccurate citation. Page-aware chunks guarantee that every result belongs
to one exact source page.

The overlap protects concepts that fall near a chunk boundary. Validation
confirmed that the overlap was exact, no source words were lost, and no chunk
crossed into another page. The 313 Deep Learning pages produced 317 chunks,
meaning only four pages required more than one chunk. Most lecture slides were
already short enough to remain intact.

This evidence argued against changing the chunk size without a measured
boundary failure. Later retrieval problems involved ranking and incomplete
multi-page coverage, not missing words between chunks.

### Embedding and indexing

Chunks are embedded locally through Ollama with
`nomic-embed-text:latest`. Nomic’s recommended task prefixes are added only to
the embedding input:

- `search_document:` for stored chunks
- `search_query:` for questions

The prefixes are not saved as lecture text. The model produces 768-dimensional
vectors.

Qdrant stores those vectors with cosine distance. Every point includes the
course, source filename, document ID, 1-based page number, chunk ID, chunk
index, word count, and text. Deterministic chunk identifiers make re-indexing
idempotent instead of creating duplicate points.

The first collection, `coursepilot_dl_nomic_baseline`, contains exactly 317
points, matching the 317 Deep Learning chunks.

---

## 5. Deep Learning retrieval baseline

### Overall results

The 26 answerable Deep Learning questions were evaluated with five retrieved
results per question.

| Split | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Page Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 0.8077 | 0.9231 | 0.9615 | 0.8686 | 0.7685 |
| Development | 0.8889 | 0.9444 | 0.9444 | 0.9074 | 0.7119 |
| Held-out test | 0.6250 | 0.8750 | 1.0000 | 0.7812 | 0.8958 |

The baseline ranked a correct page first for about 81% of answerable questions
and placed a correct page somewhere in the first five for 25 of 26 questions.
An MRR of 0.8686 also shows that the first correct result was usually near the
top rather than appearing only at rank five.

Page recall gives a more cautious view. The system retrieved about 77% of all
expected pages. It was therefore good at finding an entry point to the answer,
but it sometimes missed additional evidence needed for complete explanations.

The held-out Hit@1 score was lower than the development score, but held-out
Hit@5 reached 1.0000. On this small test set, the system still found correct
evidence; it simply did not always rank that evidence first. Since only eight
held-out questions were answerable, this difference should be reported rather
than overinterpreted.

### Results by question type

| Question type | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Page Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct fact | 0.7500 | 0.7500 | 0.8750 | 0.7812 | 0.8750 |
| Explanation | 0.8333 | 1.0000 | 1.0000 | 0.8889 | 0.7389 |
| Comparison | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9333 |
| Multi-page reasoning | 0.7500 | 1.0000 | 1.0000 | 0.8750 | 0.3452 |
| Equation or diagram | 0.6667 | 1.0000 | 1.0000 | 0.8333 | 0.8333 |

Comparison questions were the strongest category. Multi-page questions exposed
the most important weakness. They achieved perfect Hit@5 because at least one
relevant page was always found, but page recall was only 0.3452. In other
words, the result could look successful according to Hit@5 while still
retrieving only a small part of the evidence needed for the full answer.

Three development questions illustrate different failure modes:

- **DL-007:** The correct RNN page did not enter the top five, although several
  nearby pages from the correct lecture were retrieved. This was a semantic
  ranking failure.
- **DL-012:** The first relevant page appeared at rank three, and only two of
  four expected pages were retrieved. Closely related RNN and LSTM content
  competed with the target evidence.
- **DL-022:** One correct transfer-learning page ranked first, but only one of
  six expected pages appeared. The results were relevant but incomplete.

The chunk validation had already shown that no words were lost at boundaries.
These failures therefore did not justify changing the 200/40 chunking strategy.
They pointed instead to semantic ranking and evidence-selection problems.

### Why similarity was not used as a refusal threshold

The mean top result score was 0.8204 for answerable questions and 0.6969 for
unanswerable questions. The unanswerable scores were 0.7696, 0.7227, 0.6195,
and 0.6757. Because these values overlap with plausible answerable scores, no
single threshold could reliably separate the two groups.

Adding a threshold anyway would have made the system appear more decisive while
causing unsupported refusals or false answers. I therefore left answerability
to the grounded generation stage and documented threshold calibration as a
future task requiring more data.

### Baseline retrieval conclusion

The first retrieval baseline was successful enough to preserve:

- Page-aware chunking maintained citation accuracy and did not lose source
  words.
- Dense retrieval found correct evidence within five results for almost every
  answerable question.
- The main weakness was incomplete evidence coverage, especially when an answer
  spanned several pages.

The architecture was kept unchanged for generation so retrieval and generation
could be evaluated as one controlled baseline.

---

## 6. Deep Learning grounded-generation baseline

### How grounded answers are produced

The `/query` endpoint retrieves five excerpts and labels them S1 through S5.
Gemini receives the question and only those excerpts. It must return a
structured answerability decision, an answer, and the identifiers of the
sources it used.

The API does not trust model-written filenames or page numbers. It validates
every source identifier against S1–S5 and constructs the final citations from
Qdrant metadata. If the model cannot support an answer from the retrieved
context, the API returns:

> I cannot answer this from the provided course materials.

This design separates fluent language generation from authoritative source
metadata.

### A useful dead end: the first Gemini model

The first generation run used `gemini-3.5-flash`. Its daily quota stopped the
evaluation after 17 of 30 questions, before the judge stage could be completed.
The partial file was not presented as a baseline and was removed so results
from different models would not be mixed.

The replacement, `gemini-3.5-flash-lite`, completed all 30 generations and all
26 answerable judge evaluations without interruption. This model change was
practical rather than architectural: retrieval, prompts, top-k, citations, and
evaluation questions stayed the same.

### Generation results

| Split | Answer rate | Citation validity | Gold citation precision | Gold page recall | Fact coverage | Fully covered | Groundedness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 0.9615 | 1.0000 | 0.7049 | 0.6192 | 0.8538 | 0.6538 | 0.9923 |
| Development | 0.9444 | 1.0000 | 0.7143 | 0.5657 | 0.8352 | 0.6667 | 0.9889 |
| Held-out test | 1.0000 | 1.0000 | 0.6842 | 0.7396 | 0.8958 | 0.6250 | 1.0000 |

The system answered 25 of 26 answerable questions. It also refused all four
unanswerable questions correctly, with no false answers.

Citation validity reached 1.0000. This means every citation returned by the API
really belonged to one of the retrieved Qdrant sources. It does *not* mean each
citation was the ideal gold page. Gold citation precision of 0.7049 shows that
some answers cited extra pages, while gold page recall of 0.6192 shows that some
expected pages were not cited.

Fact coverage was 0.8538, so the generated answers included roughly 85% of the
facts expected by the evaluation. Only 65.38% of answerable questions were
fully covered. Groundedness, however, was 0.9923. This combination is
informative: the system was highly reliable about the claims it made, but it
was sometimes incomplete.

### Results by answer type

| Question type | Answer rate | Gold page recall | Fact coverage | Fully covered | Groundedness |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct fact | 0.8750 | 0.7500 | 0.8750 | 0.8750 | 1.0000 |
| Explanation | 1.0000 | 0.6000 | 0.8417 | 0.3333 | 1.0000 |
| Comparison | 1.0000 | 0.7167 | 0.9500 | 0.8000 | 0.9600 |
| Multi-page reasoning | 1.0000 | 0.2292 | 0.7500 | 0.5000 | 1.0000 |
| Equation or diagram | 1.0000 | 0.6667 | 0.8000 | 0.6667 | 1.0000 |

The same weakness seen in retrieval continued into generation. Multi-page
answers had the lowest gold page recall, and equation or diagram questions
were not always fully expressed in extracted text.

Examples make the relationship between retrieval and generation clearer:

- **DL-001** was a representative success. The answer correctly explained
  generalization error, cited page 50 of the introductory lecture, and received
  full coverage and groundedness.
- **DL-007** incorrectly refused an answer because retrieval omitted the page
  describing many-to-one sentiment classification. This was mainly a retrieval
  failure, not a language-generation failure.
- **DL-022** gave a grounded but incomplete answer because the retrieved
  context did not contain the full freeze, classifier-replacement, and gradual
  unfreezing strategy.
- **DL-025** explained the recursive hidden-state flow but omitted some
  intermediate equations and the explicit reuse of shared weights. The missing
  diagram structure reduced completeness.

The generation results led to a clear conclusion: changing the prompt was not
the first priority. The model was already highly grounded. More complete
retrieved evidence was needed before prompt refinement could reasonably improve
answer coverage.

One evaluation limitation remains: Gemini Flash-Lite generated and judged the
answers using the same model family. The structured judge is useful, but it is
not independent. Final evaluation should therefore include manual spot checks
or a separate fact checklist.

---

## 7. Expanding from one course to three

### Full corpus

After establishing the baseline, I added 12 Large Language Models PDFs and
seven Database Systems PDFs. The original six Deep Learning documents were
preserved.

| Course | PDFs | Pages | Characters | Normal pages | Low-text | Empty | Chunks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deep Learning | 6 | 313 | 215,606 | 313 | 0 | 0 | 317 |
| Large Language Models | 12 | 499 | 267,649 | 468 | 24 | 7 | 499 |
| Database Systems | 7 | 522 | 500,681 | 522 | 0 | 0 | 522 |
| **Total** | **25** | **1,334** | **983,936** | **1,303** | **24** | **7** | **1,338** |

The corpus grew by more than four times in page count, from 313 to 1,334 pages.
The vector index similarly grew from 317 to 1,338 points. Database Systems
contributed the largest amount of extracted text.

The LLM documents exposed the first serious native-extraction limitation.
Twenty-four pages contained little text, and pages 75–81 of
`COE548_L10.pdf` contained no native text at all. These seven pages produced no
chunks. Importantly, the pipeline did not silently discard them: they were
reported and the document was marked as requiring OCR.

This behavior is suitable for an honest baseline, but it is not sufficient for
the final robust ingestion requirement. Detection tells us where extraction
failed; OCR or visual understanding is still needed to make those pages
searchable.

### Multicourse index validation

The new `coursepilot_multicourse_nomic` collection contains:

- 1,338 unique points and chunk IDs
- 25 unique documents
- 317 Deep Learning chunks
- 499 Large Language Models chunks
- 522 Database Systems chunks
- 768-dimensional Nomic vectors
- Complete course, document, filename, page, chunk, word-count, and text
  metadata

All 1,334 pages were checked. There were no lost-word pages, incorrect overlap
pairs, duplicate chunk IDs, non-empty pages without chunks, or empty pages with
chunks. The original 317-point Deep Learning collection was not changed.

Scaling the corpus therefore did not introduce metadata or indexing errors. The
remaining limitations came from information representation and ranking rather
than corrupted storage.

---

## 8. Multicourse dense-retrieval baseline

The balanced 30-question dataset was evaluated in two modes:

- **Global retrieval:** search all three courses.
- **Course-filtered retrieval:** restrict the search to the known course.

The comparison tests whether course filtering is worth adding as an automatic
routing stage.

### Overall results

Metrics below cover the 24 answerable questions.

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Page Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global | 0.7083 | 0.8750 | 0.9583 | 0.8035 | 0.7639 |
| Course-filtered | 0.7083 | 0.9167 | 0.9583 | 0.8160 | 0.7639 |

Global retrieval ranked a correct page first for 17 of 24 answerable questions
and found a correct page within five results for 23 of 24. It covered about 76%
of all expected pages.

Filtering produced a modest improvement. Hit@3 rose from 87.50% to 91.67%, and
MRR rose from 0.8035 to 0.8160. Hit@1, Hit@5, and page recall did not change.
Most of the benefit came from one Deep Learning question whose correct page
moved from rank five to rank two.

### Results by course

| Course and mode | Hit@1 | Hit@5 | MRR@5 | Page Recall@5 |
| --- | ---: | ---: | ---: | ---: |
| Deep Learning, global | 0.6250 | 1.0000 | 0.7229 | 0.7708 |
| Deep Learning, filtered | 0.6250 | 1.0000 | 0.7604 | 0.7708 |
| Large Language Models, global | 0.7500 | 0.8750 | 0.8125 | 0.7396 |
| Large Language Models, filtered | 0.7500 | 0.8750 | 0.8125 | 0.7396 |
| Database Systems, global | 0.7500 | 1.0000 | 0.8750 | 0.7813 |
| Database Systems, filtered | 0.7500 | 1.0000 | 0.8750 | 0.7813 |

Database Systems had the strongest MRR and perfect Hit@5. Deep Learning had the
lowest Hit@1 in this balanced set, although it still reached perfect Hit@5.
Large Language Models had the only complete answerable miss in the top five:
LLM-008, whose answer depended on a bigram table.

### Was course confusion a real problem?

Across all 30 questions, including the unanswerable ones, the global top result
belonged to the correct course in 28 cases, or 93.33%. A result from the correct
course appeared somewhere in the top five for 96.67%.

This showed that adding two courses did not cause widespread cross-course
confusion. Automatic course routing would add code and a new possible failure
point for only a small measured gain. The API therefore keeps optional manual
course filtering, but automatic routing was postponed.

### What actually failed

The balanced dataset made two weaknesses particularly visible.

First, multi-page questions achieved page Recall@5 of only 0.6111. In
DL-MC-005, retrieval returned five closely related transfer-learning pages but
covered only one of six expected pages. The results were semantically relevant,
yet they did not provide the complete evidence set.

Second, visual-required Hit@5 was 0.8889, compared with 1.0000 for non-visual
questions. LLM-008 completely missed the pages containing the required bigram
table. Native extraction preserved some words but not the table relationships
that gave those words meaning.

Database performance did not support an immediate move to hybrid BM25. The
exact SQL `LIKE` question ranked first, and Database Systems achieved perfect
Hit@5. Hybrid search may still become useful with a larger set of exact-token
questions, but the current evidence does not make it the strongest priority.

Unanswerable top-result scores also overlapped plausible answerable scores.
As in the first baseline, a fixed similarity threshold was not introduced.

### Multicourse baseline conclusion

Page-aware dense retrieval scaled well from one course to three. It remained
strong on ordinary text questions and rarely searched the wrong course. The
main limitation was not general semantic search quality; it was incomplete
multi-page coverage and weak representation of visual content.

This finding justified a controlled diversity experiment before changing the
chunks or embedding model.

---

## 9. MMR diversity experiment

### Why MMR was tested

Dense retrieval ranks every chunk independently by similarity to the question.
This can fill the final result list with several chunks that express nearly the
same idea. Maximum Marginal Relevance, or MMR, reranks an initial candidate
pool by balancing two objectives:

- relevance to the question
- difference from results already selected

The hope was that a more varied top five would include additional pages needed
for multi-page answers.

MMR was added as an optional strategy without changing ingestion, chunks,
embeddings, or the Qdrant index. Qdrant first returned 20 dense candidates, and
MMR selected the final five using the stored vectors. This isolated the effect
of reranking.

### Development-set tuning

Three lambda values were tested. A higher lambda gives more weight to relevance;
a lower value gives more weight to diversity.

The selection rule was defined before examining held-out results:

1. Choose the highest development multi-page Recall@5.
2. Break a tie using overall MRR@5.
3. Break any remaining tie using Hit@5.

| Lambda | Development multi-page Recall@5 | Development MRR@5 | Development Hit@5 |
| ---: | ---: | ---: | ---: |
| 0.50 | 0.5000 | 0.8644 | 1.0000 |
| 0.70 | 0.6111 | 0.8574 | 0.9722 |
| 0.85 | 0.6111 | 0.8519 | 0.9444 |

Lambda 0.70 tied 0.85 on the primary metric and won the MRR tie-break. Lambda
0.50 produced the best MRR and Hit@5 but reduced the metric the experiment was
supposed to improve. It was therefore not selected.

### Controlled comparison

| Mode and strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Page Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global dense | 0.7083 | 0.8750 | 0.9583 | 0.8035 | 0.7639 |
| Global MMR | 0.7083 | 0.9167 | 0.9583 | 0.8090 | 0.7326 |
| Filtered dense | 0.7083 | 0.9167 | 0.9583 | 0.8160 | 0.7639 |
| Filtered MMR | 0.7083 | 0.9583 | 1.0000 | 0.8208 | 0.7535 |

MMR improved several ranking metrics. Global Hit@3 rose from 0.8750 to 0.9167,
and filtered Hit@3 rose from 0.9167 to 0.9583. Filtered Hit@5 reached 1.0000.
These gains show that MMR was not useless.

However, it failed its main objective. Development multi-page Recall@5 stayed
at 0.6111 instead of improving. Overall global page recall fell by 0.0313, and
filtered page recall fell by 0.0104. The predefined adoption rule required
multi-page recall to improve while overall Hit@5 fell by no more than five
percentage points. Since the first condition failed, MMR was not eligible to
replace dense retrieval.

### Held-out behavior

Held-out questions were evaluated only after lambda selection.

| Mode and strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Page Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global dense | 0.5000 | 0.6667 | 1.0000 | 0.6583 | 0.9167 |
| Global MMR | 0.5000 | 0.8333 | 1.0000 | 0.6806 | 0.9167 |
| Filtered dense | 0.5000 | 0.8333 | 1.0000 | 0.7083 | 0.9167 |
| Filtered MMR | 0.5000 | 1.0000 | 1.0000 | 0.6944 | 0.9167 |

Held-out Hit@5 and page recall were unchanged. Global MRR improved slightly,
while filtered MRR decreased slightly. These mixed results supported the
development-based decision rather than overturning it.

### Why greater diversity did not solve the problem

Dense retrieval already returned five different pages on average. MMR did not
increase that number; it remained 5.0000. What MMR increased was the number of
different documents represented:

- Global unique documents increased from 1.8000 to 2.3000.
- Filtered unique documents increased from 1.6667 to 1.9667.

Different documents were not necessarily the missing gold pages. MMR sometimes
replaced a useful related page with a diverse but less relevant page.

Every answerable question had at least one gold page among its first 20 dense
candidates. Candidate Hit@20 was therefore 1.0000. This is an important
diagnosis: candidate generation was strong, but the final selection of five
pages was not always optimal.

MMR helped some individual questions. With course filtering, LLM-008 improved
from a complete miss to rank five. DL-MC-002 moved from rank four to rank three,
and global DL-MC-008 moved from rank five to rank four. The trade-off was that
DL-MC-003, LLM-003, and DB-004 each lost 0.2500 page recall.

### MMR conclusion

MMR was implemented correctly and produced measurable changes, but generic
document diversity was not the same as useful evidence coverage. I therefore
kept dense retrieval as the default and retained MMR as an explicit optional
strategy for demonstration and comparison.

This negative result strengthens the report. It shows that architecture was not
made more complex merely because a technique is considered advanced. A future
retrieval experiment could use a learned reranker, query decomposition, or a
page-coverage-aware selection rule, but none should be adopted without another
controlled evaluation.

---

## 10. Evidence-based decision record

| Finding | Evidence | Decision |
| --- | --- | --- |
| Native parsing works well for normal lecture text. | All 313 Deep Learning pages and 1,303 multicourse pages produced normal text. | Keep PyMuPDF as the primary extraction path. |
| Native parsing is not sufficient for the whole corpus. | There are 24 low-text and seven empty-text LLM pages, plus a missed bigram table. | Add OCR and multimodal descriptions as a fallback. |
| Page-aware chunking is not the current bottleneck. | No source words were lost, chunks never crossed pages, and dense Hit@5 reached 0.9583. | Keep the 200-word/40-word-overlap strategy. |
| Automatic course routing would offer little current benefit. | Global top-1 course accuracy was 93.33%; filtering changed only Hit@3 and MRR. | Keep optional manual filtering and postpone routing. |
| Similarity cannot safely determine answerability. | Answerable and unanswerable score ranges overlap. | Do not add an unsupported fixed threshold. |
| Generic MMR improves variety but not required-page coverage. | Multi-page Recall@5 stayed at 0.6111 and overall page recall decreased. | Keep dense as default and MMR as optional. |
| BM25 is not yet the clearest priority. | The exact SQL `LIKE` question ranked first and Database Hit@5 was 1.0000. | Reconsider hybrid search only if more exact-token failures appear. |
| Generation is grounded but sometimes incomplete. | Groundedness was 0.9923, while the fully covered answer rate was 0.6538. | Improve evidence before changing the prompt. |

---

## 11. Current limitations

The current results should be interpreted with the following limitations:

- The Deep Learning and multicourse evaluations contain different questions, so
  their overall metrics are not a controlled measurement of corpus-size
  degradation.
- The multicourse evaluation contains only 30 questions. Each course and
  question category therefore has a small sample.
- Gold pages were selected manually and may not include every reasonable source
  page.
- The same Gemini model family generated and judged the Deep Learning answers.
- Native extraction does not understand relationships inside diagrams, tables,
  equations, or schemas.
- Seven pages are detected as having no native text but are not yet searchable.
- OCR and multimodal descriptions have not yet been implemented or evaluated.
- Only three lambda values were tested in the MMR experiment.
- The conclusions apply to the uploaded university material and should not be
  generalized to every document collection.

These limitations do not invalidate the results. They define what the current
numbers can and cannot prove, and they identify what must be addressed before
the final system is presented.

---

## 12. Current conclusion and next step

CoursePilot has progressed from a six-document Deep Learning prototype to a
working three-course RAG system containing 25 PDFs, 1,334 pages, and 1,338
indexed chunks. Its REST API performs real document ingestion, persistent
vector indexing, retrieval, grounded generation, citation validation, and
course filtering.

The strongest result is the performance of the simple text baseline. Dense
retrieval finds at least one correct page within the first five for 95.83% of
answerable multicourse questions. The Deep Learning generation baseline answers
25 of 26 answerable questions, refuses all four unanswerable questions, covers
about 85% of expected facts, and achieves 99.23% groundedness.

The evaluations also show why those headline numbers are not the whole story.
The system often finds one useful page without collecting every page needed for
a complete answer. It also cannot reliably represent visual relationships or
native-text-empty pages. Course filtering offers only a minor benefit, and
generic MMR diversity does not solve the multi-page coverage problem.

The next improvement will therefore target the document representation itself:

1. Apply OCR to pages with no usable native text.
2. Generate concise descriptions for selected tables, diagrams, equations, and
   other visually important pages.
3. Embed those descriptions with their original page metadata.
4. Re-run the same visual and multicourse evaluations.
5. Compare the enriched system with the preserved text-only baseline.

This sequence keeps the project honest and measurable. The final architecture
is not being chosen in advance. Each new component is added because the data
and evaluation revealed a specific failure that the component is intended to
solve.

## Multimodal quality correction and final generation evaluation

After adopting the multimodal collection, I performed a stricter audit to determine whether Gemini’s visual descriptions contained the exact facts required by the six difficult visual questions. This was necessary because retrieving the correct page does not automatically prove that its generated description accurately represents every important visual relationship.

The audit found that five of the six original visual descriptions contained all the required facts. The exception was MM-HC-002, which referred to the attention diagram on page 77 of `COE548_L10.pdf`. The original description correctly identified the generated output as “I saw a cat,” but it did not clearly state that the third source-word position had the strongest attention or that this position corresponded to the word “cat.”

The preserved v1 audit records for MM-HC-002 were therefore corrected from true to false. This correction changed only the visual fact-quality labels. It did not change the original v1 retrieval ranks or metrics. Keeping the original results unchanged preserves an honest record of what the first version achieved.

Only page 77 was processed again. The other 44 visual pages were not reprocessed, which avoided unnecessary Gemini requests. Several improved prompt versions were examined. Version 2 recognized that the third attention bar was the strongest but did not express all the required relationships clearly. Version 3 explicitly connected the generated output “I saw a cat,” the strongest third source position, and the mapping of that position to “cat.” Version 4 omitted the strongest-attention fact and was therefore rejected. The cached version 3 result was selected without making another unnecessary Gemini request.

The old page-77 visual point was replaced rather than added as a second point. The multimodal collection consequently remained at 1,383 points and contained exactly one visual representation for page 77. The final record now makes an important distinction: the original v1 descriptions fully captured five of the six hard cases, while the corrected v3 collection captured all six.

The `/query` endpoint was also investigated because an earlier request had returned a 503 Service Unavailable response. The exact historical cause could not be recovered because the original exception handler replaced the underlying error with a general message. The server logging was improved so that future failures record a sanitized error type and cause while continuing to protect the Gemini API key and internal traceback information.

A new request using the page-77 attention question returned HTTP 200. The system answered that the English output was “I saw a cat” and that the third source-word position, corresponding to “cat,” received the strongest attention. It cited page 77 of `COE548_L10.pdf` through the corrected v3 visual representation. This confirmed that the current endpoint could retrieve the visual evidence and use it to generate the required answer.

The adopted multimodal collection was then evaluated on the complete balanced set of 30 questions. Unlike the earlier retrieval experiment, this evaluation tested the final answers generated from the retrieved evidence. The dataset contained 24 answerable questions and six deliberately unanswerable questions.

The system answered all 24 answerable questions and correctly abstained from all six unanswerable questions. Every generated answer contained a valid citation, no answerable question was incorrectly rejected, and the system did not invent answers for questions that were not supported by the course material.

Expected-fact coverage reached 92.22%, meaning that the answers included most of the required information. The fully covered answer rate was 79.17%, while groundedness reached 99.17%. Nineteen answers included every expected fact. Four answers were supported by the retrieved material but omitted some expected details. One answer included an unsupported explanatory statement.

In five cases, the correct source page was present in the retrieved evidence, but the generation stage did not include every expected fact. These cases were DL-MC-003, DL-MC-005, DL-MC-007, DB-003, and DB-008. This shows that their remaining weakness came from answer construction rather than failure to retrieve the evidence.

A controlled generation comparison was also performed using the six difficult visual cases. The text-only system answered only three of the six questions and incorrectly abstained from the other three because their important information was not properly represented as searchable text. The corrected multimodal system answered all six questions, included every expected fact, cited all six correct source pages, and produced no unsupported claims in the hard-case comparison.

For example, the multimodal system answered the two attention-diagram questions that the text-only system could not answer. It also recovered the probabilities from the LLM bigram table. Both systems could answer the functional-dependency, convolution, and entity-relationship questions because those pages already contained some usable native text. However, multimodal enrichment improved the ranking of the entity-relationship diagram from fifth to first.

These results demonstrate that selective multimodal enrichment improves more than page retrieval. It also allows the final generation stage to answer questions whose evidence exists inside diagrams, tables, schemas, equations, and image-only pages.

The correction of MM-HC-002 was small but important for maintaining accurate evaluation records. It did not invalidate the decision to adopt the multimodal collection. Instead, it identified one incomplete visual description, corrected only the affected page, and confirmed that the revised system could retrieve and answer all six difficult visual questions.

The final evaluation also identified the remaining limitations. Some answers omitted details even though the correct evidence had been retrieved, and one answer contained an unsupported explanation. Explanation questions and multi-page questions remained weaker than direct-fact questions. A future experiment should therefore test multi-query retrieval or query decomposition specifically on questions that require evidence from several pages, while avoiding the repetition of evaluations whose results are already stable.

##  Multi-query retrieval experiment

After multimodal enrichment, multi-page questions remained one of the weaker categories. I therefore tested multi-query retrieval to determine whether dividing a complex question into smaller searches would recover more supporting pages.

For each question, Gemini generated two or three focused subqueries. CoursePilot searched using both the original question and the generated subqueries, retrieved ten candidates for each search, and combined their rankings using Reciprocal Rank Fusion. Duplicate document-page results were removed, leaving five unique pages. Decompositions were cached so each question required only one Gemini call.

The experiment used the three existing multi-page development questions: DL-MC-005, LLM-005, and DB-005. Dense retrieval achieved Hit@1, Hit@3, and Hit@5 scores of 1.0000, with an MRR of 1.0000 and page recall of 0.6111. Multi-query maintained Hit@3 and Hit@5 at 1.0000, but Hit@1 decreased to 0.3333 and MRR decreased to 0.6667. Page recall remained unchanged at 0.6111.

Multi-query did not retrieve any additional gold pages. It recovered the same one of six pages for the transfer-learning question, two of three pages for the self-attention question, and all three pages for the functional-dependency question. Some correct pages also moved lower in the ranking because the fusion process gave weight to additional but non-gold results.

The predefined adoption rule required page recall to improve without reducing Hit@5. Since page recall remained unchanged and ranking quality became worse, multi-query was not adopted. Dense retrieval remains the default, while multi-query remains available only as an experimental API strategy. Generation and judging were skipped because retrieval did not pass the adoption rule, limiting the experiment to three Gemini decomposition calls.

This result shows that breaking a question into smaller searches does not automatically improve evidence coverage. In this corpus, the generated subqueries repeated information already represented by the original questions and changed the ranking without recovering the missing pages. The unsuccessful result is retained as an honest advanced-retrieval experiment and motivates testing a different retrieval signal through combined BM25 and dense hybrid search.


## BM25 and hybrid retrieval experiment

After multimodal enrichment improved visual retrieval, I tested whether exact-word matching could provide an additional retrieval signal. A page-level BM25 index was built from the existing multimodal collection. Native chunks and visual descriptions belonging to the same page were combined, producing 1,334 searchable page documents without modifying the 1,383 stored vectors.

I compared three strategies on the answerable development questions:

Strategy	Hit@1	Hit@3	Hit@5	MRR@5	Page Recall@5
Dense	0.8333	1.0000	1.0000	0.9074	0.7685
Lexical	0.8333	0.8889	0.8889	0.8611	0.6157
Hybrid	0.7778	0.9444	0.9444	0.8519	0.7130

BM25 performed particularly well on exact terms, equations, identifiers, and table values. In the six diagnostic hard cases, lexical Hit@1 reached 0.8333 compared with 0.3333 for dense retrieval. Hybrid retrieval also improved visual page recall from 0.9167 to 1.0000.

However, these targeted gains did not transfer to the complete development set. Hybrid retrieval reduced Hit@1, Hit@5, MRR, and overall page recall. It also lowered multi-page recall and removed the only retrieved correct page for LLM-001. Therefore, it failed the predefined adoption rule.

Decision: Keep dense retrieval as the default. Preserve lexical and hybrid as explicit experimental API strategies because they remain useful for exact-term questions. No held-out or generation evaluation was performed after the development gate failed, resulting in zero Gemini calls.

This experiment provides another useful negative result: exact matching is valuable for specific question types, but equal-weight fusion can displace stronger semantic results. A retrieval method should therefore not be adopted based only on a few improved hard cases.

## Multilingual embedding comparison

To test multilingual retrieval, I added the Arabic–English AI terminology dictionary as an isolated experiment. Its 148 pages were extracted once and divided into 327 chunks. The exact same chunks were embedded separately using the existing Nomic model and the multilingual BGE-M3 model, ensuring that only the embedding model changed.

Five pages had no native text and were explicitly reported rather than silently accepted. Vision and OCR were not used because this experiment focused specifically on comparing text embeddings.

### Development results

| Model  |  Hit@1 |  Hit@3 |  Hit@5 |  MRR@5 | Page Recall@5 |
| ------ | -----: | -----: | -----: | -----: | ------------: |
| Nomic  | 0.3333 | 0.3333 | 0.4167 | 0.3542 |        0.4167 |
| BGE-M3 | 0.7500 | 0.7500 | 0.8333 | 0.7667 |        0.8333 |

The largest difference appeared in Arabic retrieval. Nomic failed to retrieve a correct page for all four Arabic development questions, while BGE-M3 achieved perfect Arabic Hit@5 and MRR. Cross-language Hit@5 also improved from 0.50 to 0.75. English Hit@5 remained unchanged at 0.75, although BGE-M3 was slightly slower.

BGE-M3 passed every predefined development condition. The separate four-question held-out check also supported the result: Nomic retrieved no correct pages, while BGE-M3 achieved Hit@5 and page recall of 0.50.

**Decision:** Use BGE-M3 for this Arabic–English AI terminology collection and retain it as a candidate for later multilingual routing. Nomic remains unchanged for the existing English course collection.

This conclusion is intentionally limited. The experiment used one dictionary and 16 questions, so it does not prove that BGE-M3 is superior for every language or document domain. Additional multilingual documents would require further validation before making a universal routing decision.

Multilingual retrieval and routing

The earlier Arabic–English dictionary experiment showed that BGE-M3 handled multilingual retrieval better than Nomic. A small six-entry Arabic, French, and English Smart Energy document was then used as a second-domain smoke test. BGE-M3 achieved 1.0000 Hit@1 and MRR@5, compared with 0.3333 Hit@1 and 0.5333 MRR@5 for Nomic. Because this dataset was small, it was treated as supporting evidence rather than a separate major experiment.

The API now routes AI Terminology and Multilingual Smart Energy requests to their BGE-M3 collections. All other courses continue using the adopted Nomic multimodal collection. Six multilingual generation questions were answered correctly with complete faithfulness, valid citations, appropriate response languages, and no unsupported claims. This completed the multilingual verification, so no additional multilingual experiments were required.

 ## Fixed-size versus recursive chunking

I compared the existing page-aware fixed-size strategy with recursive boundary-aware chunking. Both used a maximum of 200 words and approximately 40 words of overlap.

Both strategies produced 1,338 native chunks with the same average length of 72.60 words. Consequently, all retrieval metrics were identical: Hit@5 remained 1.0000, MRR@5 remained 0.9074, and Page Recall@5 remained 0.7685. No question gained or lost evidence.

The recursive strategy provided no benefit because most lecture pages were already shorter than the chunk-size limit. It therefore produced the same boundaries as fixed-size chunking. Since the predefined gate required a strict improvement, recursive chunking was rejected and the simpler fixed-size multimodal collection remained the default.

## API usage examples

The final API documentation includes verified Swagger and Windows
`curl.exe` examples for ingestion, retrieval, grounded answers, refusal,
DOCX sections, PPTX slides, image-only PDF Vision evidence, Arabic BGE-M3
routing, and safe document deletion. Compact request and response examples,
expected citation units, and format limitations are available in the
[complete API usage examples](api_examples.md).
