# Architecture

CoursePilot is a multi-course learning and assessment RAG system with
page-level citations and selective multimodal enrichment.

## Ingestion

```text
PDF -> native text by physical page -> 200-word chunks / 40-word overlap
    -> selective low-text, empty, or verified visual page rendering
    -> cached Gemini Flash-Lite visual description

TXT  -> native UTF-8 logical section
DOCX -> native headings, paragraphs, lists, and tables
PPTX -> native slides, text, tables, and supported chart data
Image -> validated complete-image Gemini Vision description

Recovered content -> local language profile
  confident English -> Nomic (768 dimensions)
  non-English/mixed/uncertain -> BGE-M3 (1,024 dimensions)
  -> isolated Qdrant collection plus persisted document route
```

Native PDF chunks never cross page boundaries. Every point carries a document
ID, course when supplied, filename, file type, citation-unit type and number,
content type, and embedding-route metadata. PDF pages use a 1-based
`page_number`; TXT and DOCX use logical sections, PPTX uses slides, and
standalone images use image unit 1.

The adopted English collection, `coursepilot_multicourse_multimodal`, contains
1,338 native chunks plus one visual-description point for each of 45 selected
pages. The text-only `coursepilot_multicourse_nomic` collection remains an
unchanged baseline. Validated multilingual course collections use BGE-M3:
`coursepilot_ai_terms_bge_m3` and
`coursepilot_smart_energy_bge_m3`.

## Retrieval and generation

```text
Question
  -> query each active collection with its matching embedding model
  -> exact course/document filters when supplied
  -> dense first-stage candidates
  -> unique citation-unit deduplication
  -> embed the query and bounded candidate texts in BGE-M3 common space
  -> rerank to at most five metadata-valid citations
  -> Gemini Flash-Lite grounded answer or explicit abstention
```

Raw cosine scores from Nomic and BGE-M3 spaces are never compared. `/retrieve`
and `/query` use the same retrieval service. A document-scoped request uses the
route recorded at ingestion; a global request searches the available adopted
and general-document backends before common-space reranking.

The delete endpoint resolves an exact document ID, preflights approved local
paths and matching Qdrant points, deletes vector points first, and then removes
only safely attributable local artifacts. It never deletes a collection.

## Privacy and experimental boundaries

Native documents, extracted text, chunks, Vision caches, and Qdrant vectors
remain local and are ignored by Git. Only an individually selected rendered
PDF page is sent to Gemini Vision; complete PDFs and Office documents are not.
Standalone images necessarily send the validated complete image. During
`/query`, only the question and retrieved excerpts are sent for generation.

The live API remains dense-only. Recursive chunking, MMR, multi-query,
BM25/hybrid retrieval, structured generation, structure-aware visual ranking,
and conditional multi-aspect comparison decomposition remain measured,
unadopted experiments. OCR is not used.
