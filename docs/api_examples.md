# CoursePilot API usage examples

These examples were verified against the live FastAPI application on
`http://127.0.0.1:8000`. Open `http://127.0.0.1:8000/docs` for Swagger UI.
Identifiers vary on every upload, so responses use `<document_id>` even though
the response fields and shapes below come from verified API responses.
Replace the sample `.\fixtures\...` paths with the locations of your own
copies of those verification files.

The examples assume PowerShell. The explicit `curl.exe` name avoids
PowerShell aliases, backticks continue a command onto the next line, and the
multipart examples use Windows-compatible `-F` syntax. Start the API and local
Ollama service before running them. `/query` also requires a configured Gemini
key; never place that key in a request or command.

## 1. General document ingestion

- **Endpoint:** `POST /ingest`
- **Purpose:** Save, extract, chunk, embed, and index a supported document.
- **Expected citation unit:** `page` for this PDF.
- **Expected status:** HTTP `200`.

In Swagger, expand **POST /ingest**, select **Try it out**, leave `course`
empty, choose the PDF, and select **Execute**.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "file=@.\fixtures\CoursePilot_Demo_Native_Visual.pdf;type=application/pdf"
```

The multipart request contains the `file` part only; omitting `course` stores
it as `null`. A compact verified response was:

```json
{
  "document_id": "<document_id>",
  "filename": "CoursePilot_Demo_Native_Visual.pdf",
  "course": null,
  "file_type": "pdf",
  "status": "extracted",
  "citation_unit": "page",
  "total_pages": 1,
  "total_chunks": 1,
  "indexed_chunks": 1,
  "embedding_model": "nomic-embed-text:latest",
  "collection_name": "coursepilot_documents_nomic",
  "has_visual_enrichment": false
}
```

Verify the returned `document_id`, nullable `course`, file and citation types,
chunk/index counts, embedding model, collection, and status. Keep the
`document_id` for document-scoped retrieval or deletion.

## 2. Retrieve evidence

- **Endpoint:** `POST /retrieve`
- **Purpose:** Return up to five unique citation units without generating an
  answer.
- **Expected citation unit:** `page`.
- **Expected status:** HTTP `200`.

In Swagger, expand **POST /retrieve**, select **Try it out**, paste the JSON
body, replace `<document_id>`, and select **Execute**.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/retrieve" `
  -H "Content-Type: application/json" `
  --data-raw '{"question":"How often do the temperature sensors record a reading?","document_id":"<document_id>","top_k":5}'
```

Request body:

```json
{
  "question": "How often do the temperature sensors record a reading?",
  "document_id": "<document_id>",
  "top_k": 5
}
```

Compact verified response:

```json
{
  "document_id": "<document_id>",
  "retrieval_strategy": "dense_document_scoped",
  "embedding_model": "nomic-embed-text:latest",
  "collection_name": "coursepilot_documents_nomic",
  "results": [
    {
      "rank": 1,
      "filename": "CoursePilot_Demo_Native_Visual.pdf",
      "file_type": "pdf",
      "citation_unit": "page",
      "unit_number": 1,
      "page_number": 1,
      "matched_content_types": ["native_text"],
      "text": "Temperature sensors record one reading every 12 seconds."
    }
  ]
}
```

Verify rank `1`, the exact filename and document ID, page `1`, `native_text`,
and the evidence containing “every 12 seconds.” `document_id` makes Qdrant use
the selected upload's stored collection and embedding model.

## 3. Ask a grounded question

- **Endpoint:** `POST /query`
- **Purpose:** Retrieve evidence, generate an answer only from that evidence,
  and return validated citations.
- **Expected citation unit:** `slide` in this verified example.
- **Expected status:** HTTP `200`.

In Swagger, expand **POST /query**, select **Try it out**, paste the body with
the PPTX upload's ID, and select **Execute**.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/query" `
  -H "Content-Type: application/json" `
  --data-raw '{"question":"Which Map implementations are commonly used?","document_id":"<document_id>","top_k":5}'
```

Request body:

```json
{
  "question": "Which Map implementations are commonly used?",
  "document_id": "<document_id>",
  "top_k": 5
}
```

Compact verified response:

```json
{
  "answer": "According to the provided document, the Map implementations that are commonly used are HashMap and TreeMap.",
  "answerable": true,
  "model": "gemini-3.5-flash-lite",
  "retrieval_strategy": "dense_document_scoped",
  "citations": [
    {
      "filename": "COE313 - Lab 8 - Lecture (Maps & Dictionary) (2).pptx",
      "file_type": "pptx",
      "citation_unit": "slide",
      "unit_number": 4,
      "slide_title": "Classes Implementing Map",
      "matched_content_types": ["native_text"]
    }
  ]
}
```

Verify `answerable`, the grounded answer, generation model, validated citation,
slide number/title, filename, and native content type.

## 4. Ask an unsupported question

- **Endpoint:** `POST /query`
- **Purpose:** Demonstrate that CoursePilot refuses when the selected document
  does not support the question.
- **Expected citation unit:** none because an abstention has no citations.
- **Expected status:** HTTP `200`.

In Swagger, expand **POST /query**, select **Try it out**, use the native
fixture's `document_id`, paste this body, and select **Execute**.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/query" `
  -H "Content-Type: application/json" `
  --data-raw '{"question":"What is the launch date of the Nimbus moon mission?","document_id":"<document_id>","top_k":5}'
```

Request body:

```json
{
  "question": "What is the launch date of the Nimbus moon mission?",
  "document_id": "<document_id>",
  "top_k": 5
}
```

Compact verified refusal:

```json
{
  "answer": "I cannot answer this from the provided course materials.",
  "answerable": false,
  "model": "gemini-3.5-flash-lite",
  "retrieval_strategy": "dense_document_scoped",
  "citations": []
}
```

Verify that `answerable` is `false`, the standard refusal is returned, and no
citation is invented. An unsupported question is a successful API operation,
so its HTTP status remains `200`.

## 5. Ingest and query a DOCX

- **Endpoints:** `POST /ingest`, then `POST /query`
- **Purpose:** Extract native Word headings, paragraphs, and tables and query one
  uploaded document.
- **Expected citation unit:** `section`.
- **Expected statuses:** HTTP `200` for both requests.

The verified synthetic DOCX contained the title “Nimbus Harbor Operations,”
the headings “Battery Dispatch” and “Recovery Procedure,” native paragraphs,
a two-column reserve table, and one decorative image. In Swagger, first run
**POST /ingest** with `course` empty. Copy the ID, then run **POST /query** with
the document-scoped body.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "file=@.\fixtures\CoursePilot_API_DOCX_fixture.docx;type=application/vnd.openxmlformats-officedocument.wordprocessingml.document"
```

Compact verified ingestion response:

```json
{
  "document_id": "<document_id>",
  "filename": "CoursePilot_API_DOCX_fixture.docx",
  "course": null,
  "file_type": "docx",
  "status": "extracted_with_warnings",
  "citation_unit": "section",
  "total_units": 3,
  "total_chunks": 3,
  "indexed_chunks": 3,
  "visual_object_count": 1,
  "office_visual_processing": false,
  "warning": "1 Office visual object(s) were not processed; Office-image Vision is not currently enabled."
}
```

```powershell
curl.exe -X POST "http://127.0.0.1:8000/query" `
  -H "Content-Type: application/json" `
  --data-raw '{"question":"How long does the violet restart sequence take?","document_id":"<document_id>"}'
```

Document-scoped request:

```json
{
  "question": "How long does the violet restart sequence take?",
  "document_id": "<document_id>"
}
```

Compact verified query response:

```json
{
  "answer": "The violet restart sequence takes exactly 14 seconds.",
  "answerable": true,
  "collection_name": "coursepilot_documents_nomic",
  "citations": [
    {
      "filename": "CoursePilot_API_DOCX_fixture.docx",
      "file_type": "docx",
      "citation_unit": "section",
      "unit_number": 3,
      "section_heading": "Recovery Procedure",
      "page_number": null,
      "matched_content_types": ["native_text"]
    }
  ]
}
```

Verify `file_type`, section number/heading, three native chunks, and the
14-second answer. Word text and table cells are extracted natively. Embedded
Office images are counted but are not sent through the PDF Vision pipeline.
`document_id` restricts retrieval to this upload and uses its stored Nomic
collection and model.

## 6. Ingest and query a PPTX

- **Endpoints:** `POST /ingest`, then `POST /query`
- **Purpose:** Extract native slide content from the existing Data Structures
  presentation and query only that upload.
- **Expected citation unit:** `slide`.
- **Expected statuses:** HTTP `200` for both requests.

In Swagger, run **POST /ingest**, leave `course` empty, choose the Data
Structures `.pptx`, and execute. Copy the ID into the **POST /query** body.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "file=@.\data\source_documents\COE313 - Lab 8 - Lecture (Maps & Dictionary) (2).pptx;type=application/vnd.openxmlformats-officedocument.presentationml.presentation"
```

Compact verified ingestion response:

```json
{
  "document_id": "<document_id>",
  "filename": "COE313 - Lab 8 - Lecture (Maps & Dictionary) (2).pptx",
  "course": null,
  "file_type": "pptx",
  "status": "extracted_with_warnings",
  "citation_unit": "slide",
  "total_units": 29,
  "total_chunks": 26,
  "indexed_chunks": 26,
  "visual_object_count": 28,
  "office_visual_processing": false
}
```

```powershell
curl.exe -X POST "http://127.0.0.1:8000/query" `
  -H "Content-Type: application/json" `
  --data-raw '{"question":"Which Map implementations are commonly used?","document_id":"<document_id>"}'
```

Document-scoped request:

```json
{
  "question": "Which Map implementations are commonly used?",
  "document_id": "<document_id>"
}
```

Compact verified query response:

```json
{
  "answer": "According to the provided document, the Map implementations that are commonly used are HashMap and TreeMap.",
  "answerable": true,
  "collection_name": "coursepilot_documents_nomic",
  "citations": [
    {
      "filename": "COE313 - Lab 8 - Lecture (Maps & Dictionary) (2).pptx",
      "file_type": "pptx",
      "citation_unit": "slide",
      "unit_number": 4,
      "slide_title": "Classes Implementing Map",
      "page_number": null,
      "matched_content_types": ["native_text"]
    }
  ]
}
```

Verify that the API accepted the PPTX, produced native chunks, and cited slide
`4` with a valid slide title. The rank-one native slide text lists HashMap and
TreeMap as commonly used. `document_id` selects this upload's stored collection
and embedding model.

## 7. Ingest and query an image-only PDF

- **Endpoints:** `POST /ingest`, then `POST /query`
- **Purpose:** Use selective PDF Vision only when native page extraction has no
  useful text.
- **Expected citation unit:** `page`.
- **Expected statuses:** HTTP `200` for both requests.

This example reuses the saved verified `sv600_c_normal.pdf` fixture and its
cached visual description; it was not sent to Vision again for this
documentation pass. In Swagger, upload the fixture through **POST /ingest**,
copy its ID, and submit the scoped question through **POST /query**.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "file=@.\fixtures\sv600_c_normal.pdf;type=application/pdf"
```

Compact saved ingestion evidence:

```json
{
  "document_id": "<document_id>",
  "filename": "sv600_c_normal.pdf",
  "status": "extracted_with_vision",
  "total_pages": 1,
  "total_characters": 0,
  "vision_page_count": 1,
  "vision_success_count": 1,
  "vision_failure_count": 0,
  "visual_points": 1,
  "indexed_visual_points": 1,
  "has_visual_enrichment": true
}
```

```powershell
curl.exe -X POST "http://127.0.0.1:8000/query" `
  -H "Content-Type: application/json" `
  --data-raw '{"question":"What percentage rated the new product very good?","document_id":"<document_id>","top_k":5}'
```

Compact live query response:

```json
{
  "answer": "According to the satisfaction rating chart for the new product, 47% rated it very good.",
  "answerable": true,
  "citations": [
    {
      "filename": "sv600_c_normal.pdf",
      "file_type": "pdf",
      "citation_unit": "page",
      "unit_number": 1,
      "page_number": 1,
      "matched_content_types": ["visual_description"]
    }
  ]
}
```

Verify zero useful native characters, one successful Vision page, one indexed
visual point, the 47% answer, `visual_description`, and physical page `1`.

## 8. Ingest and retrieve standalone PNG or JPEG content

- **Endpoints:** `POST /ingest`, then `POST /retrieve`
- **Purpose:** Validate a complete standalone image, create one searchable
  Vision description, and cite the image without inventing a PDF page.
- **Expected citation unit:** `image`.
- **Expected statuses:** HTTP `200` for both requests.

PNG uses `image/png`. JPG and JPEG both use `image/jpeg`:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "file=@.\fixtures\diagram.png;type=image/png"

curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "file=@.\fixtures\table.jpg;type=image/jpeg"
```

A compact response shape for either format is:

```json
{
  "document_id": "<document_id>",
  "filename": "diagram.png",
  "file_type": "png",
  "status": "extracted_with_vision",
  "citation_unit": "image",
  "total_units": 1,
  "total_chunks": 0,
  "indexed_chunks": 0,
  "visual_points": 1,
  "indexed_visual_points": 1,
  "vision_status": "vision_succeeded",
  "vision_prompt_version": "standalone-image-vision-v1",
  "searchable": true
}
```

For `.jpg` or `.jpeg`, `file_type` is normalized to `jpeg` while the original
filename is preserved. Copy the returned ID and retrieve:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/retrieve" `
  -H "Content-Type: application/json" `
  --data-raw '{"question":"What relationship is shown in the diagram?","document_id":"<document_id>","top_k":5}'
```

The returned citation metadata is resolved from the stored vector payload:

```json
{
  "results": [
    {
      "filename": "diagram.png",
      "file_type": "png",
      "citation_unit": "image",
      "unit_number": 1,
      "page_number": null,
      "matched_content_types": ["visual_description"]
    }
  ]
}
```

The API rejects mismatched image MIME, signatures, decoded formats, truncated
data, and unsafe dimensions before Vision. A confirmed blank or failed Vision
result creates no vector and reports `searchable=false`. Uploading a
standalone image sends that complete image to Gemini Vision; it does not send
existing PDFs, Office files, or unrelated corpus content.

## 9. Ingest and query Arabic text

- **Endpoints:** `POST /ingest`, then global `POST /query`
- **Purpose:** Demonstrate local language detection, BGE-M3 indexing, global
  multi-backend retrieval, and Arabic grounded generation.
- **Expected citation unit:** `section`.
- **Expected statuses:** HTTP `200` for both requests.

Save the source as UTF-8. In Swagger, upload `arabic_ai_education.txt` through
**POST /ingest** and leave `course` empty. Then run **POST /query** without
`course` or `document_id` so the global common-space reranker is visible.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "file=@.\fixtures\arabic_ai_education.txt;type=text/plain"
```

Compact verified ingestion response:

```json
{
  "document_id": "<document_id>",
  "filename": "arabic_ai_education.txt",
  "course": null,
  "file_type": "txt",
  "status": "extracted",
  "citation_unit": "section",
  "detected_languages": ["ar"],
  "language_profile": {
    "classification": "arabic",
    "confidence": "high"
  },
  "embedding_model": "bge-m3:latest",
  "collection_name": "coursepilot_documents_bge_m3",
  "total_chunks": 2,
  "indexed_chunks": 2
}
```

```powershell
curl.exe -X POST "http://127.0.0.1:8000/query" `
  -H "Content-Type: application/json; charset=utf-8" `
  --data-raw '{"question":"كيف يساعد الذكاء الاصطناعي المعلمين على دعم الطلاب الذين يحتاجون إلى مساعدة إضافية؟","top_k":5}'
```

Compact request:

```json
{
  "question": "كيف يساعد الذكاء الاصطناعي المعلمين على دعم الطلاب الذين يحتاجون إلى مساعدة إضافية؟",
  "top_k": 5
}
```

Compact verified response:

```json
{
  "answer": "يساعد الذكاء الاصطناعي المعلمين على اكتشاف الطلاب الذين يحتاجون إلى دعم إضافي من خلال تحليل الحضور، والواجبات، ونتائج الاختبارات لتنبيه المعلم إلى وجود انخفاض في أداء الطالب. بعد ذلك، يتمكن المعلم من التواصل مع الطالب لمعرفة سبب المشكلة ووضع خطة مناسبة لمساعدته.",
  "answerable": true,
  "retrieval_strategy": "dense_multi_backend_bge_common_rerank",
  "embedding_model": "bge-m3:latest",
  "citations": [
    {
      "filename": "arabic_ai_education.txt",
      "course": null,
      "citation_unit": "section",
      "unit_number": 1,
      "backend_rank": 1,
      "collection_name": "coursepilot_documents_bge_m3",
      "embedding_model": "bge-m3:latest"
    }
  ]
}
```

Verify the Arabic profile, BGE-M3 model and document collection, global
`dense_multi_backend_bge_common_rerank` strategy, rank-one Arabic source,
direct Arabic answer, and valid section citation. Leave `course` empty in
Swagger; omitting it keeps the stored value `null`.

## 10. Delete a document and repeat the deletion

- **Endpoint:** `DELETE /documents/{document_id}`
- **Purpose:** Remove one uploaded document's vectors and safely attributable
  local artifacts without deleting a collection.
- **Expected citation unit:** not applicable.
- **Expected statuses:** HTTP `200`, then HTTP `404`.

In Swagger, expand **DELETE /documents/{document_id}**, select **Try it out**,
paste the exact disposable upload ID (never a path), and execute. Execute the
same ID again to verify the not-found response.

```powershell
curl.exe -X DELETE "http://127.0.0.1:8000/documents/<document_id>"
```

Compact verified first response:

```json
{
  "status": "deleted",
  "document_id": "<document_id>",
  "deleted_points": {
    "coursepilot_documents_nomic": 1
  },
  "deleted_files": [
    "uploads/<document_id>/CoursePilot_Demo_Native_Visual.pdf",
    "chunks/<document_id>.json",
    "extracted/<document_id>.json"
  ],
  "deleted_artifacts": 3
}
```

Repeat the same command. Compact verified second response, HTTP `404`:

```json
{
  "detail": "Document not found"
}
```

Verify the first response's status, exact ID, per-collection vector count, and
artifact count. Verify that the second request is `404`. Delete only disposable
uploads; baseline, evaluation, multilingual, and multimodal corpus documents
must not be used for this example.

## Format limits

PDF citations use physical 1-based pages. TXT and DOCX use logical sections,
PPTX uses 1-based slides, and standalone PNG/JPEG uses image unit 1 with a null
page. DOCX/PPTX text, tables, and supported chart data are native extraction.
Embedded Office images and SmartArt are reported but are not processed by the
PDF Vision path. Selective PDF Vision applies only to flagged PDF pages;
standalone-image Vision sends the complete validated image. WebP, GIF, SVG,
TIFF, BMP, HEIC, and other image formats are not supported.
