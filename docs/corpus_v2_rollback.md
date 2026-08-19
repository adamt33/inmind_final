# CoursePilot Corpus v2 rollback

Corpus v2 promotion is configuration-driven. The previous embedded Qdrant
store remains unchanged. To restore the previous academic corpus, set these
non-secret values and restart FastAPI:

```dotenv
CORPUS_VERSION=v1
CORPUS_DOCUMENT_COUNT=25
QDRANT_PATH=./data/qdrant
QDRANT_COLLECTION=coursepilot_multicourse_multimodal
MULTIMODAL_COLLECTION=coursepilot_multicourse_multimodal
VISUAL_PARENT_CHILD_ENABLED=true
VISUAL_PARENT_CHILD_COLLECTION=coursepilot_multicourse_visual_parent_child
NOMIC_DOCUMENTS_COLLECTION=coursepilot_documents_nomic
BGE_DOCUMENTS_COLLECTION=coursepilot_documents_bge_m3
ROUTING_REGISTRY_PATH=./data/document_routes.json
EXTRACTED_DIR=./data/extracted
CHUNKS_DIR=./data/chunks
```

No document ingestion is required. Do not change credentials or other
application settings during rollback.
