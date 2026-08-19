from fastapi import FastAPI

from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.ingestion import router as ingestion_router
from app.api.routes.query import router as query_router
from app.api.routes.retrieval import router as retrieval_router
from app.core.config import get_settings

settings = get_settings().model_copy(update={"gemini_api_key": None})

app = FastAPI(title=settings.app_name, version=settings.app_version)
app.include_router(health_router)
app.include_router(ingestion_router)
app.include_router(documents_router)
app.include_router(retrieval_router)
app.include_router(query_router)
