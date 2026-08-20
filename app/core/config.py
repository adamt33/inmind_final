from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CoursePilot API"
    app_version: str = "0.1.0"
    environment: str = "development"
    langfuse_enabled: bool = False
    langfuse_public_key: SecretStr | None = Field(default=None, repr=False)
    langfuse_secret_key: SecretStr | None = Field(default=None, repr=False)
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_environment: str = "development"
    langfuse_sample_rate: float = 1.0
    langfuse_observe_decorator_io_capture_enabled: Literal[False] = False
    corpus_version: Literal["v1", "v2"] = "v1"
    corpus_document_count: int = 25
    gemini_api_key: SecretStr | None = Field(default=None, repr=False)
    generation_model: str = "gemini-3.5-flash-lite"
    academic_generation_provider: Literal["terra", "gemini"] = "terra"
    openai_academic_model: Literal["gpt-5.6-terra"] = "gpt-5.6-terra"
    openai_academic_reasoning_effort: Literal["high", "medium"] = "high"
    openai_academic_timeout_seconds: float = 60.0
    academic_generation_gemini_fallback_enabled: bool = True
    # Groq remains evaluation-only. OpenAI is shared by the optional exam
    # generator and the validated Terra academic-generation provider boundary.
    groq_api_key: SecretStr | None = Field(default=None, repr=False)
    groq_exam_model: str = "openai/gpt-oss-120b"
    multimodal_academic_enabled: bool = True
    multimodal_manifest_path: str = (
        "./evaluation/results/coursepilot_corpus_v2_manifest.json"
    )
    multimodal_asset_root: str = "."
    multimodal_runtime_cache_dir: str = "./data/multimodal_runtime"
    input_classifier_enabled: bool = False
    input_classifier_timeout_seconds: float = 15.0
    intent_classifier_shadow_enabled: bool = False
    intent_classifier_model_path: str = (
        "./evaluation/models/coursepilot_intent_classifier_v1"
    )
    intent_classifier_metrics_path: str = (
        "./evaluation/results/coursepilot_intent_classifier_evaluation.json"
    )
    intent_classifier_confidence_threshold: float = 0.65
    exam_generator_enabled: bool = False
    # The optional Exam Generator stays disabled by default.  When explicitly
    # enabled, OpenAI is preferred and Gemini remains the rollback provider.
    exam_generator_provider: Literal["gemini", "openai"] = "openai"
    openai_api_key: SecretStr | None = Field(default=None, repr=False)
    openai_exam_model: Literal["gpt-5.6-sol"] = "gpt-5.6-sol"
    openai_exam_reasoning_effort: Literal["high"] = "high"
    openai_exam_timeout_seconds: float = 60.0
    openai_exam_max_retries: int = 1
    vision_model: str = "gemini-3.5-flash-lite"
    vision_cache_dir: str = "./data/vision"
    multi_query_cache_dir: str = "./data/multi_query"
    multimodal_collection: str = "coursepilot_multicourse_multimodal"
    visual_parent_child_enabled: bool = True
    visual_parent_child_collection: str = (
        "coursepilot_multicourse_visual_parent_child"
    )
    visual_parent_child_candidate_pool: int = 200
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "nomic-embed-text:latest"
    nomic_embedding_dimension: int = 768
    bge_embed_model: str = "bge-m3:latest"
    bge_embedding_dimension: int = 1024
    arabic_bge_m3_enabled: bool = True
    arabic_bge_m3_collection: Literal[
        "coursepilot_corpus_v2_arabic_bge_m3"
    ] = "coursepilot_corpus_v2_arabic_bge_m3"
    qdrant_path: str = "./data/qdrant"
    qdrant_url: str | None = None
    qdrant_timeout_seconds: float = 10.0
    qdrant_collection: str = "coursepilot_multicourse_multimodal"
    nomic_documents_collection: str = "coursepilot_documents_nomic"
    bge_documents_collection: str = "coursepilot_documents_bge_m3"
    routing_registry_path: str = "./data/document_routes.json"
    upload_dir: str = "./data/uploads"
    extracted_dir: str = "./data/extracted"
    chunks_dir: str = "./data/chunks"
    mastery_db_path: str = "./data/mastery.sqlite3"
    mongodb_uri: SecretStr | None = Field(default=None, repr=False)
    mongodb_database: str = "coursepilot"
    max_upload_bytes: int = 25 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    max_image_dimension: int = 10_000
    standalone_vision_max_attempts: int = 3
    low_text_threshold: int = 50
    chunk_size: int = 200
    chunk_overlap: int = 40
    embedding_batch_size: int = 32
    retrieval_top_k: int = 5
    multi_query_retrieval_enabled: bool = False
    knowledge_graph_enabled: bool = False
    knowledge_graph_path: str = (
        "./evaluation/results/coursepilot_knowledge_graph_v1.json"
    )
    knowledge_graph_manifest_path: str = (
        "./evaluation/results/coursepilot_knowledge_graph_v1_manifest.json"
    )
    knowledge_graph_chunks_root: str = "./data/corpus_v2_staging/chunks"
    mcp_transport: Literal["stdio", "streamable_http"] = "stdio"
    mcp_http_url: str | None = None
    mcp_http_bearer_token: SecretStr | None = Field(
        default=None,
        repr=False,
    )
    mcp_bearer_token: SecretStr | None = Field(default=None, repr=False)
    tutor_connect_base_url: str = "http://127.0.0.1:8010"
    tutor_connect_timeout_seconds: float = 15.0
    tutor_connect_max_candidates: int = 5
    google_oauth_credentials_path: str = "./data/google/credentials.json"
    google_oauth_token_path: str = "./data/google/token.json"
    google_calendar_id: str = "primary"
    google_gmail_sender: str = ""
    google_workspace_timeout_seconds: float = 20.0

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    @model_validator(mode="after")
    def validate_rag_parameters(self) -> "Settings":
        if not 0.0 <= self.langfuse_sample_rate <= 1.0:
            raise ValueError("langfuse_sample_rate must be between zero and one")
        if not self.langfuse_environment.strip():
            raise ValueError("langfuse_environment must not be blank")
        if self.low_text_threshold <= 0:
            raise ValueError("low_text_threshold must be positive")
        if self.input_classifier_timeout_seconds <= 0:
            raise ValueError("input_classifier_timeout_seconds must be positive")
        if self.openai_exam_timeout_seconds <= 0:
            raise ValueError("openai_exam_timeout_seconds must be positive")
        if self.openai_academic_timeout_seconds <= 0:
            raise ValueError("openai_academic_timeout_seconds must be positive")
        if self.openai_exam_max_retries != 1:
            raise ValueError("openai_exam_max_retries must remain one")
        if not self.intent_classifier_model_path.strip():
            raise ValueError("intent_classifier_model_path must not be blank")
        if not self.intent_classifier_metrics_path.strip():
            raise ValueError("intent_classifier_metrics_path must not be blank")
        if not 0.0 < self.intent_classifier_confidence_threshold < 1.0:
            raise ValueError(
                "intent_classifier_confidence_threshold must be between zero and one"
            )
        if not self.multimodal_manifest_path.strip():
            raise ValueError("multimodal_manifest_path must not be blank")
        if not self.multimodal_asset_root.strip():
            raise ValueError("multimodal_asset_root must not be blank")
        if not self.multimodal_runtime_cache_dir.strip():
            raise ValueError("multimodal_runtime_cache_dir must not be blank")
        if self.max_upload_bytes <= 0:
            raise ValueError("max_upload_bytes must be positive")
        if self.corpus_document_count <= 0:
            raise ValueError("corpus_document_count must be positive")
        if not self.mongodb_database.strip() or any(
            character in self.mongodb_database
            for character in ('/', '\\', '.', ' ', '"', '$')
        ):
            raise ValueError("mongodb_database contains unsupported characters")
        if self.max_image_pixels <= 0:
            raise ValueError("max_image_pixels must be positive")
        if self.max_image_dimension <= 0:
            raise ValueError("max_image_dimension must be positive")
        if self.standalone_vision_max_attempts <= 0:
            raise ValueError("standalone_vision_max_attempts must be positive")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be nonnegative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be positive")
        if self.nomic_embedding_dimension <= 0:
            raise ValueError("nomic_embedding_dimension must be positive")
        if self.bge_embedding_dimension <= 0:
            raise ValueError("bge_embedding_dimension must be positive")
        if self.retrieval_top_k <= 0:
            raise ValueError("retrieval_top_k must be positive")
        if not self.knowledge_graph_path.strip():
            raise ValueError("knowledge_graph_path must not be blank")
        if not self.knowledge_graph_manifest_path.strip():
            raise ValueError("knowledge_graph_manifest_path must not be blank")
        if not self.knowledge_graph_chunks_root.strip():
            raise ValueError("knowledge_graph_chunks_root must not be blank")
        if self.qdrant_timeout_seconds <= 0:
            raise ValueError("qdrant_timeout_seconds must be positive")
        if self.qdrant_url:
            from app.qdrant_connection import validated_qdrant_url

            validated_qdrant_url(self.qdrant_url)
        if self.visual_parent_child_candidate_pool <= 0:
            raise ValueError(
                "visual_parent_child_candidate_pool must be positive"
            )
        if self.tutor_connect_timeout_seconds <= 0:
            raise ValueError("tutor_connect_timeout_seconds must be positive")
        if not 1 <= self.tutor_connect_max_candidates <= 10:
            raise ValueError(
                "tutor_connect_max_candidates must be between 1 and 10"
            )
        if self.google_workspace_timeout_seconds <= 0:
            raise ValueError("google_workspace_timeout_seconds must be positive")
        tutor_url = urlsplit(self.tutor_connect_base_url)
        if (
            tutor_url.scheme not in {"http", "https"}
            or not tutor_url.hostname
            or tutor_url.username is not None
            or tutor_url.password is not None
            or tutor_url.query
            or tutor_url.fragment
        ):
            raise ValueError("tutor_connect_base_url must be a safe HTTP URL")
        if self.mcp_transport == "streamable_http" and not self.mcp_http_url:
            raise ValueError(
                "mcp_http_url is required for streamable_http transport"
            )
        if self.mcp_transport == "streamable_http" and (
            not (
                self.mcp_http_bearer_token is not None
                and self.mcp_http_bearer_token.get_secret_value().strip()
            )
            and not (
                self.mcp_bearer_token is not None
                and self.mcp_bearer_token.get_secret_value().strip()
            )
        ):
            raise ValueError(
                "mcp_http_bearer_token is required for streamable_http"
            )
        return self

    def get_gemini_api_key(self) -> str:
        if self.gemini_api_key is None:
            return ""
        return self.gemini_api_key.get_secret_value()

    def get_langfuse_public_key(self) -> str:
        if self.langfuse_public_key is None:
            return ""
        return self.langfuse_public_key.get_secret_value().strip()

    def get_langfuse_secret_key(self) -> str:
        if self.langfuse_secret_key is None:
            return ""
        return self.langfuse_secret_key.get_secret_value().strip()

    def get_mcp_http_bearer_token(self) -> str:
        """Return the HTTP MCP client token without exposing it in reprs."""

        if self.mcp_http_bearer_token is None:
            return self.get_mcp_server_bearer_token()
        selected = self.mcp_http_bearer_token.get_secret_value()
        return selected if selected.strip() else self.get_mcp_server_bearer_token()

    def get_mcp_server_bearer_token(self) -> str:
        """Return the HTTP MCP server token without exposing it in reprs."""

        if self.mcp_bearer_token is None:
            return ""
        return self.mcp_bearer_token.get_secret_value()

    def get_mongodb_uri(self) -> str:
        """Return the MongoDB URI without including it in settings reprs."""

        if self.mongodb_uri is None:
            return ""
        return self.mongodb_uri.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()
