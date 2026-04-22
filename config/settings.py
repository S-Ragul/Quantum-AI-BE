from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # OpenAI
    OPENAI_API_KEY: str
    OPENAI_MODEL: str = "gpt-4o"
    LLM_TEMPERATURE: float = 0.2

    # Qdrant
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION_NAME: str = "brochures"
    SCORE_THRESHOLD: float = 0.40

    # MinIO
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str
    MINIO_SECRET_KEY: str
    MINIO_BUCKET_NAME: str = "brochures"
    MINIO_USE_SSL: bool = False

    # Redis
    REDIS_URL: str = "redis://localhost:6379"
    REDIS_PASSWORD: str = ""
    REDIS_SESSION_TTL: int = 3600

    # SQLite
    DB_PATH: str = "data/leads.db"

    # HuggingFace
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RETRIEVAL_TOP_K: int = 15
    RERANKER_TOP_K: int = 5

    # LangFuse
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    # Logging
    LOG_FILE_PATH: str = "logs/app.log"
    LOG_ROTATION: str = "10 MB"
    LOG_RETENTION: str = "7 days"
    LOG_LEVEL: str = "INFO"

    # Embeddings / Qdrant
    EMBEDDING_VECTOR_SIZE: int = 1024

    # HNSW tuning
    HNSW_M: int = 32              # default=16; higher → better recall, ~2× graph memory
    HNSW_EF_CONSTRUCT: int = 200  # default=100; better recall at index-build time

    # Binary Quantization
    BQ_ALWAYS_RAM: bool = True    # keep quantized vectors in RAM for speed
    BQ_RESCORE: bool = True       # rescore BQ candidates with original float32 vectors
    BQ_OVERSAMPLING: float = 3.0  # fetch 3× more candidates from BQ before rescoring

    # PDF Processing
    PDF_CHUNK_SIZE: int = 1000
    PDF_CHUNK_OVERLAP: int = 100
    PDF_MIN_CHUNK_LENGTH: int = 50
    SEMANTIC_CHUNK_THRESHOLD: float = 0.5

    # MinIO
    MINIO_UPLOAD_PREFIX: str = "uploads"

    # Web Scraping
    WEB_CRAWL_MAX_DEPTH: int = 2
    WEB_CRAWL_MAX_PAGES: int = 20

    # Query Rewriting
    QUERY_REWRITE_ENABLED: bool = True

    # Security
    ADMIN_API_KEY: str
    ALLOWED_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:8000"]
    ENVIRONMENT: str = "production"  # "development" disables SSRF validation for local testing

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
