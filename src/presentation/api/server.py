import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

# Resolves to QuantumBot/frontend/ from server.py's location regardless of CWD
_FRONTEND_DIR = Path(__file__).parent.parent.parent.parent.parent / "frontend"

from src.presentation.api.middleware.cors_middleware import add_cors_middleware
from src.presentation.api.rate_limiter import limiter
from src.presentation.api.routers import chat_router, leads_router, upload_router
from src.presentation.api.routers import subscriptions_router, meetings_router
from src.presentation.api.routers import status_router
from src.infrastructure.observability.app_logger import logger

# Infrastructure imports for DI wiring
from src.infrastructure.llm.openai_llm_service import OpenAILLMService
from src.infrastructure.embeddings.huggingface_embedding_service import HuggingFaceEmbeddingService
from src.infrastructure.reranker.cross_encoder_reranker_service import CrossEncoderRerankerService
from src.infrastructure.vector_store.qdrant_vector_store_service import QdrantVectorStoreService
from src.infrastructure.storage.minio_storage_service import MinioStorageService
from src.infrastructure.repositories.sqlite_lead_repository import SqliteLeadRepository
from src.infrastructure.repositories.sqlite_document_repository import SqliteDocumentRepository
from src.infrastructure.repositories.sqlite_subscription_repository import SqliteSubscriptionRepository
from src.infrastructure.repositories.sqlite_meeting_repository import SqliteMeetingRepository
from src.infrastructure.persistence.redis_checkpointer import create_async_checkpointer
from src.infrastructure.document_loaders.loader_factory import get_loader
from src.infrastructure.document_loaders.web_scraper import WebScraper

from src.application.services.conversation_service import ConversationService
from src.application.services.kb_catalog_service import KbCatalogService
from src.application.services.service_extractor import ServiceExtractor
from src.application.services.validation_service import ValidationService
from src.application.use_cases.collect_lead_use_case import CollectLeadUseCase
from src.application.use_cases.collect_subscription_use_case import CollectSubscriptionUseCase
from src.application.use_cases.collect_meeting_use_case import CollectMeetingUseCase
from src.application.use_cases.ingest_brochures_use_case import IngestBrochuresUseCase
from src.application.use_cases.upload_brochure_use_case import UploadBrochureUseCase
from src.application.use_cases.ingest_url_use_case import IngestUrlUseCase
from src.application.use_cases.chat_use_case import ChatUseCase
from src.application.graph.workflow import build_graph
from src.application.tools.connect_agent_tool import make_connect_agent_tool
from src.application.tools.subscribe_tool import make_subscribe_tool
from src.application.tools.book_meeting_tool import make_book_meeting_tool
from src.application.tools.get_brochure_tool import make_get_brochure_tool

from langchain_openai import ChatOpenAI  # type: ignore
from config.settings import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("QuantumBot starting up...")

    # Instantiate infrastructure
    llm = OpenAILLMService()
    embeddings = HuggingFaceEmbeddingService()
    reranker = CrossEncoderRerankerService()
    vector_store = QdrantVectorStoreService()
    storage = MinioStorageService()
    lead_repo = SqliteLeadRepository()
    doc_repo = SqliteDocumentRepository()
    subscription_repo = SqliteSubscriptionRepository()
    meeting_repo = SqliteMeetingRepository()
    checkpointer = await create_async_checkpointer()
    web_scraper = WebScraper()

    # Instantiate application services
    conversation_svc = ConversationService()
    validation_svc = ValidationService()
    service_extractor = ServiceExtractor(llm)

    # Instantiate use cases
    collect_lead_uc = CollectLeadUseCase(lead_repo, validation_svc)
    collect_subscription_uc = CollectSubscriptionUseCase(validation_svc, subscription_repo)
    collect_meeting_uc = CollectMeetingUseCase(validation_svc, meeting_repo)
    ingest_uc = IngestBrochuresUseCase(storage, embeddings, vector_store, doc_repo)
    _get_loader = lambda filename: get_loader(filename, embed_model=embeddings.model)
    upload_uc = UploadBrochureUseCase(storage, doc_repo, ingest_uc, _get_loader, vector_store, llm)
    ingest_url_uc = IngestUrlUseCase(web_scraper, embeddings, vector_store, doc_repo, service_extractor)

    # Build KB catalog (one SQLite scan; refreshed after every successful ingest)
    catalog_svc = KbCatalogService(doc_repo)
    app.state.kb_catalog = catalog_svc.build()
    app.state.kb_catalog_svc = catalog_svc

    # Instantiate ChatOpenAI for the CTA LLM node (requires tool-calling capability)
    chat_llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        api_key=settings.OPENAI_API_KEY,
        temperature=settings.LLM_TEMPERATURE,
        timeout=30.0,
        streaming=True,
    )

    # Validate embedding dimension at startup (catches model/config mismatch early)
    try:
        test_vec = embeddings.embed("startup validation check")
        assert len(test_vec) == settings.EMBEDDING_VECTOR_SIZE, (
            f"Embedding dimension mismatch: model produces {len(test_vec)} dims, "
            f"but EMBEDDING_VECTOR_SIZE={settings.EMBEDDING_VECTOR_SIZE}. "
            f"Update EMBEDDING_VECTOR_SIZE in .env to match."
        )
        logger.info(f"Embedding dimension validated: {len(test_vec)}")
    except AssertionError as e:
        logger.error(str(e))
        raise

    # Create CTA tools via factory functions (closure injection)
    cta_tools = [
        make_connect_agent_tool(collect_lead_uc, validation_svc),
        make_subscribe_tool(collect_subscription_uc, validation_svc),
        make_book_meeting_tool(collect_meeting_uc, validation_svc),
        make_get_brochure_tool(storage),
    ]

    # Build LangGraph with CTA support
    graph = build_graph(
        llm_service=llm,
        embedding_service=embeddings,
        vector_store=vector_store,
        reranker_service=reranker,
        conversation_service=conversation_svc,
        validation_service=validation_svc,
        collect_lead_use_case=collect_lead_uc,
        checkpointer=checkpointer,
        chat_llm=chat_llm,
        cta_tools=cta_tools,
        ingest_url_use_case=ingest_url_uc,
        get_catalog=lambda: app.state.kb_catalog,
    )
    chat_uc = ChatUseCase(graph=graph, llm_service=llm)

    # Store in app state for router access
    app.state.chat_use_case = chat_uc
    app.state.upload_use_case = upload_uc
    app.state.lead_repository = lead_repo
    app.state.document_repository = doc_repo
    app.state.subscription_repository = subscription_repo
    app.state.meeting_repository = meeting_repo
    app.state.ingest_url_use_case = ingest_url_uc

    # In-memory job store for background upload/ingest tasks
    app.state.job_store = {}

    logger.info("QuantumBot ready.")
    yield
    logger.info("QuantumBot shutting down.")


app = FastAPI(title="QuantumBot API", version="1.0.0", lifespan=lifespan)

# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

add_cors_middleware(app)

app.include_router(chat_router.router)
app.include_router(leads_router.router)
app.include_router(upload_router.router)
app.include_router(subscriptions_router.router)
app.include_router(meetings_router.router)
app.include_router(status_router.router)


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok"}


@app.get("/session", tags=["Session"])
async def get_session():
    """Generate a server-side session ID."""
    return {"session_id": str(uuid.uuid4())}


# ── Frontend static file serving ─────────────────────────────────────────────
# Serves the frontend at the root so the app works under any URL including ngrok.
# /static/* → frontend/static/ (CSS, JS, images)
# /         → frontend/index.html
if _FRONTEND_DIR.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(_FRONTEND_DIR / "static")),
        name="static",
    )

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(str(_FRONTEND_DIR / "index.html"))
else:
    logger.warning(f"Frontend directory not found at {_FRONTEND_DIR} — UI will not be served.")
