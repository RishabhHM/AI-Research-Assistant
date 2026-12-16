import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from src.config import get_settings
from src.db.database import Database
from src.models import create_tables
from src.routers import ask, health, papers, search
from src.services.embeddings import EmbeddingClient
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: runs once, before the first request
    settings = get_settings()
    app.state.settings = settings
    logger.info("Starting %s v%s (%s)", settings.service_name, settings.app_version, settings.environment)

    database = Database(settings)
    database.startup()
    assert database.engine is not None
    create_tables(database.engine)
    app.state.database = database

    # Connecting services for the APP lifespan
    app.state.ollama = OllamaClient(settings)
    app.state.opensearch = OpenSearchClient(settings)
    app.state.embedder = EmbeddingClient(settings.ollama_host, settings.embedding)  # sync: search runs in a worker thread

    yield  # the app serves requests here

    # Shutdown: runs once, when the server stops
    await app.state.ollama.close()
    app.state.embedder.close()
    database.teardown()
    logger.info("Shutdown complete")


settings = get_settings()

app = FastAPI(
    title="AI Research Assistant API",
    version=settings.app_version,
    lifespan=lifespan,
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(papers.router, prefix="/api/v1")
app.include_router(search.router, prefix="/api/v1")
app.include_router(ask.router, prefix="/api/v1")

STATIC = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    """The minimal question-answering page (it calls /api/v1/ask/stream)."""
    return FileResponse(STATIC / "index.html")
