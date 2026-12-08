from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DefaultSettings(BaseSettings):
    # fmt: skip
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        frozen=True,
        env_nested_delimiter="__",
    )


class ArxivSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_url: str = "https://export.arxiv.org/api/query"
    search_category: str = "cs.AI"
    max_results: int = Field(default=100, ge=1, le=2000, description="Papers per API request")
    rate_limit_delay: float = Field(default=3.0, ge=3.0, description="Seconds between arXiv requests (arXiv terms)")
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    lookback_days: int = Field(default=5, ge=1, le=30, description="Each run re-fetches this many days (late announcements)")


class PdfSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    cache_dir: Path = Path("data/pdfs")
    max_size_mb: int = Field(default=20, ge=1, description="Larger PDFs are rejected before download/parsing")
    max_pages: int = Field(default=30, ge=1, description="Parse only the first N pages; appendices are dropped")
    do_ocr: bool = False  # arXiv PDFs have a text layer; OCR is very slow
    do_table_structure: bool = True
    artifacts_path: Path | None = None  # Docling's model folder; None = download on first use (fine locally)
    max_attempts: int = Field(default=3, ge=1, description="Give up on a PDF after this many failed attempts")
    batch_size: int = Field(default=25, ge=1, description="PDFs parsed per scheduled run (~30-45 s each)")
    cache_retention_days: int = Field(default=14, ge=1, description="Delete cached PDFs older than this")


class ChunkSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_words: int = Field(default=400, ge=50, description="Words per chunk when a long section is split")
    overlap_words: int = Field(default=50, ge=0, description="Words shared by consecutive chunks of a split section")
    min_words: int = Field(default=80, ge=1, description="Smaller sections are merged into the next one")

    @model_validator(mode="after")
    def overlap_below_target(self) -> Self:
        if self.overlap_words >= self.target_words:
            raise ValueError("overlap_words must be smaller than target_words")
        return self


class EmbeddingSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str = "nomic-embed-text"
    dimension: int = Field(default=768, ge=1, description="Must match the model and the index mapping")
    document_prefix: str = "search_document: "  # nomic-embed-text is trained with these task prefixes
    query_prefix: str = "search_query: "
    batch_size: int = Field(default=32, ge=1, le=256, description="Texts per request to Ollama")
    timeout_seconds: float = Field(default=120.0, gt=0)
    # Must exceed the slowest cold load (9.7 s, the first after Ollama starts): Ollama abandons a load when the client
    # gives up, so a shorter timeout would fail on every attempt.
    query_timeout_seconds: float = Field(default=30.0, gt=0, description="Per search query: an API request must not hang")
    keep_alive: str = "24h"  # the model is small (335 MB); without this Ollama unloads it after 5 idle minutes


class GenerationSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str = "llama3.2:3b"  # Stage 5 Step 1: 1B refused and hedged; 3B answers in ~1-3 s on the GPU
    num_ctx: int = Field(default=8192, ge=2048, description="Always sent: Ollama silently cuts longer prompts (default 2,048)")
    num_predict: int = Field(default=300, ge=1, description="Cap on answer tokens")
    temperature: float = Field(default=0.1, ge=0, le=2)
    timeout_seconds: float = Field(default=60.0, gt=0)
    keep_alive: str = "30m"  # how long Ollama keeps the model loaded: a cold load costs ~3.5 s, warm ~0.07 s


class AskSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    passages: int = Field(default=5, ge=1, le=10, description="Papers retrieved per question, one passage each")
    prompt_margin_tokens: int = Field(default=200, ge=0, description="Kept free below num_ctx - num_predict")


class OpenSearchSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    host: str = "http://localhost:9200"
    index_alias: str = Field(default="arxiv-papers", description="Stable name the app reads and writes through")
    chunks_alias: str = Field(default="arxiv-chunks", description="Stable name for the chunk (vector) index")
    timeout_seconds: float = Field(default=30.0, gt=0)
    bulk_batch_size: int = Field(
        default=50, ge=1, le=5000, description="Papers per indexing batch: chunked, embedded, then sent to both indices"
    )


class Settings(DefaultSettings):
    """
    Defining Application Settings
    """

    app_version: str = "0.1.0"
    debug: bool = True
    environment: str = "development"
    service_name: str = "rag-api"

    # PostgreSQL configuration
    postgres_database_url: str = "postgresql://rag_user:rag_password@localhost:5432/rag_db"
    postgres_echo_sql: bool = Field(default=False, description="Enable SQL query logging")
    postgres_pool_size: int = Field(default=20, description="Database connection pool size")
    postgres_max_overflow: int = Field(default=0, description="Maximum pool overflow")

    # OpenSearch (search index)
    opensearch: OpenSearchSettings = Field(default_factory=OpenSearchSettings)

    # Ollama (serves both the LLM and the embedding model)
    ollama_host: str = "http://localhost:11434"

    # arXiv API
    arxiv: ArxivSettings = Field(default_factory=ArxivSettings)

    # PDF download and cache
    pdf: PdfSettings = Field(default_factory=PdfSettings)

    # Splitting papers into chunks for search
    chunk: ChunkSettings = Field(default_factory=ChunkSettings)

    # Embeddings (served by the same Ollama as the LLM)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)

    # Answer generation (the LLM)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)

    # Question answering (/ask)
    ask: AskSettings = Field(default_factory=AskSettings)


@lru_cache
def get_settings() -> Settings:
    """
    Get Application Settings from config.py
    """
    return Settings()
