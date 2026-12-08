from collections.abc import Generator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session
from src.config import Settings, get_settings
from src.db.database import Database
from src.services.answering import AskService
from src.services.embeddings import EmbeddingClient
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient
from src.services.search import SearchService


def get_database(request: Request) -> Database:
    return request.app.state.database


def get_db_session(database: Annotated[Database, Depends(get_database)]) -> Generator[Session, None, None]:
    with database.get_session() as session:
        yield session


def get_ollama(request: Request) -> OllamaClient:
    return request.app.state.ollama


def get_opensearch(request: Request) -> OpenSearchClient:
    return request.app.state.opensearch


def get_embedder(request: Request) -> EmbeddingClient:
    return request.app.state.embedder


SettingsDep = Annotated[Settings, Depends(get_settings)]
DatabaseDep = Annotated[Database, Depends(get_database)]
SessionDep = Annotated[Session, Depends(get_db_session)]
OllamaDep = Annotated[OllamaClient, Depends(get_ollama)]
OpenSearchDep = Annotated[OpenSearchClient, Depends(get_opensearch)]
EmbedderDep = Annotated[EmbeddingClient, Depends(get_embedder)]


def get_search_service(opensearch: OpenSearchDep, embedder: EmbedderDep) -> SearchService:
    return SearchService(opensearch, embedder)


SearchServiceDep = Annotated[SearchService, Depends(get_search_service)]


def get_ask_service(search: SearchServiceDep, ollama: OllamaDep, settings: SettingsDep) -> AskService:
    return AskService(search, ollama, settings)


AskServiceDep = Annotated[AskService, Depends(get_ask_service)]
