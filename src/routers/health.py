import asyncio

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text
from src.db.database import Database
from src.dependencies import DatabaseDep, OllamaDep, OpenSearchDep, SettingsDep
from src.schemas.health import HealthResponse, ServiceStatus
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient

router = APIRouter(tags=["Health"])


@router.get("/ping")
async def ping():
    return {  # fmt: skip
        "status": "OK",
        "message": "Ping-Pong! API Endpoint Detected!",
    }


def _check_database(database: Database) -> ServiceStatus:
    try:
        with database.get_session() as session:
            session.execute(text("SELECT 1"))
        return ServiceStatus(status="healthy", message="Connected")
    except Exception as e:
        return ServiceStatus(status="unhealthy", message=str(e))


def _pulled(model: str, available: list[str]) -> bool:
    """Ollama lists 'nomic-embed-text' as 'nomic-embed-text:latest'."""
    return model in available or f"{model}:latest" in available


async def _check_ollama(ollama: OllamaClient) -> ServiceStatus:
    try:
        models = await ollama.list_models(timeout=5.0)
    except Exception as e:
        return ServiceStatus(status="unhealthy", message=f"Unreachable: {e}")
    missing = [m for m in (ollama.generation_model, ollama.embedding_model) if not _pulled(m, models)]
    if missing:
        return ServiceStatus(status="unhealthy", message=f"Not pulled: {', '.join(missing)}")
    return ServiceStatus(status="healthy", message=f"Models available: {ollama.generation_model}, {ollama.embedding_model}")


def _check_opensearch(opensearch: OpenSearchClient) -> ServiceStatus:
    try:
        status = opensearch.cluster_health(timeout=5.0)
    except Exception as e:
        return ServiceStatus(status="unhealthy", message=f"Unreachable: {e}")
    if status == "red":
        return ServiceStatus(status="unhealthy", message="Cluster status: red")
    return ServiceStatus(status="healthy", message=f"Cluster status: {status}")


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the health and status of the API service including database connectivity.",
    response_description="Service health information",
    tags=["Health"],
)
async def health_check(
    settings: SettingsDep,
    database: DatabaseDep,
    ollama: OllamaDep,
    opensearch: OpenSearchDep,
) -> HealthResponse:
    """
    Comprehensive health check endpoint for monitoring and load balancer probes.

    This endpoint provides information about the service health, version,
    environment, and checks connectivity to dependent services like database.

    Returns:
        HealthResponse: Contains service status, version, environment, and service checks

    Example:
        Response:
        ```
        {
            "status": "ok",
            "version": "0.1.0",
            "environment": "development",
            "service_name": "rag-api",
            "services": {
                "database": {"status": "healthy", "message": "Connected successfully"}
            }
        }
        ```
    """
    db_status, ollama_status, opensearch_status = await asyncio.gather(
        run_in_threadpool(_check_database, database),
        _check_ollama(ollama),
        run_in_threadpool(_check_opensearch, opensearch),
    )
    services = {"database": db_status, "ollama": ollama_status, "opensearch": opensearch_status}
    overall = "ok" if all(s.status == "healthy" for s in services.values()) else "degraded"

    return HealthResponse(
        status=overall,
        version=settings.app_version,
        environment=settings.environment,
        service_name=settings.service_name,
        services=services,
    )
