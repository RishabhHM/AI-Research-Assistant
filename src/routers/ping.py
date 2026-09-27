from fastapi import APIRouter
from sqlalchemy import text
from src.dependencies import DatabaseDep, SettingsDep
from src.schemas.health import HealthResponse, ServiceStatus

router = APIRouter(tags=["Health"])


@router.get("/ping")
async def ping():
    return {  # fmt: skip
        "status": "OK",
        "message": "Ping-Pong! API Endpoint Detected!",
    }


# fmt: skip
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the health and status of the API service including database connectivity.",
    response_description="Service health information",
    tags=["Health"],
)
def health_check(settings: SettingsDep, database: DatabaseDep) -> HealthResponse:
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
    services: dict[str, ServiceStatus] = {}
    overall = "ok"

    try:
        with database.get_session() as session:
            session.execute(text("SELECT 1"))
        services["database"] = ServiceStatus(status="healthy", message="Connected")
    except Exception as e:
        services["database"] = ServiceStatus(status="unhealthy", message=str(e))
        overall = "degraded"

    return HealthResponse(
        status=overall,
        version=settings.app_version,
        environment=settings.environment,
        service_name=settings.service_name,
        services=services,
    )
