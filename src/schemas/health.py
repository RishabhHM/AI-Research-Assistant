from pydantic import BaseModel


class ServiceStatus(BaseModel):
    """
    Individual service status.
    """

    status: str  # "healthy" / "unhealthy"
    message: str


class HealthResponse(BaseModel):
    """
    Health check response model.
    """

    status: str  # "ok" / "degraded"
    version: str
    environment: str
    service_name: str
    services: dict[str, ServiceStatus]
