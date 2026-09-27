from pydantic import BaseModel
from src.dependencies import DatabaseDep, SessionDep, SettingsDep


class ServiceStatus(BaseModel):
    status: str  # "healthy" / "unhealthy"
    message: str


class HealthResponse(BaseModel):
    status: str  # "ok" / "degraded"
    version: str
    environment: str
    service_name: str
    services: dict[str, ServiceStatus]
