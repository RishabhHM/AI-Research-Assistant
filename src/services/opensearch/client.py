import logging

from opensearchpy import OpenSearch
from src.config import Settings

logger = logging.getLogger(__name__)


class OpenSearchClient:
    """
    Talks to OpenSearch. One shared instance per app.
    """

    def __init__(self, settings: Settings):
        self._client = OpenSearch(hosts=[settings.opensearch.host], timeout=settings.opensearch.timeout_seconds)

    def close(self) -> None:
        self._client.close()

    def cluster_health(self, timeout: float = 5.0) -> str:
        """Return the cluster status: 'green', 'yellow' or 'red'."""
        return self._client.cluster.health(request_timeout=timeout)["status"]
