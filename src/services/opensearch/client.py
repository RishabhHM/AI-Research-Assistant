import logging

from opensearchpy import OpenSearch
from opensearchpy.exceptions import RequestError
from src.config import Settings
from src.services.opensearch.index import PAPERS_INDEX_BODY, versioned_name

logger = logging.getLogger(__name__)


class OpenSearchClient:
    """
    Talks to OpenSearch. One shared instance per app.
    """

    def __init__(self, settings: Settings):
        self._client = OpenSearch(hosts=[settings.opensearch.host], timeout=settings.opensearch.timeout_seconds)
        self.alias = settings.opensearch.index_alias

    def close(self) -> None:
        self._client.close()

    def cluster_health(self, timeout: float = 5.0) -> str:
        """Return the cluster status: 'green', 'yellow' or 'red'."""
        return self._client.cluster.health(request_timeout=timeout)["status"]

    def ensure_index(self) -> bool:
        """Create the current index version behind the alias, unless the alias already exists. True if created."""
        if self._client.indices.exists_alias(name=self.alias):
            return False
        body = {**PAPERS_INDEX_BODY, "aliases": {self.alias: {}}}  # index and alias appear together, atomically
        try:
            self._client.indices.create(index=versioned_name(self.alias), body=body)
        except RequestError as e:
            # Someone else created it between our check and our create (e.g. two tasks at once): fine, if the alias exists.
            if e.error == "resource_already_exists_exception" and self._client.indices.exists_alias(name=self.alias):
                return False
            raise
        logger.info("Created index %s behind alias %s", versioned_name(self.alias), self.alias)
        return True
