import logging
from typing import Any

from opensearchpy import OpenSearch, helpers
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

    def bulk_index(self, documents: list[dict[str, Any]]) -> tuple[set[str], dict[str, str]]:
        """Index documents by arxiv_id (re-indexing overwrites). Returns (indexed ids, {failed id: reason})."""
        actions = ({"_index": self.alias, "_id": doc["arxiv_id"], "_source": doc} for doc in documents)
        # raise_on_error=False: a bad document is reported and the rest still go in. Connection errors still raise.
        _, errors = helpers.bulk(self._client, actions, raise_on_error=False)
        failed: dict[str, str] = {}
        for item in errors:
            info = item.get("index", {})
            error = info.get("error", {})
            failed[str(info.get("_id"))] = f"{error.get('type')}: {error.get('reason')}"
        indexed = {doc["arxiv_id"] for doc in documents} - failed.keys()
        return indexed, failed

    def refresh(self) -> None:
        """Make everything indexed so far searchable now, instead of at the next refresh (every 1 s by default)."""
        self._client.indices.refresh(index=self.alias)
