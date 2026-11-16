import logging
from typing import Any

from opensearchpy import OpenSearch, helpers
from opensearchpy.exceptions import RequestError
from src.config import Settings
from src.schemas.search import SearchQuery, SearchResults
from src.services.opensearch.index import PAPERS_INDEX_BODY, versioned_name
from src.services.opensearch.query import build_search_body, parse_search_response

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

    def bulk_index(self, documents: list[dict[str, Any]], index: str | None = None) -> tuple[set[str], dict[str, str]]:
        """
        Index documents by arxiv_id (re-indexing overwrites). Returns (indexed ids, {failed id: reason}).

        Writes through the alias unless `index` names a specific index (a rebuild fills its new index directly).
        """
        actions = ({"_index": index or self.alias, "_id": doc["arxiv_id"], "_source": doc} for doc in documents)
        # raise_on_error=False: a bad document is reported and the rest still go in. Connection errors still raise.
        _, errors = helpers.bulk(self._client, actions, raise_on_error=False)
        failed: dict[str, str] = {}
        for item in errors:
            info = item.get("index", {})
            error = info.get("error", {})
            failed[str(info.get("_id"))] = f"{error.get('type')}: {error.get('reason')}"
        indexed = {doc["arxiv_id"] for doc in documents} - failed.keys()
        return indexed, failed

    def refresh(self, index: str | None = None) -> None:
        """Make everything indexed so far searchable now, instead of at the next refresh (every 1 s by default)."""
        self._client.indices.refresh(index=index or self.alias)

    def create_index(self, name: str) -> None:
        """Create an index with the current mapping and no alias (a rebuild points the alias at it when it is full)."""
        self._client.indices.create(index=name, body=PAPERS_INDEX_BODY)

    def delete_index(self, name: str) -> None:
        self._client.indices.delete(index=name)

    def point_alias_to(self, index: str) -> list[str]:
        """Move the alias to `index` in one atomic call. Returns the indices it pointed to before."""
        old = list(self._client.indices.get_alias(name=self.alias)) if self._client.indices.exists_alias(name=self.alias) else []
        actions = [{"remove": {"index": name, "alias": self.alias}} for name in old]
        actions.append({"add": {"index": index, "alias": self.alias}})
        self._client.indices.update_aliases(body={"actions": actions})  # readers see the old index or the new one, never neither
        return old

    def count(self, index: str | None = None) -> int:
        return self._client.count(index=index or self.alias)["count"]

    def search(self, query: SearchQuery) -> SearchResults:
        """Search through the alias. Raises if OpenSearch is unreachable or the index doesn't exist yet."""
        return parse_search_response(self._client.search(index=self.alias, body=build_search_body(query)))
