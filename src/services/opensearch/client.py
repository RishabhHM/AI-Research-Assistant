import logging
from typing import Any

from opensearchpy import OpenSearch, helpers
from opensearchpy.exceptions import RequestError
from src.config import Settings
from src.schemas.search import ChunkHit, SearchQuery, SearchResults
from src.services.opensearch.index import (
    CHUNKS_INDEX_VERSION,
    PAPERS_INDEX_BODY,
    PAPERS_INDEX_VERSION,
    IndexSpec,
    chunks_index_body,
)
from src.services.opensearch.query import (
    RESULT_FIELDS,
    build_search_body,
    build_vector_body,
    parse_search_response,
    parse_vector_response,
)

logger = logging.getLogger(__name__)


class OpenSearchClient:
    """
    Talks to OpenSearch. One shared instance per app.
    """

    def __init__(self, settings: Settings):
        self._client = OpenSearch(hosts=[settings.opensearch.host], timeout=settings.opensearch.timeout_seconds)
        self.papers = IndexSpec(settings.opensearch.index_alias, PAPERS_INDEX_VERSION, PAPERS_INDEX_BODY)
        self.chunks = IndexSpec(settings.opensearch.chunks_alias, CHUNKS_INDEX_VERSION, chunks_index_body(settings.embedding))

    def close(self) -> None:
        self._client.close()

    def cluster_health(self, timeout: float = 5.0) -> str:
        """Return the cluster status: 'green', 'yellow' or 'red'."""
        return self._client.cluster.health(request_timeout=timeout)["status"]

    def ensure_index(self, spec: IndexSpec | None = None) -> bool:
        """Create the current version of an index (papers by default) behind its alias, unless the alias exists. True if created."""
        spec = spec or self.papers
        if self._client.indices.exists_alias(name=spec.alias):
            return False
        body = {**spec.body, "aliases": {spec.alias: {}}}  # index and alias appear together, atomically
        try:
            self._client.indices.create(index=spec.versioned_name, body=body)
        except RequestError as e:
            # Someone else created it between our check and our create (e.g. two tasks at once): fine, if the alias exists.
            if e.error == "resource_already_exists_exception" and self._client.indices.exists_alias(name=spec.alias):
                return False
            raise
        logger.info("Created index %s behind alias %s", spec.versioned_name, spec.alias)
        return True

    def bulk_index(
        self, documents: list[dict[str, Any]], index: str | None = None, id_field: str = "arxiv_id"
    ) -> tuple[set[str], dict[str, str]]:
        """
        Index documents by their `id_field` (re-indexing overwrites). Returns (indexed ids, {failed id: reason}).

        Writes through the papers alias unless `index` names another alias or index (a rebuild fills its new index directly).
        """
        actions = ({"_index": index or self.papers.alias, "_id": doc[id_field], "_source": doc} for doc in documents)
        # raise_on_error=False: a bad document is reported and the rest still go in. Connection errors still raise.
        _, errors = helpers.bulk(self._client, actions, raise_on_error=False)
        failed: dict[str, str] = {}
        for item in errors:
            info = item.get("index", {})
            error = info.get("error", {})
            failed[str(info.get("_id"))] = f"{error.get('type')}: {error.get('reason')}"
        indexed = {doc[id_field] for doc in documents} - failed.keys()
        return indexed, failed

    def delete_stale_chunks(self, chunk_counts: dict[str, int], index: str | None = None) -> int:
        """
        Delete chunks left from a paper's previous version: those at or past its new chunk count. Returns how many.

        New chunks overwrite old ones with the same id, so only the tail of a paper that now has fewer chunks remains.
        """
        if not chunk_counts:
            return 0
        stale = [
            {"bool": {"filter": [{"term": {"arxiv_id": arxiv_id}}, {"range": {"chunk_index": {"gte": count}}}]}}
            for arxiv_id, count in chunk_counts.items()
        ]
        body = {"query": {"bool": {"should": stale, "minimum_should_match": 1}}}
        response = self._client.delete_by_query(index=index or self.chunks.alias, body=body, conflicts="proceed")
        return response["deleted"]

    def refresh(self, index: str | None = None) -> None:
        """Make everything indexed so far searchable now, instead of at the next refresh (every 1 s by default)."""
        self._client.indices.refresh(index=index or self.papers.alias)

    def create_index(self, name: str, spec: IndexSpec | None = None) -> None:
        """Create an index with the current mapping and no alias (a rebuild points the alias at it when it is full)."""
        self._client.indices.create(index=name, body=(spec or self.papers).body)

    def delete_index(self, name: str) -> None:
        self._client.indices.delete(index=name)

    def point_alias_to(self, index: str, spec: IndexSpec | None = None) -> list[str]:
        """Move the alias to `index` in one atomic call. Returns the indices it pointed to before."""
        alias = (spec or self.papers).alias
        old = list(self._client.indices.get_alias(name=alias)) if self._client.indices.exists_alias(name=alias) else []
        actions = [{"remove": {"index": name, "alias": alias}} for name in old]
        actions.append({"add": {"index": index, "alias": alias}})
        self._client.indices.update_aliases(body={"actions": actions})  # readers see the old index or the new one, never neither
        return old

    def count(self, index: str | None = None) -> int:
        return self._client.count(index=index or self.papers.alias)["count"]

    def search(self, query: SearchQuery) -> SearchResults:
        """Search through the alias. Raises if OpenSearch is unreachable or the index doesn't exist yet."""
        return parse_search_response(self._client.search(index=self.papers.alias, body=build_search_body(query)))

    def vector_search(self, vector: list[float], query: SearchQuery, papers: int) -> list[ChunkHit]:
        """Each matching paper's best chunk, nearest first, through the chunks alias."""
        body = build_vector_body(vector, query, papers)
        return parse_vector_response(self._client.search(index=self.chunks.alias, body=body))

    def get_papers(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """Paper fields by arxiv_id from the papers alias (ids not found are left out)."""
        docs = self._client.mget(index=self.papers.alias, body={"ids": ids}, _source=RESULT_FIELDS)["docs"]
        return {doc["_id"]: doc["_source"] for doc in docs if doc.get("found")}
