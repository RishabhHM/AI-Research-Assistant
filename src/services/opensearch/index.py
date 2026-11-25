"""Index definitions: alias, mapping version and body per index. A mapping change means a new version (see scripts/reindex.py)."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from src.config import EmbeddingSettings


@dataclass(frozen=True)
class IndexSpec:
    """One logical index: the alias the app uses, its mapping version, and the body to create it with."""

    alias: str
    version: int
    body: dict[str, Any]

    @property
    def versioned_name(self) -> str:
        return f"{self.alias}-v{self.version}"

    def new_index_name(self) -> str:
        """A fresh index name for a rebuild: the mapping version plus a timestamp, so the same version can be rebuilt."""
        return f"{self.versioned_name}-{datetime.now(UTC):%Y%m%d-%H%M%S}"


PAPERS_INDEX_VERSION = 1

PAPERS_INDEX_BODY: dict[str, Any] = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,  # single node: a replica could never be placed and the index would stay yellow
    },
    "mappings": {
        "dynamic": "strict",  # an unknown field is an error, not a silently guessed type
        "properties": {
            "arxiv_id": {"type": "keyword"},
            "title": {"type": "text", "analyzer": "english"},
            "abstract": {"type": "text", "analyzer": "english"},
            "authors": {"type": "text", "analyzer": "standard"},  # names must not be stemmed: Williams != William
            "categories": {"type": "keyword"},
            "published_date": {"type": "date"},
            "pdf_url": {"type": "keyword", "index": False},  # returned in results, never searched
        },
    },
}


CHUNKS_INDEX_VERSION = 1


def chunks_index_body(embedding: EmbeddingSettings) -> dict[str, Any]:
    """The chunk index: chunk text plus its paper's fields (so filters apply inside a vector search) and the vector."""
    return {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "index.knn": True,  # without it, knn_vector fields can't be searched
        },
        "mappings": {
            "dynamic": "strict",
            "_meta": {"embedding_model": embedding.model},  # vectors from different models can't be compared
            "properties": {
                "chunk_id": {"type": "keyword"},
                "arxiv_id": {"type": "keyword"},
                "chunk_index": {"type": "integer"},
                "section": {"type": "text", "analyzer": "english"},
                "text": {"type": "text", "analyzer": "english"},
                "title": {"type": "text", "analyzer": "english"},
                "authors": {"type": "text", "analyzer": "standard"},
                "categories": {"type": "keyword"},
                "published_date": {"type": "date"},
                "pdf_url": {"type": "keyword", "index": False},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": embedding.dimension,
                    "method": {
                        "name": "hnsw",
                        "engine": "lucene",  # filters during the graph search; nmslib is deprecated, faiss is for millions
                        "space_type": "cosinesimil",
                        "parameters": {"m": 16, "ef_construction": 100},
                    },
                },
            },
        },
    }
