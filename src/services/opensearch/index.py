"""The papers index: its mapping and versioned name. A mapping change means a new version (see scripts/reindex.py)."""

from datetime import UTC, datetime
from typing import Any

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


def versioned_name(alias: str, version: int = PAPERS_INDEX_VERSION) -> str:
    return f"{alias}-v{version}"


def new_index_name(alias: str) -> str:
    """A fresh index name for a rebuild: the mapping version plus a timestamp, so the same version can be rebuilt."""
    return f"{versioned_name(alias)}-{datetime.now(UTC):%Y%m%d-%H%M%S}"
