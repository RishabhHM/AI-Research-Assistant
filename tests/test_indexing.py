from datetime import UTC, datetime

from src.config import Settings
from src.models.paper import Paper
from src.services.indexing import paper_to_document
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.index import PAPERS_INDEX_BODY


def make_paper() -> Paper:
    return Paper(
        arxiv_id="2409.00001",
        title="A Paper",
        authors=["Ada Lovelace"],
        abstract="An abstract.",
        categories=["cs.AI"],
        published_date=datetime(2026, 9, 1, tzinfo=UTC),
        pdf_url="https://arxiv.org/pdf/2409.00001v1",
    )


def test_document_has_exactly_the_mapped_fields():
    # The mapping is strict: a field in one but not the other fails at index time, so catch it here.
    assert set(paper_to_document(make_paper())) == set(PAPERS_INDEX_BODY["mappings"]["properties"])


def test_bulk_index_reports_per_document_failures(mocker):
    error_item = {  # the shape OpenSearch really returns for a rejected document
        "index": {
            "_id": "2409.00002",
            "status": 400,
            "error": {"type": "mapper_parsing_exception", "reason": "failed to parse field [published_date]"},
        }
    }
    mocker.patch("src.services.opensearch.client.helpers.bulk", return_value=(1, [error_item]))
    client = OpenSearchClient(Settings(_env_file=None))  # creating the client doesn't connect

    indexed, failed = client.bulk_index([{"arxiv_id": "2409.00001"}, {"arxiv_id": "2409.00002"}])

    assert indexed == {"2409.00001"}
    assert failed == {"2409.00002": "mapper_parsing_exception: failed to parse field [published_date]"}
