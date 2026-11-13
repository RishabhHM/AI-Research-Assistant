from datetime import UTC, datetime

import pytest
from src.config import Settings
from src.models.paper import Paper
from src.services.indexing import paper_to_document, rebuild_index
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


def test_failed_rebuild_deletes_new_index_and_leaves_alias_alone(mocker):
    repo = mocker.patch("src.services.indexing.PaperRepository").return_value
    repo.get_papers_page.side_effect = [[make_paper()], []]
    search = mocker.Mock(alias="arxiv-papers")
    search.bulk_index.return_value = (set(), {"2409.00001": "mapper_parsing_exception: bad"})

    with pytest.raises(RuntimeError):
        rebuild_index(mocker.MagicMock(), search, batch_size=500)

    new_index = search.create_index.call_args.args[0]
    search.delete_index.assert_called_once_with(new_index)
    search.point_alias_to.assert_not_called()  # the live index was never touched


def test_rebuild_refuses_to_go_live_when_documents_are_missing(mocker):
    repo = mocker.patch("src.services.indexing.PaperRepository").return_value
    repo.get_papers_page.side_effect = [[make_paper()], []]
    search = mocker.Mock(alias="arxiv-papers")
    search.bulk_index.return_value = ({"2409.00001"}, {})  # "sent fine"...
    search.count.return_value = 0  # ...but nothing landed in the new index

    with pytest.raises(RuntimeError, match="holds 0 documents"):
        rebuild_index(mocker.MagicMock(), search, batch_size=500)

    search.point_alias_to.assert_not_called()
