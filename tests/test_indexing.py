from datetime import UTC, datetime

import pytest
from src.config import ChunkSettings, EmbeddingSettings, Settings
from src.models.paper import Paper
from src.services.chunking import Chunk
from src.services.embeddings import EmbeddingError, EmbeddingUnavailable
from src.services.indexing import PaperIndexer, chunk_to_document, paper_to_document, rebuild_index
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.index import PAPERS_INDEX_BODY, chunks_index_body


def make_paper(arxiv_id: str = "2409.00001", abstract: str = "An abstract.") -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        title="A Paper",
        authors=["Ada Lovelace"],
        abstract=abstract,
        categories=["cs.AI"],
        published_date=datetime(2026, 9, 1, tzinfo=UTC),
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v1",
    )


def test_document_has_exactly_the_mapped_fields():
    # The mapping is strict: a field in one but not the other fails at index time, so catch it here.
    assert set(paper_to_document(make_paper())) == set(PAPERS_INDEX_BODY["mappings"]["properties"])


def test_chunk_document_has_exactly_the_mapped_fields():
    document = chunk_to_document(make_paper(), Chunk(index=0, section="Abstract", text="An abstract.", word_count=2), [0.0])
    assert set(document) == set(chunks_index_body(EmbeddingSettings())["mappings"]["properties"])
    assert document["chunk_id"] == "2409.00001-0"


def fake_embedder(mocker, reject: str | None = None):
    """Rejects any request containing `reject`, like Ollama rejecting a chunk too long for the model."""

    def embed(texts):
        if reject and any(reject in text for text in texts):
            raise EmbeddingError("Ollama rejected the request (400): input length exceeds maximum context length")
        return [[0.0] * 768 for _ in texts]

    return mocker.Mock(embed_documents=mocker.Mock(side_effect=embed))


def fake_search(mocker):
    search = mocker.Mock()
    search.bulk_index.side_effect = lambda docs, index=None, id_field="arxiv_id": ({d[id_field] for d in docs}, {})
    return search


def test_a_rejected_paper_fails_alone(mocker):
    search = fake_search(mocker)
    indexer = PaperIndexer(search, fake_embedder(mocker, reject="TOO LONG"), ChunkSettings())
    papers = [make_paper("2409.00001"), make_paper("2409.00002", abstract="TOO LONG")]

    indexed, failed, chunks = indexer.write(papers)

    assert indexed == {"2409.00001"}
    assert set(failed) == {"2409.00002"} and failed["2409.00002"].startswith("embedding:")
    assert chunks == 1
    search.delete_stale_chunks.assert_called_once_with({"2409.00001": 1}, index=None)


def test_unreachable_ollama_stops_the_run(mocker):
    embedder = mocker.Mock(embed_documents=mocker.Mock(side_effect=EmbeddingUnavailable("Ollama unreachable")))
    indexer = PaperIndexer(fake_search(mocker), embedder, ChunkSettings())

    with pytest.raises(EmbeddingUnavailable):
        indexer.write([make_paper("2409.00001"), make_paper("2409.00002")])
    assert embedder.embed_documents.call_count == 1  # no paper-by-paper retries waiting out timeouts


def test_a_failed_chunk_fails_its_paper(mocker):
    search = fake_search(mocker)
    search.bulk_index.side_effect = lambda docs, index=None, id_field="arxiv_id": (
        ({d[id_field] for d in docs}, {})
        if id_field == "arxiv_id"
        else (set(), {"2409.00001-0": "mapper_parsing_exception: bad"})
    )
    indexer = PaperIndexer(search, fake_embedder(mocker), ChunkSettings())

    indexed, failed, _ = indexer.write([make_paper()])

    assert indexed == set()
    assert failed == {"2409.00001": "chunk 2409.00001-0: mapper_parsing_exception: bad"}


def test_stale_chunks_are_those_past_each_papers_new_count(mocker):
    client = OpenSearchClient(Settings(_env_file=None))
    low = mocker.patch.object(client, "_client")
    low.delete_by_query.return_value = {"deleted": 4}

    assert client.delete_stale_chunks({"2409.00001": 15}) == 4
    call = low.delete_by_query.call_args.kwargs
    assert call["index"] == "arxiv-chunks"
    [clause] = call["body"]["query"]["bool"]["should"]
    assert clause["bool"]["filter"] == [{"term": {"arxiv_id": "2409.00001"}}, {"range": {"chunk_index": {"gte": 15}}}]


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


def rebuild_mocks(mocker, write_result):
    repo = mocker.patch("src.services.indexing.PaperRepository").return_value
    repo.get_papers_page.side_effect = [[make_paper()], []]
    indexer = mocker.Mock()
    indexer.write.return_value = write_result
    return indexer, indexer.search


def test_failed_rebuild_deletes_new_indices_and_leaves_aliases_alone(mocker):
    indexer, search = rebuild_mocks(mocker, (set(), {"2409.00001": "mapper_parsing_exception: bad"}, 0))

    with pytest.raises(RuntimeError):
        rebuild_index(mocker.MagicMock(), indexer, batch_size=50)

    created = [call.args[0] for call in search.create_index.call_args_list]
    assert len(created) == 2
    assert [call.args[0] for call in search.delete_index.call_args_list] == created
    search.point_alias_to.assert_not_called()  # the live indices were never touched


def test_rebuild_refuses_to_go_live_when_documents_are_missing(mocker):
    indexer, search = rebuild_mocks(mocker, ({"2409.00001"}, {}, 1))  # "sent fine"...
    search.count.return_value = 0  # ...but nothing landed in the new index

    with pytest.raises(RuntimeError, match="holds 0 documents"):
        rebuild_index(mocker.MagicMock(), indexer, batch_size=50)

    search.point_alias_to.assert_not_called()
