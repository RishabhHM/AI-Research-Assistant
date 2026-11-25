from src.config import EmbeddingSettings, Settings
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.index import chunks_index_body


def test_chunk_vectors_follow_the_embedding_settings():
    body = chunks_index_body(EmbeddingSettings(model="some-model", dimension=384))
    vector = body["mappings"]["properties"]["embedding"]
    assert vector["dimension"] == 384
    assert vector["method"]["space_type"] == "cosinesimil"
    assert body["settings"]["index.knn"] is True
    assert body["mappings"]["_meta"]["embedding_model"] == "some-model"


def test_ensure_index_creates_the_chunk_index_behind_its_own_alias(mocker):
    client = OpenSearchClient(Settings(_env_file=None))
    low = mocker.patch.object(client, "_client")
    low.indices.exists_alias.return_value = False

    assert client.ensure_index(client.chunks) is True
    created = low.indices.create.call_args.kwargs
    assert created["index"] == "arxiv-chunks-v1"
    assert created["body"]["aliases"] == {"arxiv-chunks": {}}
    assert "embedding" in created["body"]["mappings"]["properties"]
