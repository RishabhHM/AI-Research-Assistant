from pathlib import Path

PAGE = Path("src/static/index.html")


def test_the_page_is_served_at_the_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/api/v1/ask/stream" in response.text  # it uses the streaming endpoint


def test_the_page_never_inserts_text_as_html():
    # Model output, titles and abstracts are untrusted: a title like "<img onerror=...>" would run as script.
    source = PAGE.read_text()
    assert "innerHTML" not in source and "outerHTML" not in source and "insertAdjacentHTML" not in source
