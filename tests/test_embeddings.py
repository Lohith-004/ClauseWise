
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

import embeddings


def test_generate_embeddings_success(monkeypatch):
    expected_embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ]

    mock_response = Mock()
    mock_response.json.return_value = {
        "embeddings": expected_embeddings
    }

    mock_post = Mock(return_value=mock_response)
    monkeypatch.setattr(embeddings.requests, "post", mock_post)

    result = embeddings.generate_embeddings(
        ["First document", "Second document"]
    )

    assert result == expected_embeddings

    mock_post.assert_called_once_with(
        embeddings.OLLAMA_URL,
        json={
            "model": embeddings.EMBEDDING_MODEL,
            "input": ["First document", "Second document"]
        },
        timeout=120
    )


def test_generate_single_embedding(monkeypatch):
    expected_embedding = [0.1, 0.2, 0.3]

    monkeypatch.setattr(
        embeddings,
        "generate_embeddings",
        lambda texts: [expected_embedding]
    )

    result = embeddings.generate_single_embedding("Hello world")

    assert result == expected_embedding


def test_generate_embeddings_http_error(monkeypatch):
    mock_response = Mock()
    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError("Server error")
    )

    monkeypatch.setattr(
        embeddings.requests,
        "post",
        Mock(return_value=mock_response)
    )

    with pytest.raises(requests.exceptions.HTTPError):
        embeddings.generate_embeddings(["Test document"])


def test_generate_embeddings_connection_error(monkeypatch):
    monkeypatch.setattr(
        embeddings.requests,
        "post",
        Mock(
            side_effect=requests.exceptions.ConnectionError(
                "Ollama is not running"
            )
        )
    )

    with pytest.raises(requests.exceptions.ConnectionError):
        embeddings.generate_embeddings(["Test document"])


def test_generate_single_embedding_empty_response(monkeypatch):
    monkeypatch.setattr(
        embeddings,
        "generate_embeddings",
        lambda texts: []
    )

    with pytest.raises(IndexError):
        embeddings.generate_single_embedding("Hello world")
