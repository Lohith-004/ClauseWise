
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

import generator


# ---------------- CLEAN SUMMARY ----------------

def test_clean_summary_removes_escaped_markdown():
    text = r"\*\*Python\*\* and \*FastAPI\*"

    result = generator.clean_summary(text)

    assert result == "**Python** and *FastAPI*"


def test_clean_summary_removes_whitespace():
    result = generator.clean_summary("  Summary text  ")

    assert result == "Summary text"


# ---------------- OLLAMA API ----------------

def test_call_ollama_success(monkeypatch):
    mock_response = Mock()

    mock_response.json.return_value = {
        "response": "  Generated answer  "
    }

    mock_post = Mock(return_value=mock_response)

    monkeypatch.setattr(
        generator.requests,
        "post",
        mock_post
    )

    result = generator.call_ollama("Test prompt")

    assert result == "Generated answer"

    mock_post.assert_called_once_with(
        generator.OLLAMA_URL,
        json={
            "model": generator.MODEL_NAME,
            "prompt": "Test prompt",
            "stream": False
        },
        timeout=180
    )


def test_call_ollama_http_error(monkeypatch):
    mock_response = Mock()

    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError("Server error")
    )

    monkeypatch.setattr(
        generator.requests,
        "post",
        Mock(return_value=mock_response)
    )

    with pytest.raises(requests.exceptions.HTTPError):
        generator.call_ollama("Test prompt")


def test_call_ollama_connection_error(monkeypatch):
    monkeypatch.setattr(
        generator.requests,
        "post",
        Mock(
            side_effect=requests.exceptions.ConnectionError(
                "Ollama is unavailable"
            )
        )
    )

    with pytest.raises(requests.exceptions.ConnectionError):
        generator.call_ollama("Test prompt")


def test_call_ollama_missing_response(monkeypatch):
    mock_response = Mock()

    mock_response.json.return_value = {}

    monkeypatch.setattr(
        generator.requests,
        "post",
        Mock(return_value=mock_response)
    )

    result = generator.call_ollama("Test prompt")

    assert result == ""


# ---------------- QUESTION ANSWERING ----------------

def test_generate_answer_when_no_chunks(monkeypatch):
    monkeypatch.setattr(
        generator,
        "retrieve_relevant_chunks",
        lambda question: []
    )

    answer, sources = generator.generate_answer(
        "What is the notice period?"
    )

    assert "could not find" in answer.lower()
    assert sources == []


def test_generate_answer_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(
        generator,
        "retrieve_relevant_chunks",
        lambda question: [
            {
                "text": "Employees must provide 90 days notice.",
                "metadata": {
                    "source": "policy.pdf",
                    "page": 1
                }
            }
        ]
    )

    monkeypatch.setattr(
        generator,
        "call_ollama",
        lambda prompt: "The notice period is 90 days."
    )

    answer, sources = generator.generate_answer(
        "What is the notice period?"
    )

    assert answer == "The notice period is 90 days."

    assert sources == [
        {
            "source": "policy.pdf",
            "page": 1
        }
    ]


def test_generate_answer_deduplicates_sources(monkeypatch):
    monkeypatch.setattr(
        generator,
        "retrieve_relevant_chunks",
        lambda question: [
            {
                "text": "Notice period is 90 days.",
                "metadata": {"source": "policy.pdf", "page": 1}
            },
            {
                "text": "Resignation goes through HR portal.",
                "metadata": {"source": "policy.pdf", "page": 1}
            }
        ]
    )

    monkeypatch.setattr(
        generator,
        "call_ollama",
        lambda prompt: "90 days."
    )

    answer, sources = generator.generate_answer("Notice period?")

    assert len(sources) == 1
    assert sources[0]["source"] == "policy.pdf"


def test_generate_answer_when_chunks_contain_no_text(monkeypatch):
    monkeypatch.setattr(
        generator,
        "retrieve_relevant_chunks",
        lambda question: [
            {
                "text": "   ",
                "metadata": {
                    "source": "policy.pdf",
                    "page": 1
                }
            }
        ]
    )

    answer, sources = generator.generate_answer("Notice period?")

    assert "could not find" in answer.lower()
    assert sources == []


def test_generate_answer_handles_missing_metadata(monkeypatch):
    monkeypatch.setattr(
        generator,
        "retrieve_relevant_chunks",
        lambda question: [
            {
                "text": "Employees receive paid leaves."
            }
        ]
    )

    monkeypatch.setattr(
        generator,
        "call_ollama",
        lambda prompt: "Employees receive paid leaves."
    )

    answer, sources = generator.generate_answer("Leave policy?")

    assert answer == "Employees receive paid leaves."

    assert sources == [
        {
            "source": "Unknown document",
            "page": "Unknown"
        }
    ]


# ---------------- TEXT SUMMARIZATION ----------------

def test_summarize_text_success(monkeypatch):
    monkeypatch.setattr(
        generator,
        "call_ollama",
        lambda prompt: r"\*\*Important Policy\*\*"
    )

    result = generator.summarize_text(
        "Employees receive 18 paid leaves.",
        "policy.pdf"
    )

    assert result == "**Important Policy**"


def test_summarize_text_includes_document_content(monkeypatch):
    captured = {}

    def mock_call_ollama(prompt):
        captured["prompt"] = prompt
        return "Summary"

    monkeypatch.setattr(
        generator,
        "call_ollama",
        mock_call_ollama
    )

    generator.summarize_text(
        "Employees receive 18 paid leaves.",
        "policy.pdf"
    )

    assert "policy.pdf" in captured["prompt"]
    assert "Employees receive 18 paid leaves." in captured["prompt"]
    assert "Use ONLY facts explicitly present" in captured["prompt"]


# ---------------- DOCUMENT SUMMARIZATION ----------------

def test_summarize_documents_when_empty(monkeypatch):
    monkeypatch.setattr(
        generator,
        "retrieve_all_documents",
        lambda: {}
    )

    result = generator.summarize_documents()

    assert result == {
        "overall_summary": "No documents have been uploaded yet.",
        "document_summaries": {},
        "sources": []
    }


def test_summarize_documents_single_batch(monkeypatch):
    documents = {
        "policy.pdf": [
            {
                "text": "Employees receive 18 paid leaves.",
                "metadata": {"page": 1}
            },
            {
                "text": "Notice period is 90 days.",
                "metadata": {"page": 2}
            }
        ]
    }

    monkeypatch.setattr(
        generator,
        "retrieve_all_documents",
        lambda: documents
    )

    summary_calls = []

    def mock_summarize_text(text, document_name):
        summary_calls.append((text, document_name))
        return "Policy summary"

    monkeypatch.setattr(
        generator,
        "summarize_text",
        mock_summarize_text
    )

    monkeypatch.setattr(
        generator,
        "call_ollama",
        lambda prompt: "Overall summary"
    )

    result = generator.summarize_documents()

    assert len(summary_calls) == 1

    assert result["document_summaries"] == {
        "policy.pdf": "Policy summary"
    }

    assert "Document Overview" in result["overall_summary"]
    assert "policy.pdf" in result["overall_summary"]

    assert result["sources"] == [
        {"source": "policy.pdf", "page": 1},
        {"source": "policy.pdf", "page": 2}
    ]


def test_summarize_documents_multiple_batches(monkeypatch):
    chunks = [
        {
            "text": f"Document chunk {i}",
            "metadata": {"page": i + 1}
        }
        for i in range(6)
    ]

    monkeypatch.setattr(
        generator,
        "retrieve_all_documents",
        lambda: {"large.pdf": chunks}
    )

    summary_calls = []

    def mock_summarize_text(text, document_name):
        summary_calls.append(text)
        return f"Summary {len(summary_calls)}"

    monkeypatch.setattr(
        generator,
        "summarize_text",
        mock_summarize_text
    )

    monkeypatch.setattr(
        generator,
        "call_ollama",
        lambda prompt: "Overall summary"
    )

    result = generator.summarize_documents()

    # Two batches plus one merge summary.
    assert len(summary_calls) == 3

    assert "Document chunk 0" in summary_calls[0]
    assert "Document chunk 4" in summary_calls[0]

    assert "Document chunk 5" in summary_calls[1]

    assert "Summary 1" in summary_calls[2]
    assert "Summary 2" in summary_calls[2]

    assert result["document_summaries"]["large.pdf"] == "Summary 3"

    assert len(result["sources"]) == 6


def test_summarize_documents_multiple_documents(monkeypatch):
    documents = {
        "policy.pdf": [
            {
                "text": "Leave policy information.",
                "metadata": {"page": 1}
            }
        ],
        "resume.pdf": [
            {
                "text": "Candidate information.",
                "metadata": {"page": 2}
            }
        ]
    }

    monkeypatch.setattr(
        generator,
        "retrieve_all_documents",
        lambda: documents
    )

    monkeypatch.setattr(
        generator,
        "summarize_text",
        lambda text, name: f"Summary of {name}"
    )

    monkeypatch.setattr(
        generator,
        "call_ollama",
        lambda prompt: "Combined summary"
    )

    result = generator.summarize_documents()

    assert len(result["document_summaries"]) == 2

    assert "policy.pdf" in result["document_summaries"]
    assert "resume.pdf" in result["document_summaries"]

    assert len(result["sources"]) == 2

    assert "Document Overview" in result["overall_summary"]
    assert "policy.pdf" in result["overall_summary"]
    assert "resume.pdf" in result["overall_summary"]
