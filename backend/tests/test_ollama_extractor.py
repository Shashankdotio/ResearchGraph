
import httpx
import pytest

from app.services.ollama_extractor import (
    OllamaEvidenceExtractor,
    OllamaExtractionError,
)


def mock_ollama_response(content):
    return {
        "message": {
            "content": content,
        }
    }


def make_http_response(content, status_code=200):
    """Create a mock HTTP response associated with a request."""
    request = httpx.Request(
        "POST",
        "http://localhost:11434/api/chat",
    )

    return httpx.Response(
        status_code,
        json=mock_ollama_response(content),
        request=request,
    )


def test_extract_valid_candidates(monkeypatch):
    def mock_post(*args, **kwargs):
        return make_http_response(
            """
            {
                "candidates": [
                    {
                        "category": "metric",
                        "claim": "The model achieved an F1-score of 92.96.",
                        "source_quote": "The model achieved an F1-score of 92.96.",
                        "metadata": {
                            "metric_name": "F1-score",
                            "value": 92.96
                        }
                    }
                ]
            }
            """
        )

    monkeypatch.setattr("httpx.post", mock_post)

    extractor = OllamaEvidenceExtractor()
    result = extractor.extract_candidates(
        "The model achieved an F1-score of 92.96."
    )

    assert len(result.candidates) == 1
    assert result.candidates[0].category == "metric"
    assert result.candidates[0].metadata["value"] == 92.96


def test_empty_candidates_response(monkeypatch):
    def mock_post(*args, **kwargs):
        return make_http_response('{"candidates": []}')

    monkeypatch.setattr("httpx.post", mock_post)

    extractor = OllamaEvidenceExtractor()
    result = extractor.extract_candidates("A general introduction.")

    assert result.candidates == []


def test_invalid_json_response(monkeypatch):
    def mock_post(*args, **kwargs):
        return make_http_response("This is not valid JSON")

    monkeypatch.setattr("httpx.post", mock_post)

    extractor = OllamaEvidenceExtractor()

    with pytest.raises(OllamaExtractionError):
        extractor.extract_candidates("A research passage.")


def test_ollama_connection_error(monkeypatch):
    def mock_post(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr("httpx.post", mock_post)

    extractor = OllamaEvidenceExtractor()

    with pytest.raises(OllamaExtractionError):
        extractor.extract_candidates("A research passage.")


def test_empty_chunk_is_rejected():
    extractor = OllamaEvidenceExtractor()

    with pytest.raises(ValueError, match="cannot be empty"):
        extractor.extract_candidates("   ")
