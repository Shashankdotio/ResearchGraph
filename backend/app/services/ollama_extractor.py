
import httpx

from app.extraction.schemas import EvidenceCandidateResponse


DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"


class OllamaExtractionError(RuntimeError):
    """Raised when local LLM evidence extraction fails."""


EXTRACTION_SYSTEM_PROMPT = """
You are a research evidence extraction assistant.

Extract only facts explicitly supported by the supplied research passage.

Allowed evidence categories:
- method
- dataset
- metric
- result
- limitation
- research_question

Rules:
1. Do not invent facts, results, datasets, or numerical values.
2. Every candidate must have a supporting source_quote.
3. Copy source_quote verbatim from the supplied passage.
4. Keep claims concise, factual, and specific.
5. Put relevant structured details in metadata.
6. Do not infer limitations unless the passage explicitly states them.
7. Do not produce duplicate candidates.
8. If the passage contains no useful evidence, return an empty candidates list.

Return only JSON matching the supplied response schema.
"""


class OllamaEvidenceExtractor:
    """Generate structured evidence candidates using a local Ollama model."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 120.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def extract_candidates(
        self,
        chunk_text: str,
    ) -> EvidenceCandidateResponse:
        """Extract structured evidence candidates from one text chunk."""

        if not chunk_text or not chunk_text.strip():
            raise ValueError("Chunk text cannot be empty.")

        payload = {
            "model": self.model,
            "stream": False,
            "format": EvidenceCandidateResponse.model_json_schema(),
            "messages": [
                {
                    "role": "system",
                    "content": EXTRACTION_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": (
                        "Extract research evidence from this passage:\n\n"
                        f"{chunk_text}"
                    ),
                },
            ],
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
            },
        }

        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
                trust_env=False,
            )
            response.raise_for_status()

            response_data = response.json()
            content = response_data["message"]["content"]

            return EvidenceCandidateResponse.model_validate_json(content)

        except httpx.HTTPError as exc:
            raise OllamaExtractionError(
                f"Could not communicate with Ollama: {exc}"
            ) from exc

        except (KeyError, TypeError, ValueError) as exc:
            raise OllamaExtractionError(
                f"Ollama returned an invalid evidence response: {exc}"
            ) from exc
