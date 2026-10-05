"""Shared configuration and Ollama client for Manor RAG."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
TABLE_NAME = "records"

# Load config/.env relative to the repo, not the current working directory.
# Real environment variables take precedence over values in the file.
load_dotenv(REPO_ROOT / "config" / ".env")


class ConfigError(RuntimeError):
    """Raised when configuration is missing or invalid."""


class OllamaError(RuntimeError):
    """Raised when the Ollama server cannot be reached or returns an error."""


def _env_path(name: str, default: str) -> Path:
    """Read a path from the environment; relative paths resolve against the repo root."""
    path = Path(os.getenv(name) or default).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{name} must be positive, got {value}")
    return value


def base_url(url: str) -> str:
    """Normalise an Ollama URL to its base (scheme://host:port).

    Accepts either a base URL (``http://localhost:11434``) or a full endpoint
    URL such as ``http://localhost:11434/api/embeddings`` so that older
    ``.env`` files keep working.
    """
    url = url.strip().rstrip("/")
    return re.sub(r"/api(/.*)?$", "", url)


@dataclass(frozen=True)
class Settings:
    lance_db_path: Path
    docs_dir: Path
    embed_url: str
    generate_url: str
    embed_model: str
    generate_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    request_timeout: int
    generate_timeout: int

    @classmethod
    def from_env(cls) -> "Settings":
        settings = cls(
            lance_db_path=_env_path("LANCE_DB_PATH", "./data/manor_brain.lance"),
            docs_dir=_env_path("DOCS_DIR", "./data/manuals"),
            embed_url=base_url(os.getenv("OLLAMA_EMBED_URL") or "http://localhost:11434"),
            generate_url=base_url(os.getenv("OLLAMA_GENERATE_URL") or "http://localhost:11434"),
            embed_model=os.getenv("EMBED_MODEL") or "all-minilm",
            generate_model=os.getenv("GENERATE_MODEL") or "phi4-mini",
            chunk_size=_env_int("CHUNK_SIZE", 100),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 20) if os.getenv("CHUNK_OVERLAP") != "0" else 0,
            top_k=_env_int("TOP_K", 3),
            request_timeout=_env_int("REQUEST_TIMEOUT", 60),
            generate_timeout=_env_int("GENERATE_TIMEOUT", 300),
        )
        if settings.chunk_overlap >= settings.chunk_size:
            raise ConfigError(
                f"CHUNK_OVERLAP ({settings.chunk_overlap}) must be smaller than "
                f"CHUNK_SIZE ({settings.chunk_size})"
            )
        return settings


def _post(url: str, payload: dict, timeout: int, retries: int = 3) -> dict:
    """POST JSON to Ollama, retrying transient failures and surfacing real errors."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
        except requests.ConnectionError as exc:
            last_error = OllamaError(
                f"Cannot connect to Ollama at {base_url(url)}. Is `ollama serve` running?"
            )
            last_error.__cause__ = exc
        except requests.Timeout as exc:
            last_error = OllamaError(f"Request to {url} timed out after {timeout}s")
            last_error.__cause__ = exc
        else:
            if resp.ok:
                return resp.json()
            try:
                detail = resp.json().get("error", resp.text)
            except ValueError:
                detail = resp.text
            error = OllamaError(f"Ollama returned HTTP {resp.status_code} from {url}: {detail}")
            if resp.status_code < 500:
                # Client errors (e.g. model not pulled) will not fix themselves.
                if "not found" in str(detail).lower():
                    error = OllamaError(
                        f"{detail}. Pull it first with `ollama pull {payload.get('model')}`."
                    )
                raise error
            last_error = error
        if attempt < retries - 1:
            time.sleep(2**attempt)
    assert last_error is not None
    raise last_error


def embed(texts: list[str], settings: Settings, batch_size: int = 32) -> list[list[float]]:
    """Embed texts with Ollama's /api/embed endpoint, in batches."""
    vectors: list[list[float]] = []
    url = f"{settings.embed_url}/api/embed"
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        data = _post(url, {"model": settings.embed_model, "input": batch}, settings.request_timeout)
        batch_vectors = data.get("embeddings")
        if not batch_vectors or len(batch_vectors) != len(batch):
            raise OllamaError(
                f"Unexpected embedding response from Ollama: expected {len(batch)} vectors, "
                f"got {0 if not batch_vectors else len(batch_vectors)}"
            )
        vectors.extend(batch_vectors)
    return vectors


def generate(prompt: str, system: str, settings: Settings) -> str:
    """Generate a non-streaming completion with Ollama's /api/generate endpoint."""
    payload = {
        "model": settings.generate_model,
        "system": system,
        "prompt": prompt,
        "stream": False,
    }
    data = _post(f"{settings.generate_url}/api/generate", payload, settings.generate_timeout)
    answer = (data.get("response") or "").strip()
    if not answer:
        raise OllamaError("Ollama returned an empty response")
    return answer
