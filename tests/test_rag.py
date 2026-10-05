from pathlib import Path
import tempfile
import pytest
import lancedb

from src.common import Settings, ConfigError, base_url, TABLE_NAME
from src.ingest import clean_text, chunk_text, load_documents
from src.query import build_system_prompt, query_rag


def test_clean_text():
    raw = "Hello   world! ____ Test ----  \n\n  More"
    cleaned = clean_text(raw)
    assert "____" not in cleaned
    assert "----" not in cleaned
    assert "   " not in cleaned
    assert cleaned == "Hello world! Test More"


def test_chunk_text():
    words = "word " * 150
    chunks = chunk_text(words, "manual.md", chunk_size=50, chunk_overlap=10)
    assert len(chunks) > 1
    assert chunks[0]["source"] == "manual.md"
    assert chunks[0]["tag"] == "doc:manual.md"
    assert len(chunks[0]["text"].split()) == 50


def test_build_system_prompt():
    proc = build_system_prompt("How do I clean the furnace filter?")
    assert "procedures" in proc.lower() or "steps" in proc.lower()

    fact = build_system_prompt("What is the model number of the water heater?")
    assert "factual" in fact.lower()

    general = build_system_prompt("Tell me about the house.")
    assert "helpful assistant" in general.lower()


def test_settings_validation(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "50")
    monkeypatch.setenv("CHUNK_OVERLAP", "60")
    with pytest.raises(ConfigError):
        Settings.from_env()


def test_base_url():
    assert base_url("http://localhost:11434") == "http://localhost:11434"
    assert base_url("http://localhost:11434/api/generate") == "http://localhost:11434"
    assert base_url("http://localhost:11434/api/embeddings/") == "http://localhost:11434"


def test_lancedb_mock_indexing_and_search(tmp_path):
    # Test vector table creation and query against LanceDB
    db_path = tmp_path / "test.lance"
    db = lancedb.connect(str(db_path))

    data = [
        {"text": "Furnace filter replacement procedure", "source": "furnace.md", "tag": "doc:furnace.md", "vector": [0.1, 0.2, 0.9]},
        {"text": "Water heater pressure valve settings", "source": "heater.md", "tag": "doc:heater.md", "vector": [0.8, 0.1, 0.1]},
    ]
    table = db.create_table(TABLE_NAME, data=data)
    results = table.search([0.1, 0.2, 0.85]).limit(1).to_list()

    assert len(results) == 1
    assert results[0]["source"] == "furnace.md"
