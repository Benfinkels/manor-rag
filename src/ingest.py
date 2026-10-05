"""Ingestion pipeline for Manor RAG."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

import lancedb
from pypdf import PdfReader

try:
    from .common import REPO_ROOT, TABLE_NAME, OllamaError, Settings, embed
except ImportError:
    from common import REPO_ROOT, TABLE_NAME, OllamaError, Settings, embed


def clean_text(text: str) -> str:
    """Remove poisonous sequences and collapse excessive whitespace."""
    text = re.sub(r"_{3,}", " ", text)
    text = re.sub(r"-{3,}", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def process_pdf(file_path: Path) -> str:
    """Extract and clean text from PDF."""
    print(f"  [PDF] Processing {file_path.name}...")
    try:
        reader = PdfReader(str(file_path))
        full_text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                full_text += extracted + "\n"
        return clean_text(full_text)
    except Exception as exc:
        print(f"  [ERROR] Failed to read PDF {file_path}: {exc}")
        return ""


def chunk_text(
    text: str, filename: str, chunk_size: int = 100, chunk_overlap: int = 20
) -> list[dict]:
    """Split text into overlapping word chunks."""
    words = text.split()
    chunks = []
    step = max(1, chunk_size - chunk_overlap)
    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        chunk_str = " ".join(chunk_words)
        if len(chunk_str.strip()) > 20:
            chunks.append({
                "text": chunk_str,
                "source": filename,
                "tag": f"doc:{filename}",
            })
    return chunks


def load_documents(docs_dir: Path, chunk_size: int, chunk_overlap: int) -> list[dict]:
    """Load and chunk all supported documents in docs_dir."""
    chunks: list[dict] = []
    supported_exts = {".pdf", ".md", ".txt"}

    for path in sorted(docs_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in supported_exts:
            continue

        content = ""
        if path.suffix.lower() == ".pdf":
            content = process_pdf(path)
        else:
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    content = clean_text(f.read())
            except Exception as exc:
                print(f"  [ERROR] Failed to read {path.name}: {exc}")
                continue

        if content:
            chunks.extend(chunk_text(content, path.name, chunk_size, chunk_overlap))

    return chunks


def run_ingestion(docs_path: Path | None = None, settings: Settings | None = None) -> int:
    """Main ingestion pipeline. Returns number of indexed chunks."""
    settings = settings or Settings.from_env()
    target_docs = docs_path or settings.docs_dir

    if not target_docs.exists():
        fallback = REPO_ROOT / "samples" / "manuals"
        if fallback.exists():
            print(f"[INFO] {target_docs} not found; falling back to sample docs at {fallback}")
            target_docs = fallback
        else:
            raise FileNotFoundError(f"Documents directory not found: {target_docs}")

    print(f"--- Manor RAG Ingestion Starting ---")
    print(f"Source Directory: {target_docs}")
    print(f"LanceDB Path:     {settings.lance_db_path}")
    print(f"Embedding Model:  {settings.embed_model} ({settings.embed_url})")

    chunks = load_documents(target_docs, settings.chunk_size, settings.chunk_overlap)
    print(f"Total chunks created: {len(chunks)}")

    if not chunks:
        print("[WARNING] No documents found or chunks created.")
        return 0

    print("Generating embeddings with Ollama...")
    texts = [c["text"] for c in chunks]
    try:
        vectors = embed(texts, settings)
    except OllamaError as exc:
        print(f"[ERROR] Embedding generation failed: {exc}")
        raise

    for chunk, vec in zip(chunks, vectors):
        chunk["vector"] = vec

    # Write to LanceDB
    settings.lance_db_path.parent.mkdir(parents=True, exist_ok=True)
    if settings.lance_db_path.exists():
        if settings.lance_db_path.is_dir():
            shutil.rmtree(settings.lance_db_path)
        else:
            settings.lance_db_path.unlink()

    db = lancedb.connect(str(settings.lance_db_path))
    db.create_table(TABLE_NAME, data=chunks)
    print(f"Done! Successfully indexed {len(chunks)} records in {settings.lance_db_path}")
    return len(chunks)


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into Manor RAG LanceDB index.")
    parser.add_argument("--docs", type=str, default=None, help="Path to documents folder")
    args = parser.parse_args()

    docs_dir = Path(args.docs).resolve() if args.docs else None
    try:
        run_ingestion(docs_path=docs_dir)
    except Exception as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
