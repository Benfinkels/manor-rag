"""Query pipeline for Manor RAG."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lancedb

try:
    from .common import TABLE_NAME, OllamaError, Settings, embed, generate
except ImportError:
    from common import TABLE_NAME, OllamaError, Settings, embed, generate


def build_system_prompt(query: str) -> str:
    """Select prompt strategy based on intent."""
    q_lower = query.lower()
    is_procedural = any(kw in q_lower for kw in [
        "how", "steps", "procedure", "maintenance", "test", "troubleshoot",
        "install", "fix", "repair", "replace", "adjust", "setup", "program"
    ])
    is_listy = any(kw in q_lower for kw in [
        "what", "list", "spec", "specification", "model", "number", "capacity"
    ])

    if is_procedural:
        return (
            "You are a technical assistant. Your task is to EXTRACT and LIST all specific steps, "
            "procedures, and safety instructions from the provided context. Be thorough — "
            "quote part numbers, measurements, and model numbers when present."
        )
    elif is_listy:
        return (
            "You are a technical assistant. Your task is to EXTRACT and LIST all factual details "
            "(model numbers, specs, measurements, warranty info, costs) from the context. "
            "Be precise and complete."
        )
    else:
        return (
            "You are a helpful assistant. Answer using ONLY the provided context. "
            "Be concise but complete. If the answer isn't in the context, say you don't know."
        )


def query_rag(query_text: str, settings: Settings | None = None, top_k: int | None = None) -> str:
    """Full RAG pipeline: embed -> vector search -> LLM synthesis."""
    settings = settings or Settings.from_env()
    k = top_k or settings.top_k

    if not settings.lance_db_path.exists():
        return (
            f"Database not found at {settings.lance_db_path}. "
            "Please run `python src/ingest.py` first to index your documents."
        )

    db = lancedb.connect(str(settings.lance_db_path))
    tables = [t for t in db.list_tables()] if hasattr(db, "list_tables") else []
    if TABLE_NAME not in tables:
        return (
            f"Table '{TABLE_NAME}' not found in database. "
            "Please run `python src/ingest.py` to index documents."
        )

    # 1. Embed query
    try:
        query_vectors = embed([query_text], settings)
    except OllamaError as exc:
        return f"[Embedding Error: {exc}]"

    query_vec = query_vectors[0]

    # 2. Vector search in LanceDB
    table = db.open_table(TABLE_NAME)
    results = table.search(query_vec).limit(k).to_list()

    if not results:
        return "No relevant documents found in the database."

    # 3. Context assembly
    context_parts = []
    for r in results:
        source = r.get("source", "unknown")
        text = r.get("text", "")
        context_parts.append(f"[Source: {source}]\n{text}")
    context_str = "\n\n".join(context_parts)

    # 4. Synthesize with LLM
    system_prompt = build_system_prompt(query_text)
    user_prompt = f"Context:\n{context_str}\n\nQuestion: {query_text}\n\nAnswer:"

    try:
        return generate(user_prompt, system_prompt, settings)
    except OllamaError as exc:
        return f"[Synthesis Error: {exc}]"


def main():
    parser = argparse.ArgumentParser(description="Query Manor RAG documents.")
    parser.add_argument("query", nargs="*", help="The question to ask")
    parser.add_argument("--top-k", type=int, default=None, help="Number of context chunks to retrieve")
    args = parser.parse_args()

    query_str = " ".join(args.query).strip()
    if not query_str:
        parser.print_help()
        sys.exit(1)

    answer = query_rag(query_str, top_k=args.top_k)
    print(f"\n--- Result ---\n{answer}\n")


if __name__ == "__main__":
    main()
