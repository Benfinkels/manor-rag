import os
import sys
import lancedb
import requests
from dotenv import load_dotenv

# Load configuration
load_dotenv("./config/.env")

LANCE_DB_PATH = os.getenv("LANCE_DB_PATH", "./data/manor_brain.lance")
OLLAMA_EMBED_URL = os.getenv("OLLAMA_EMBED_URL", "http://localhost:11436/api/embeddings")
OLLAMA_GENERATE_URL = os.getenv("OLLAMA_GENERATE_URL", "http://localhost:11435/api/generate")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-minilm")
GENERATE_MODEL = os.getenv("GENERATE_MODEL", "phi4-mini")

def get_embedding(text):
    """Fetch embedding from local Ollama instance."""
    payload = {"model": EMBED_MODEL, "prompt": text}
    try:
        resp = requests.post(OLLAMA_EMBED_URL, json=payload, timeout=30)
        return resp.json().get("embedding")
    except Exception:
        return None

def synthesize_local(query, context):
    """Synthesize answer using local LLM with targeted extraction prompts."""
    # Detect query type to use targeted system prompt
    q_lower = query.lower()
    is_procedural = any(kw in q_lower for kw in [
        "how", "steps", "procedure", "maintenance", "test", "troubleshoot",
        "install", "fix", "repair", "replace", "adjust", "setup", "program"
    ])
    is_listy = any(kw in q_lower for kw in [
        "what", "list", "spec", "specification", "model", "number"
    ])

    if is_procedural:
        system_prompt = (
            "You are a technical assistant. Your task is to EXTRACT and LIST all specific steps, "
            "procedures, and safety instructions from the provided context. Be thorough — "
            "quote part numbers, measurements, and model numbers when present."
        )
    elif is_listy:
        system_prompt = (
            "You are a technical assistant. Your task is to EXTRACT and LIST all factual details "
            "(model numbers, specs, measurements, warranty info, costs) from the context. "
            "Be precise and complete."
        )
    else:
        system_prompt = (
            "You are a helpful assistant. Answer using ONLY the provided context. "
            "Be concise but complete. If the answer isn't in the context, say you don't know."
        )

    prompt = f"System: {system_prompt}\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    payload = {
        "model": GENERATE_MODEL,
        "prompt": prompt,
        "stream": False
    }
    try:
        resp = requests.post(OLLAMA_GENERATE_URL, json=payload, timeout=60)
        return resp.json().get("response", "[no response]")
    except Exception as e:
        return f"[Local Synthesis Error: {e}]"

def query_rag(query_text, limit=3):
    """Full RAG pipeline: embed -> search -> synthesize."""
    # 1. Embed
    vec = get_embedding(query_text)
    if not vec:
        return "Failed to generate query embedding."

    # 2. Search
    db = lancedb.connect(LANCE_DB_PATH)
    if "records" not in db.list_tables():
        return "Database table not found. Run ingestion first."
    
    table = db.open_table("records")
    results = table.search(vec).limit(limit).to_list()

    if not results:
        return "No relevant documents found."

    # 3. Context Build
    context_parts = []
    for r in results:
        context_parts.append(f"[Source: {r.get('source')}]: {r.get('text')}")
    context_str = "\n\n".join(context_parts)

    # 4. Synthesize
    return synthesize_local(query_text, context_str)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 query.py 'Your question here'")
        sys.exit(1)
    
    user_query = sys.argv[1]
    answer = query_rag(user_query)
    print(f"\n--- Result ---\n{answer}")
