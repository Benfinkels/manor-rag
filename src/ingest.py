import os
import re
import sys
import time
import lancedb
import pandas as pd
import requests
from pypdf import PdfReader
from dotenv import load_dotenv

# Load configuration
load_dotenv("./config/.env")

LANCE_DB_PATH = os.getenv("LANCE_DB_PATH", "./data/manor_brain.lance")
DOCS_DIR = os.getenv("DOCS_DIR", "./data/manuals")
OLLAMA_EMBED_URL = os.getenv("OLLAMA_EMBED_URL", "http://localhost:11436/api/embeddings")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-minilm")

CHUNK_SIZE = 100
CHUNK_OVERLAP = 20

def clean_text(text):
    """Remove poisonous sequences that crash local embedding models."""
    text = re.sub(r'_{3,}', ' ', text)  # Collapse long underscores
    text = re.sub(r'-{3,}', ' ', text)  # Collapse long dashes
    text = re.sub(r'\s+', ' ', text)    # Collapse whitespace
    return text.strip()

def get_embedding(text):
    """Fetch embedding from local Ollama instance."""
    payload = {"model": EMBED_MODEL, "prompt": text}
    for attempt in range(5):
        try:
            resp = requests.post(OLLAMA_EMBED_URL, json=payload, timeout=30)
            if resp.status_code == 200:
                return resp.json()["embedding"]
            else:
                # print(f"  [ERROR] Ollama returned {resp.status_code}: {resp.text}")
                pass
        except Exception as e:
            time.sleep(1 * (attempt + 1))
    return None

def process_pdf(file_path):
    """Extract and chunk text from PDF."""
    print(f"  [PDF] Processing {os.path.basename(file_path)}...")
    try:
        reader = PdfReader(file_path)
        full_text = ""
        for page in reader.pages:
            full_text += page.extract_text() + "\n"
        return clean_text(full_text)
    except Exception as e:
        print(f"  [ERROR] Failed to read PDF {file_path}: {e}")
        return ""

def chunk_text(text, filename):
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        if len(chunk) > 20:
            chunks.append({
                "text": chunk,
                "source": filename,
                "tag": f"doc:{filename}"
            })
    return chunks

def run_ingestion():
    """Main ingestion pipeline."""
    print("--- Manor RAG Ingestion Starting ---")
    
    if not os.path.exists(DOCS_DIR):
        print(f"Error: Docs directory {DOCS_DIR} not found.")
        return

    all_chunks = []
    for filename in os.listdir(DOCS_DIR):
        path = os.path.join(DOCS_DIR, filename)
        content = ""
        if filename.endswith(".pdf"):
            content = process_pdf(path)
        elif filename.endswith(".md") or filename.endswith(".txt"):
            with open(path, "r") as f:
                content = clean_text(f.read())
        
        if content:
            # print(f"  [DEBUG] File {filename}: {len(content)} chars, {len(content.split())} words")
            all_chunks.extend(chunk_text(content, filename))

    print(f"Total chunks created: {len(all_chunks)}")

    # Embed chunks
    records = []
    for i, chunk in enumerate(all_chunks):
        if i % 10 == 0:
            print(f"  Embedding progress: {i}/{len(all_chunks)}...", end="\r")
        
        vec = get_embedding(chunk["text"])
        if vec:
            chunk["vector"] = vec
            records.append(chunk)
        time.sleep(0.05) 

    # Save to LanceDB
    print("\nSaving to LanceDB...")
    import shutil
    if os.path.exists(LANCE_DB_PATH):
        shutil.rmtree(LANCE_DB_PATH)
    
    db = lancedb.connect(LANCE_DB_PATH)
    
    if not records:
        print("Error: No records were successfully embedded.")
        return

    table = db.create_table("records", data=records)
    print(f"Done! Indexed {len(records)} records in {LANCE_DB_PATH}")

if __name__ == "__main__":
    run_ingestion()
