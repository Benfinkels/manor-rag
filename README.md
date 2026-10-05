# Manor RAG: Local-First Technical Document Assistant

Manor RAG is a privacy-first, local Retrieval-Augmented Generation (RAG) framework designed for indexing technical documentation, appliance manuals, and home infrastructure records.

It runs locally on your machine using **Ollama** for embeddings and synthesis, and **LanceDB** for embedded vector search—requiring zero external cloud API subscriptions or token costs.

---

## Features

- **100% Local & Private**: No document contents or queries leave your machine.
- **Embedded Vector Database**: Powered by [LanceDB](https://lancedb.github.io/lancedb/), providing lightning-fast disk-backed vector storage with zero server setup.
- **Batched Embeddings**: Automatically batches chunk embeddings to maximize Ollama throughput.
- **Noise Sanitization**: Strips repetitive document artifacts (e.g., table delimiters, underscores, and dashes) that degrade embedding accuracy.
- **Intent-Driven Prompts**: Dynamically tunes system prompts for procedural vs. factual questions to extract precise steps and model numbers.
- **Sample Manuals Included**: Includes ready-to-test appliance documentation in `samples/manuals/`.

---

## Architecture

```
[ PDF / Markdown / Text ] 
           │
           ▼
    [ clean_text() ] ──► [ chunk_text() ]
                               │
                               ▼
                    [ Ollama: all-minilm ]
                               │
                               ▼
                     [ LanceDB Vector Store ]
                               ▲
                               │  Vector Search (top-k)
[ User Query ] ──► [ Ollama Embed ]
                               │
                               ▼
               [ Ollama: phi4-mini / LLM ]
                               │
                               ▼
                        [ Answer ]
```

---

## Quickstart

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running (`ollama serve`)

Pull the recommended embedding and chat models:
```bash
ollama pull all-minilm
ollama pull phi4-mini
```

### 2. Installation
```bash
git clone https://github.com/Benfinkels/manor-rag.git
cd manor-rag

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Ingestion
To index documents (defaults to `samples/manuals` if no custom path is given):
```bash
python src/ingest.py
```
To index your own folder of manuals or PDFs:
```bash
python src/ingest.py --docs path/to/your/manuals
```

### 4. Querying
Ask questions across your indexed manuals:
```bash
python src/query.py "How do I replace the furnace filter?"
python src/query.py "What is the recommended water heater temperature?"
```

---

## Configuration

Copy `config/.env.example` to `config/.env` to customize settings:

| Variable | Default | Description |
|---|---|---|
| `LANCE_DB_PATH` | `./data/manor_brain.lance` | Path to persistent LanceDB vector directory |
| `DOCS_DIR` | `./samples/manuals` | Source document directory |
| `OLLAMA_EMBED_URL` | `http://localhost:11434` | Ollama base URL for embeddings |
| `OLLAMA_GENERATE_URL` | `http://localhost:11434` | Ollama base URL for text generation |
| `EMBED_MODEL` | `all-minilm` | Model used for text embeddings |
| `GENERATE_MODEL` | `phi4-mini` | Model used for answer synthesis |
| `CHUNK_SIZE` | `100` | Word count per chunk |
| `CHUNK_OVERLAP` | `20` | Overlap word count between consecutive chunks |
| `TOP_K` | `3` | Number of context chunks retrieved for generation |

---

## Running Tests

Run the test suite with pytest:
```bash
pytest
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
