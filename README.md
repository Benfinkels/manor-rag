# Manor RAG: Local-First Technical Document Assistant

[![CI Test Suite](https://github.com/Benfinkels/manor-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Benfinkels/manor-rag/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-brightgreen.svg)](https://python.org)
[![Storage: LanceDB](https://img.shields.io/badge/vector%20db-LanceDB-orange.svg)](https://lancedb.github.io/lancedb/)
[![Inference: Ollama](https://img.shields.io/badge/engine-Ollama%20Local-black.svg)](https://ollama.ai)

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
                    [ LanceDB: records ]
                               │
   [ User Query ] ─────────────┼──────────────► [ Vector Search ]
                               │                       │
                               ▼                       ▼
                    [ build_system_prompt() ] ──► [ Prompt Context ]
                                                       │
                                                       ▼
                                            [ Ollama: phi4-mini ]
                                                       │
                                                       ▼
                                             [ Grounded Response ]
```

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Benfinkels/manor-rag.git
   cd manor-rag
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Ollama**:
   Ensure you have Ollama running locally. Pull the embedding and generation models:
   ```bash
   ollama pull all-minilm
   ollama pull phi4-mini
   ```

4. **Environment Setup**:
   ```bash
   cp config/.env.example config/.env
   # Edit config/.env to adjust Ollama host, port, or models if desired
   ```

---

## Usage

### Ingest Sample Documents
Index the included sample manuals into your local LanceDB store:
```bash
python src/ingest.py
```

### Query Documents
Ask grounded questions against your local technical knowledge base:
```bash
python src/query.py "How do I clean the furnace filter?"
```

---

## Automated Testing & CI/CD

The test suite runs automatically on push and PR via GitHub Actions:
```bash
PYTHONPATH=. pytest tests/ -v
```

---

## License
MIT License.
