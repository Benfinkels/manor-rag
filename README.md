# Manor RAG: A Local-First Home Infrastructure AI

Manor RAG is a reference architecture for building a private, high-performance Retrieval-Augmented Generation (RAG) system for technical documents and home infrastructure data.

It is designed to run entirely on local hardware using Ollama and LanceDB, with a focus on stability, low-latency, and zero-token synthesis.

## Key Features
- **Local-First Architecture**: Uses Ollama for both embeddings and synthesis.
- **VRAM Isolation**: Optimized for multi-GPU setups (e.g., pinning RAG to a specific GPU/port).
- **Poisonous Data Handling**: Automatic cleaning of document noise that crashes local models.
- **LanceDB Integration**: High-speed vector search with local disk persistence.
- **Tiered Fallback**: Clean blueprint for integrating local nodes with cloud fallbacks (MiniMax/Gemini).

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/manor-rag.git
   cd manor-rag
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Ollama**:
   Ensure you have Ollama running. It is recommended to pull the following models:
   ```bash
   ollama pull all-minilm
   ollama pull phi4-mini
   ```

4. **Setup Environment**:
   ```bash
   cp config/.env.example config/.env
   # Edit config/.env to match your local setup
   ```

## Usage

### 1. Ingestion
Place your PDFs or Markdown files in `data/manuals/` and run:
```bash
python3 src/ingest.py
```

### 2. Querying
Ask questions about your documents:
```bash
python3 src/query.py "How do I unlock the washing machine door?"
```

## Hardware Configuration (Reference)
This project was developed on a dual-GPU system:
- **Embeddings (CPU)**: Port 11436 (to save VRAM).
- **Synthesis (GPU 1)**: Port 11435 (isolated from primary supervisor).

## License
MIT
