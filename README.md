# AskMyDocs — Step 2: Citations

Chat with your documents using RAG (Retrieval-Augmented Generation).
Current progress: **load → chunk → embed → store → retrieve → generate → cite**.

## What it does

1. `ingest.py` reads a PDF, splits it into chunks, converts each chunk into a
   vector (embedding), and stores everything in a local ChromaDB database.
2. `ask.py` takes your question, finds the most similar chunks, asks an LLM to
   answer using only those chunks — and cites its sources.

Every retrieved chunk is numbered `[1]`, `[2]`, ... The LLM is instructed to
put those numbers right after the statements they support, and at the end only
the sources actually cited are printed with their file and page.

Example output:

```
Ask a question about your document: How many vacation days do employees get?

Answer: Full-time employees receive 20 days of paid vacation per year [2].

Sources:
  [2] data/document.pdf (page 2)
```

The sample PDF (`data/document.pdf`) is a fake company policy — try asking:
- "How many vacation days do employees get?"
- "What are the core collaboration hours?"
- "Who approves remote work days?"

## Setup

**1. Install Ollama** (the local LLM): https://ollama.com — then pull a model:

```bash
ollama pull llama3.2        # ~2 GB, fast on modest hardware
# or for better quality (needs more RAM):
ollama pull llama3.1:8b
```

**2. Install Python dependencies:**

```bash
cd askmydocs
pip install -r requirements.txt
cp .env.example .env        # optional - only if you want to override the defaults
```

On first run, the embedding model (~90 MB) downloads automatically
from Hugging Face. Everything else runs fully locally — no API keys,
no data leaves your machine.

## Run it

```bash
# 1. Ingest the document (run once, or again whenever the PDF changes)
python ingest.py

# 2. Ask questions
python ask.py
```

## Use your own document

Replace `data/document.pdf` with your PDF, then run `ingest.py` again.
If you re-ingest, delete the `chroma_db/` folder first so old chunks don't pile up:

```bash
rm -rf chroma_db && python ingest.py
```

## Project layout

```
askmydocs/
├── ingest.py       # load PDF -> chunk -> embed -> store in ChromaDB
├── ask.py          # retrieve chunks -> LLM answers with [n] citations -> show sources
├── requirements.txt
├── .env.example    # optional OLLAMA_URL / OLLAMA_MODEL overrides
├── data/
│   └── document.pdf
└── chroma_db/      # auto-created by ingest.py
```

## Troubleshooting

- **`ModuleNotFoundError`** → run `pip install -r requirements.txt` inside your
  virtual environment.
- **`Connection refused` / cannot connect to localhost:11434** → is Ollama
  running? Start the Ollama app, or run `ollama serve` in a separate terminal.
  Check with `ollama list` that you pulled the model named in `OLLAMA_MODEL`.
- **Model download fails** → check your internet connection; the first run
  needs to download `all-MiniLM-L6-v2` from Hugging Face.
- **Empty or wrong answers** → open `data/document.pdf` and confirm the text is
  selectable (scanned image PDFs need OCR first — that's a later step).

## What's next (Step 3)

- Support more file types (DOCX, TXT, Markdown, web pages)
- Add "I don't know" when the answer isn't in the document
