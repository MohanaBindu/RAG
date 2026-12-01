# AskMyDocs — Step 1 MVP

Chat with your documents using RAG (Retrieval-Augmented Generation).
This is Step 1 of the project: **load → chunk → embed → store → retrieve → generate**.

## What it does

1. `ingest.py` reads a PDF, splits it into chunks, converts each chunk into a
   vector (embedding), and stores everything in a local ChromaDB database.
2. `ask.py` takes your question, finds the most similar chunks, and asks an LLM
   to answer using only those chunks.

The sample PDF (`data/document.pdf`) is a fake company policy — try asking:
- "How many vacation days do employees get?"
- "What are the core collaboration hours?"
- "Who approves remote work days?"

## Setup

```bash
cd askmydocs
pip install -r requirements.txt
cp .env.example .env
```

Install and start [Ollama](https://ollama.com/download), then download the
default chat model:

```bash
ollama pull llama3.2
```

The chat model runs locally; no OpenAI API key is needed. On first run, the
embedding model (~90 MB) downloads automatically from Hugging Face. To use a
different model already installed in Ollama, set `OLLAMA_MODEL` in `.env`.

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
├── ask.py          # retrieve relevant chunks -> send to LLM -> answer
├── requirements.txt
├── .env.example    # copy to .env and optionally set OLLAMA_MODEL
├── data/
│   └── document.pdf
└── chroma_db/      # auto-created by ingest.py
```

## Troubleshooting

- **`ModuleNotFoundError`** → run `pip install -r requirements.txt` inside your
  virtual environment.
- **Ollama connection/model errors** → make sure Ollama is running and the
  selected model is installed (`ollama pull llama3.2` for the default).
- **Model download fails** → check your internet connection; the first run
  needs to download `all-MiniLM-L6-v2` from Hugging Face.
- **Empty or wrong answers** → open `data/document.pdf` and confirm the text is
  selectable (scanned image PDFs need OCR first — that's a later step).

## What's next (Step 2)

- Show exactly which document and page each answer came from
- Support multiple documents
- Add "I don't know" when the answer isn't in the document
