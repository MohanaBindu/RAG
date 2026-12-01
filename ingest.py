"""Step 1 - Ingest: load a PDF, chunk it, embed it, store it."""
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
import os

PDF_PATH = "data/document.pdf"
DB_DIR = "chroma_db"
CHUNK_SIZE = 2000        # characters per chunk
CHUNK_OVERLAP = 100     # characters shared between chunks

def load_pdf(path):
    """1. LOAD: read every page of the PDF."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"text": text, "page": i + 1})
    return pages

def chunk_text(pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """2. CHUNK: split pages into small overlapping pieces."""
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = start + size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"text": chunk, "page": page["page"]})
            start += size - overlap
    print(f"chunks:{chunks}")
    return chunks

def main():
    pages = load_pdf(PDF_PATH)
    print(f"Loaded {len(pages)} pages from {PDF_PATH}")

    chunks = chunk_text(pages)
    print(f"Split into {len(chunks)} chunks")

    # 3. EMBED: turn each chunk into a vector (list of numbers)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode([c["text"] for c in chunks]).tolist()

    # 4. STORE: save vectors + original text in ChromaDB
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection("docs")
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[{"page": c["page"], "source": PDF_PATH} for c in chunks],
    )
    print(f"Stored {collection.count()} chunks in {DB_DIR}/")

if __name__ == "__main__":
    main()
