"""Step 2 - Ask: retrieve relevant chunks, generate a CITED answer.

LLM: Ollama running locally (OpenAI-compatible endpoint) - no API key needed.
Embeddings: all-MiniLM-L6-v2 via sentence-transformers (unchanged).
"""
import os
import re
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI

DB_DIR = "chroma_db"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

def retrieve(question, k=4):
    """Retrieve the k chunks most similar to the question."""
    model = SentenceTransformer("all-MiniLM-L6-v2")
    q_emb = model.encode([question]).tolist()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection("docs")
    return collection.query(query_embeddings=q_emb, n_results=k)

def build_context(results):
    """Build numbered context blocks + a source list for citations.

    Returns (context_string, sources) where sources[i] describes chunk i+1.
    """
    blocks = []
    sources = []
    for i, (doc, meta) in enumerate(
        zip(results["documents"][0], results["metadatas"][0]), start=1
    ):
        label = f"{meta['source']} (page {meta['page']})"
        sources.append(label)
        blocks.append(f"[{i}] {label}\n{doc}")
    return "\n\n".join(blocks), sources

def cited_sources(answer, sources):
    """Find which [n] citation numbers actually appear in the answer."""
    used = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return [(n, sources[n - 1]) for n in sorted(used) if 1 <= n <= len(sources)]

def main():
    load_dotenv()
    question = input("Ask a question about your document: ")

    # 5. RETRIEVE
    results = retrieve(question)
    context, sources = build_context(results)

    # 6. GENERATE (with citation instructions) - local Ollama model
    client = OpenAI(base_url=OLLAMA_URL, api_key="ollama")  # key is ignored locally
    prompt = f"""Answer the question using ONLY the context below.
Cite your sources by putting [1], [2], etc. right after the statement they support.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""

    response = client.chat.completions.create(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.choices[0].message.content
    print("\nAnswer:", answer)

    # 7. SHOW SOURCES (only the ones actually cited)
    cited = cited_sources(answer, sources)
    if cited:
        print("\nSources:")
        for n, label in cited:
            print(f"  [{n}] {label}")
    else:
        print("\nSources: none cited")

if __name__ == "__main__":
    main()
