"""Step 1 - Ask: retrieve relevant chunks and generate an answer."""
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
from ollama import chat

DB_DIR = "chroma_db"

def retrieve(question, k=4):
    """Retrieve the k chunks most similar to the question."""
    model = SentenceTransformer("all-MiniLM-L6-v2")
    q_emb = model.encode([question]).tolist()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection("docs")
    return collection.query(query_embeddings=q_emb, n_results=k)

def build_context(results):
    blocks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        blocks.append(f"[Source: {meta['source']}, page {meta['page']}]\n{doc}")
    return "\n\n".join(blocks)

def main():
    load_dotenv()
    question = input("Ask a question about your document: ")

    # 5. RETRIEVE
    results = retrieve(question)
    context = build_context(results)

    # 6. GENERATE
    model = os.getenv("OLLAMA_MODEL", "llama3.2")
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""

    response = chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    print("\nAnswer:", response.message.content)

if __name__ == "__main__":
    main()
