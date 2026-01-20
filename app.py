import os
import faiss
import numpy as np
import textwrap
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from openai import OpenAI



API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise ValueError(
        "OPENAI_API_KEY is not set.\n"
        "Windows PowerShell:\n"
        '  $env:OPENAI_API_KEY="your_key_here"\n'
        "Windows CMD:\n"
        "  setx OPENAI_API_KEY your_key_here\n"
        "Then restart your terminal/VS Code and run again."
    )

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))





class Embedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        return np.array(self.model.encode(texts), dtype="float32")

    def embed_one(self, text: str) -> np.ndarray:
        return np.array(self.model.encode([text]), dtype="float32")




def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, max_chars: int = 500) -> List[str]:
    chunks, current = [], ""
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        if len(current) + len(para) + 1 <= max_chars:
            current += (" " + para) if current else para
        else:
            chunks.append(current)
            current = para
    if current:
        chunks.append(current)
    return chunks



class VectorIndex:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)  # cosine with normalized vectors
        self.texts: List[str] = []

    def add(self, embeddings: np.ndarray, texts: List[str]):
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.texts.extend(texts)

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[float, str]]:
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((float(score), self.texts[idx]))
        return results




class RAGPipeline:
    def __init__(self, embedder: Embedder, index: VectorIndex):
        self.embedder = embedder
        self.index = index

    def build_context(self, query: str, k: int = 5) -> str:
        q_emb = self.embedder.embed_one(query)
        results = self.index.search(q_emb, k=k)

     
        return "\n\n".join([f"[score={s:.3f}] {t}" for s, t in results])

    def answer(self, query: str) -> str:
        context = self.build_context(query)

        prompt = f"""
Use the context below to answer the question.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{query}
"""

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": prompt}],
        )

        return response.choices[0].message.content.strip()


def build_index_from_pdf(pdf_path: str):
    embedder = Embedder()
    text = load_pdf_text(pdf_path)
    chunks = chunk_text(text)

    print(f"Loaded {len(chunks)} chunks from PDF.")

    embeddings = embedder.embed_texts(chunks)
    index = VectorIndex(embeddings.shape[1])
    index.add(embeddings, chunks)

    print("Index built.")
    return embedder, index



if __name__ == "__main__":
    pdf_path = r"C:/Users/vedant pagar/Downloads/Options-&-Accessories-product-catalogue (1).pdf"

    embedder, index = build_index_from_pdf(pdf_path)
    rag = RAGPipeline(embedder, index)

    while True:
        q = input("\nAsk a question (or 'exit'): ").strip()
        if q.lower() == "exit":
            break
        print("\n=== Answer ===")
        print(textwrap.fill(rag.answer(q), width=90))
