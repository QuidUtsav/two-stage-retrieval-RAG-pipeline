import numpy as np
from hybridSearch import build_faiss_index,build_bm25_index,hybrid_search
from sentence_transformers import SentenceTransformer,CrossEncoder

model = SentenceTransformer("all-MiniLM-L6-v2")

cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

def rerank(query, chunks, top_k=3):
    
    
    pairs = [[query,chunk["text"]] for chunk in chunks]
    scores=cross_encoder.predict(pairs)
    top_scores= np.argsort(scores)[-top_k:][::-1]
    print(scores)
    
    return [chunks[i] for i in top_scores]

texts = [
    "Paris is the capital of France",
    "The Eiffel Tower is in Paris",
    "France is located in Europe",
    "Python is a programming language",
    "Java is widely used for enterprise software",
    "Machine learning is a subset of AI",
    "Deep learning uses neural networks",
    "Natural language processing works with text",
    "Transformers revolutionized NLP",
    "BERT is an encoder-only transformer",
    "GPT is a decoder-only transformer",
    "FAISS performs vector similarity search",
    "BM25 is a lexical retrieval algorithm",
    "Hybrid search combines dense and sparse retrieval",
    "Cross encoders rerank retrieved documents",
    "Nepal is a country in South Asia",
    "Kathmandu is the capital of Nepal",
    "Pokhara is a tourist city in Nepal",
    "Mount Everest lies in Nepal",
    "Annapurna is a famous mountain range",
    "Football is the most popular sport worldwide",
    "Cricket is very popular in South Asia",
    "Linux is an open source operating system",
    "Windows is developed by Microsoft",
    "Docker helps deploy applications in containers"
]
chunks = []
for i, text in enumerate(texts):
    embedding = model.encode(text) 
    chunks.append({"chunk_id": i, "text": text, "embedding": embedding})

faiss_index = build_faiss_index(chunks)
bm25 = build_bm25_index(chunks)
query = "What is the capital city of Nepal?"
query_embedding = model.encode(query)

candidate_chunks = hybrid_search(faiss_index,bm25,query,query_embedding,chunks,top_k=10)

result = rerank(query,chunks,3)
for r in result:
    print(r["text"])