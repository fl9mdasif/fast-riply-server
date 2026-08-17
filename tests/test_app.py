import os
import sys
try:
    import pytest
except ImportError:
    pytest = None

# Ensure root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion.loader import DocumentLoader
from src.chunking.chunker import TextChunker
from src.embeddings.embedder import get_embedding, get_embeddings_batch
from src.vectordb.vector_store import VectorStore
from src.retrieval.retriever import Retriever


def test_text_loader():
    sample_text = b"Hello, this is a test document for RAG ingestion."
    docs = DocumentLoader.load_text_bytes(sample_text, "test.txt")
    assert len(docs) == 1
    assert docs[0]["metadata"]["source"] == "test.txt"
    assert "Hello, this is a test" in docs[0]["text"]


def test_chunker():
    doc = [{
        "text": "Paragraph 1: Python programming is versatile.\n\nParagraph 2: ChromaDB is a vector database for AI.",
        "metadata": {"source": "sample.txt", "page": 1}
    }]
    chunker = TextChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker.process_documents(doc)
    assert len(chunks) >= 2
    assert "id" in chunks[0]
    assert "metadata" in chunks[0]


def test_embedder():
    text = "RAG architecture test"
    vec = get_embedding(text)
    assert isinstance(vec, list)
    assert len(vec) == 384


def test_vector_store_and_retrieval():
    client_id = "test_pytest_client"
    sample_docs = [{
        "id": "pytest_chunk_1",
        "text": "FastAPI is a modern web framework for building APIs with Python.",
        "metadata": {"source": "fastapi_guide.txt", "topic": "framework"}
    }]
    
    count = VectorStore.upsert_documents(client_id, sample_docs)
    assert count == 1

    results = Retriever.search(client_id, "FastAPI web framework", threshold=0.3)
    assert len(results) > 0
    assert "FastAPI" in results[0]["text"]

    # Cleanup test collection
    VectorStore.delete_client_knowledge(client_id)


if __name__ == "__main__":
    print("Running integration tests...")
    test_text_loader()
    print("✓ test_text_loader passed")
    test_chunker()
    print("✓ test_chunker passed")
    test_embedder()
    print("✓ test_embedder passed")
    test_vector_store_and_retrieval()
    print("✓ test_vector_store_and_retrieval passed")
    print("ALL TESTS PASSED SUCCESSFULLY!")
