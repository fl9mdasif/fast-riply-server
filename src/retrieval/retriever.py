from typing import List, Dict, Any
from src.embeddings.embedder import get_embedding
from src.vectordb.vector_store import VectorStore, client as chroma_client
from src.utils.helpers import load_config, logger

config = load_config().get("retrieval", {})
DEFAULT_THRESHOLD = config.get("default_threshold", 0.25)
TOP_K = config.get("top_k", 3)

# Common stop words for normalization
_STOP_WORDS = {"what", "is", "are", "how", "why", "the", "a", "an",
               "in", "on", "at", "to", "of", "for", "and", "or", "ki",
               "eta", "keno", "kaj", "kore", "diye", "theke", "কেমন", "কী"}


def normalize_query(query: str) -> str:
    """
    Normalizes query text (e.g. capitalizing acronyms like RAG, LLM, API).
    """
    words = query.strip().split()
    normalized = []
    for word in words:
        clean = word.lower().strip("?.,!")
        if clean in _STOP_WORDS:
            normalized.append(word.lower())
        elif len(clean) <= 4 and clean.isascii() and clean.isalpha():
            normalized.append(word.upper())
        else:
            normalized.append(word)
    return " ".join(normalized)


class Retriever:
    """
    Handles semantic similarity search in vector database.
    """

    @classmethod
    def search(cls, client_id: str, query: str, threshold: float = None, top_k: int = None) -> List[Dict[str, Any]]:
        """
        Retrieves relevant document chunks from ChromaDB for a given query.
        """
        threshold = threshold if threshold is not None else DEFAULT_THRESHOLD
        top_k = top_k or TOP_K

        col_name = VectorStore.get_collection_name(client_id)

        try:
            collection = chroma_client.get_collection(col_name)
        except Exception:
            logger.warning(f"Collection '{col_name}' not found for client '{client_id}'.")
            return []

        if collection.count() == 0:
            logger.warning(f"Collection '{col_name}' is empty.")
            return []

        # Step 1: Preprocess query & adaptive thresholding
        normalized_q = normalize_query(query)
        word_count = len(normalized_q.strip().split())

        if word_count <= 1:
            expanded_query = f"{normalized_q} ki? {normalized_q} kivabe kaj kore?"
            adaptive_threshold = threshold - 0.15
        elif word_count <= 2:
            expanded_query = f"{normalized_q} কী? {normalized_q} কীভাবে কাজ করে?"
            adaptive_threshold = threshold - 0.08
        else:
            expanded_query = normalized_q
            adaptive_threshold = threshold

        adaptive_threshold = max(0.15, adaptive_threshold)

        # Step 2: Embed query
        query_vector = get_embedding(expanded_query)

        # Step 3: Perform vector search in ChromaDB
        search_k = min(top_k, collection.count())
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=search_k,
            include=["documents", "metadatas", "distances"]
        )

        if not results or not results.get("documents") or not results["documents"][0]:
            return []

        # Step 4: Convert distance to similarity (1 - distance) & filter by threshold
        docs = results["documents"][0]
        distances = results["distances"][0]
        metas = results["metadatas"][0]

        filtered_results = []
        for doc, dist, meta in zip(docs, distances, metas):
            similarity = round(1 - dist, 4)
            if similarity >= adaptive_threshold:
                filtered_results.append({
                    "text": doc,
                    "similarity": similarity,
                    "metadata": meta,
                })

        # Sort by similarity descending
        filtered_results.sort(key=lambda x: x["similarity"], reverse=True)
        return filtered_results
