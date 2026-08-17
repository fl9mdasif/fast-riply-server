import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any

from src.embeddings.embedder import get_embeddings_batch
from src.utils.helpers import load_config, sanitize_client_id, logger

# Load configuration
config = load_config().get("vectordb", {})
DB_PATH = config.get("path", "./chroma_store")
DISTANCE_METRIC = config.get("distance_metric", "cosine")

# Ensure directory exists
os.makedirs(DB_PATH, exist_ok=True)

# Initialize Persistent Chroma Client
client = chromadb.PersistentClient(
    path=DB_PATH,
    settings=Settings(anonymized_telemetry=False)
)


class VectorStore:
    """
    Manages collection creation, vector indexing, document storage and stats in ChromaDB.
    """

    @staticmethod
    def get_collection_name(client_id: str) -> str:
        safe_id = sanitize_client_id(client_id)
        return f"{safe_id}_knowledge"

    @classmethod
    def get_or_create_collection(cls, client_id: str):
        col_name = cls.get_collection_name(client_id)
        return client.get_or_create_collection(
            name=col_name,
            metadata={"hnsw:space": DISTANCE_METRIC}
        )

    @classmethod
    def upsert_documents(cls, client_id: str, chunk_docs: List[Dict[str, Any]]) -> int:
        """
        Embeds document chunks and upserts them into ChromaDB collection.
        """
        if not chunk_docs:
            return 0

        collection = cls.get_or_create_collection(client_id)
        col_name = collection.name

        ids = []
        texts = []
        metadatas = []

        for doc in chunk_docs:
            ids.append(doc["id"])
            texts.append(doc["text"])
            metadatas.append(doc.get("metadata", {}))

        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = get_embeddings_batch(texts)

        logger.info(f"Upserting {len(ids)} vectors into ChromaDB collection '{col_name}'...")
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

        total_count = collection.count()
        logger.info(f"Upsert complete! Total documents in '{col_name}': {total_count}")
        return len(ids)

    @classmethod
    def get_collection_stats(cls, client_id: str) -> Dict[str, Any]:
        """
        Returns stats for a specific client's knowledge base.
        """
        col_name = cls.get_collection_name(client_id)
        try:
            col = client.get_collection(col_name)
            return {
                "client_id": client_id,
                "collection_name": col_name,
                "document_count": col.count(),
                "exists": True
            }
        except Exception:
            return {
                "client_id": client_id,
                "collection_name": col_name,
                "document_count": 0,
                "exists": False
            }

    @classmethod
    def delete_client_knowledge(cls, client_id: str) -> bool:
        """
        Deletes a client's knowledge base collection.
        """
        col_name = cls.get_collection_name(client_id)
        try:
            client.delete_collection(col_name)
            logger.info(f"Deleted collection '{col_name}' for client '{client_id}'")
            return True
        except Exception as e:
            logger.warning(f"Could not delete collection '{col_name}': {e}")
            return False
