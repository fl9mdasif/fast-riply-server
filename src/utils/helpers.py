import os
import yaml
import logging
from typing import Dict, Any

# Setup default logger
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("logs/app.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("RAG-SaaS")


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Loads configuration settings from YAML file.
    """
    if not os.path.exists(config_path):
        logger.warning(f"Config file '{config_path}' not found. Using default settings.")
        return {
            "embedding": {"model_name": "paraphrase-multilingual-MiniLM-L12-v2", "dimension": 384},
            "chunking": {"chunk_size": 500, "chunk_overlap": 50, "min_chunk_length": 20},
            "vectordb": {"path": "./chroma_store", "distance_metric": "cosine"},
            "retrieval": {"default_threshold": 0.6, "top_k": 3},
            "llm": {"model": "gemini-2.5-flash"},
        }
    
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sanitize_client_id(client_id: str) -> str:
    """
    Sanitizes client_id to meet ChromaDB collection name standards.
    Collection name must contain 3-63 characters, start/end with alphanumeric, lowercase.
    """
    clean_id = "".join([c.lower() if c.isalnum() else "_" for c in client_id.strip()])
    clean_id = clean_id.strip("_")
    if not clean_id:
        clean_id = "default_client"
    return clean_id
