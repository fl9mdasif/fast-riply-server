from typing import List
from sentence_transformers import SentenceTransformer
from src.utils.helpers import load_config, logger

config = load_config().get("embedding", {})
MODEL_NAME = config.get("model_name", "paraphrase-multilingual-MiniLM-L12-v2")

logger.info(f"Loading SentenceTransformer embedding model: {MODEL_NAME}...")
_model_instance = SentenceTransformer(MODEL_NAME)


def get_embedding(text: str) -> List[float]:
    """
    Generates a 384-dimensional vector embedding for single text input.
    """
    vector_np = _model_instance.encode(text)
    return vector_np.tolist()


def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Generates vector embeddings for a list of text strings in batch.
    """
    vectors_np = _model_instance.encode(texts)
    return vectors_np.tolist()
