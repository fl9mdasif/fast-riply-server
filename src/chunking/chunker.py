import re
from typing import List, Dict, Any
from src.utils.helpers import load_config, logger


class TextChunker:
    """
    Splits document text into manageable chunks for vector embedding.
    """

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None, min_chunk_length: int = None):
        config = load_config().get("chunking", {})
        self.chunk_size = chunk_size or config.get("chunk_size", 500)
        self.chunk_overlap = chunk_overlap or config.get("chunk_overlap", 50)
        self.min_chunk_length = min_chunk_length or config.get("min_chunk_length", 20)

    def split_text_into_chunks(self, text: str) -> List[str]:
        """
        Splits raw text into paragraph / overlap-based chunks.
        """
        text = text.strip()
        if not text:
            return []

        # Split by double newlines, numbered lists (1., 2., ১., ২.), or section headers
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[০-৯0-9]+\.\s)|\n(?=[#=]{3,})", text) if p.strip()]
        
        chunks = []
        current_chunk = ""

        for para in paragraphs:
            # If paragraph itself is larger than chunk_size, split by sentences/spaces
            if len(para) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                
                # Split large paragraph into smaller pieces
                start = 0
                while start < len(para):
                    end = start + self.chunk_size
                    sub_chunk = para[start:end].strip()
                    if len(sub_chunk) >= self.min_chunk_length:
                        chunks.append(sub_chunk)
                    start += (self.chunk_size - self.chunk_overlap)
            else:
                # Check if adding para exceeds chunk_size
                if len(current_chunk) + len(para) + 1 <= self.chunk_size:
                    current_chunk = f"{current_chunk}\n{para}".strip() if current_chunk else para
                else:
                    chunks.append(current_chunk.strip())
                    current_chunk = para

        if current_chunk and len(current_chunk.strip()) >= self.min_chunk_length:
            chunks.append(current_chunk.strip())

        return chunks

    def process_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Processes document objects and generates chunk objects with unique IDs and metadata.
        """
        chunk_documents = []
        total_chunks = 0

        for doc_idx, doc in enumerate(documents):
            text = doc["text"]
            base_meta = doc.get("metadata", {})
            source = base_meta.get("source", f"doc_{doc_idx}")
            page = base_meta.get("page", 1)

            # Generate chunks
            chunks = self.split_text_into_chunks(text)

            # Sanitize source name for ID generation
            safe_source = "".join([c if c.isalnum() else "_" for c in source])

            for chunk_idx, chunk_text in enumerate(chunks):
                chunk_id = f"{safe_source}_p{page}_c{chunk_idx+1}_{total_chunks+1}"
                chunk_meta = {
                    **base_meta,
                    "chunk_index": chunk_idx + 1,
                    "total_chunks_in_doc": len(chunks),
                    "char_count": len(chunk_text),
                }

                chunk_documents.append({
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": chunk_meta
                })
                total_chunks += 1

        logger.info(f"Chunked {len(documents)} documents into {len(chunk_documents)} vector chunks.")
        return chunk_documents
