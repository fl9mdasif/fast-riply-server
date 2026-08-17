import io
import os
from typing import List, Dict, Any
import pypdf

from src.utils.helpers import logger


class DocumentLoader:
    """
    Loads and extracts text content from PDF and plain Text files.
    """

    @staticmethod
    def load_pdf_bytes(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Extracts text from PDF file byte stream.
        """
        documents = []
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                text = text.strip()
                if text:
                    documents.append({
                        "text": text,
                        "metadata": {
                            "source": filename,
                            "file_type": "pdf",
                            "page": page_num,
                            "total_pages": len(reader.pages)
                        }
                    })
            logger.info(f"Extracted {len(documents)} pages from PDF '{filename}'")
        except Exception as e:
            logger.error(f"Error parsing PDF file '{filename}': {e}")
            raise ValueError(f"Failed to read PDF file '{filename}': {str(e)}")
        
        return documents

    @staticmethod
    def load_text_bytes(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Extracts text from UTF-8 text/markdown file byte stream.
        """
        try:
            text = file_bytes.decode("utf-8", errors="ignore").strip()
            if not text:
                return []
            
            logger.info(f"Loaded text file '{filename}' ({len(text)} characters)")
            return [{
                "text": text,
                "metadata": {
                    "source": filename,
                    "file_type": "txt",
                    "page": 1,
                    "total_pages": 1
                }
            }]
        except Exception as e:
            logger.error(f"Error parsing text file '{filename}': {e}")
            raise ValueError(f"Failed to read text file '{filename}': {str(e)}")

    @classmethod
    def load_file(cls, file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Routes file parsing based on file extension.
        """
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".pdf":
            return cls.load_pdf_bytes(file_bytes, filename)
        elif ext in [".txt", ".md", ".csv", ".json", ".log"]:
            return cls.load_text_bytes(file_bytes, filename)
        else:
            # Fallback to UTF-8 text parser
            return cls.load_text_bytes(file_bytes, filename)
