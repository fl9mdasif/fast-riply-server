import io
import os
from typing import List, Dict, Any
import pypdf

try:
    import pymupdf  # PyMuPDF (Best for Bengali fonts & complex layout)
except ImportError:
    pymupdf = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import docx
except ImportError:
    docx = None

try:
    import openpyxl
except ImportError:
    openpyxl = None

from src.utils.helpers import logger


import re

def clean_extracted_text(text: str) -> str:
    """
    Cleans extracted text by removing null bytes (\u0000 / \x00), reordering misplaced 
    Bengali Kar characters (e.g., িফচার -> ফিচার, িপইউ -> পিইউ, ক্লািসক -> ক্লাসিক), and normalizing whitespace.
    """
    if not text:
        return ""
    # 1. Remove null bytes
    text = text.replace("\x00", "").replace("\u0000", "")
    
    # 2. Reorder misplaced Bengali Rosho-I Kar (ি + Consonant -> Consonant + ি)
    text = re.sub(r'(\u09BF)([\u0985-\u09B9])', r'\2\1', text)
    
    # 3. Reorder misplaced Bengali E-Kar (ে + Consonant -> Consonant + ে)
    text = re.sub(r'(\u09C7)([\u0985-\u09B9])', r'\2\1', text)

    # 4. Reorder misplaced Bengali OI-Kar (ৈ + Consonant -> Consonant + ৈ)
    text = re.sub(r'(\u09C8)([\u0985-\u09B9])', r'\2\1', text)

    lines = [line.strip() for line in text.splitlines()]
    return "\n".join([l for l in lines if l])


class DocumentLoader:
    """
    Loads and extracts text content from PDF, Word (.docx), Excel (.xlsx/.xls), and Text files.
    """

    @staticmethod
    def load_pdf_bytes(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Extracts text from PDF file byte stream using PyMuPDF (fitz) or pdfplumber with pypdf fallback.
        """
        documents = []
        
        # Method 1: PyMuPDF - Highest accuracy for Bengali Unicode fonts & layout order
        if pymupdf is not None:
            try:
                doc = pymupdf.open(stream=file_bytes, filetype="pdf")
                for page_num, page in enumerate(doc, start=1):
                    # Use blocks or sorted text to catch tables, bullets, and text boxes
                    blocks = page.get_text("blocks", sort=True)
                    block_texts = [b[4].strip() for b in blocks if len(b) >= 5 and b[4].strip()]
                    raw_text = "\n".join(block_texts) if block_texts else (page.get_text("text", sort=True) or "")
                    text = clean_extracted_text(raw_text)
                    if text:
                        documents.append({
                            "text": text,
                            "metadata": {
                                "source": filename,
                                "file_type": "pdf",
                                "page": page_num,
                                "total_pages": len(doc)
                            }
                        })
                if documents:
                    logger.info(f"PyMuPDF extracted {len(documents)} pages from PDF '{filename}'")
                    return documents
            except Exception as e:
                logger.warning(f"PyMuPDF failed for '{filename}', trying pdfplumber: {e}")

        # Method 2: pdfplumber
        if pdfplumber is not None:
            try:
                with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                    for page_num, page in enumerate(pdf.pages, start=1):
                        raw_text = page.extract_text() or ""
                        text = clean_extracted_text(raw_text)
                        if text:
                            documents.append({
                                "text": text,
                                "metadata": {
                                    "source": filename,
                                    "file_type": "pdf",
                                    "page": page_num,
                                    "total_pages": len(pdf.pages)
                                }
                            })
                if documents:
                    logger.info(f"pdfplumber extracted {len(documents)} pages from PDF '{filename}'")
                    return documents
            except Exception as e:
                logger.warning(f"pdfplumber failed for '{filename}', falling back to pypdf: {e}")

        # Method 3: pypdf (Fallback)
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            for page_num, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                text = clean_extracted_text(raw_text)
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
            logger.info(f"pypdf extracted {len(documents)} pages from PDF '{filename}'")
        except Exception as e:
            logger.error(f"Error parsing PDF file '{filename}': {e}")
            raise ValueError(f"Failed to read PDF file '{filename}': {str(e)}")
        
        return documents

    @staticmethod
    def load_docx_bytes(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Extracts text from Word (.docx) file byte stream.
        """
        if docx is None:
            raise ImportError("python-docx is not installed. Please run `pip install python-docx`.")
        
        try:
            doc = docx.Document(io.BytesIO(file_bytes))
            paragraphs = [clean_extracted_text(p.text) for p in doc.paragraphs if clean_extracted_text(p.text)]
            full_text = "\n\n".join(paragraphs)
            
            if not full_text:
                return []
            
            logger.info(f"Loaded Word docx file '{filename}' ({len(paragraphs)} paragraphs)")
            return [{
                "text": full_text,
                "metadata": {
                    "source": filename,
                    "file_type": "docx",
                    "page": 1,
                    "total_pages": 1
                }
            }]
        except Exception as e:
            logger.error(f"Error parsing Word file '{filename}': {e}")
            raise ValueError(f"Failed to read Word file '{filename}': {str(e)}")

    @staticmethod
    def load_excel_bytes(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Extracts text from Excel (.xlsx / .xls) file byte stream sheet by sheet.
        """
        if openpyxl is None:
            raise ImportError("openpyxl is not installed. Please run `pip install openpyxl`.")

        documents = []
        try:
            wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
            for sheet_name in wb.sheetnames:
                sheet = wb[sheet_name]
                rows_text = []
                for row in sheet.iter_rows(values_only=True):
                    row_vals = [str(val).strip() for val in row if val is not None and str(val).strip() != ""]
                    if row_vals:
                        rows_text.append(" | ".join(row_vals))
                
                sheet_content = "\n".join(rows_text)
                if sheet_content.strip():
                    documents.append({
                        "text": f"Sheet: {sheet_name}\n" + sheet_content,
                        "metadata": {
                            "source": filename,
                            "file_type": "excel",
                            "sheet": sheet_name,
                            "page": len(documents) + 1
                        }
                    })
            logger.info(f"Loaded Excel file '{filename}' ({len(documents)} sheets)")
        except Exception as e:
            logger.error(f"Error parsing Excel file '{filename}': {e}")
            raise ValueError(f"Failed to read Excel file '{filename}': {str(e)}")

        return documents

    @staticmethod
    def load_text_bytes(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Extracts text from UTF-8 text/markdown/csv file byte stream.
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
        Routes file parsing based on file extension (.pdf, .docx, .xlsx, .xls, .csv, .txt, .md).
        """
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".pdf":
            return cls.load_pdf_bytes(file_bytes, filename)
        elif ext in [".docx", ".doc"]:
            return cls.load_docx_bytes(file_bytes, filename)
        elif ext in [".xlsx", ".xls"]:
            return cls.load_excel_bytes(file_bytes, filename)
        else:
            return cls.load_text_bytes(file_bytes, filename)
