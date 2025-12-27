"""Simple PDF loader to extract text from many PDF resumes.

This uses PyMuPDF (fitz) for text-based PDFs.
All dependencies are Python-based and self-contained (no system installations needed).
It returns a list of records compatible with existing pipeline (id, name, text).
"""
from __future__ import annotations

from typing import List, Dict
import os
import warnings


def _extract_text_from_pdf(path: str) -> str:
    """Extract text from PDF using PyMuPDF.
    
    Args:
        path: Path to PDF file
        
    Returns:
        Extracted text from all pages
    """
    try:
        import fitz  # PyMuPDF
    except Exception as e:
        raise RuntimeError(
            "PyMuPDF (fitz) is required to load PDF resumes. Install with: pip install PyMuPDF"
        ) from e

    text_parts: List[str] = []
    
    # Extract text using PyMuPDF
    try:
        with fitz.open(path) as pdf:
            print(f"[PDF Loader]   PyMuPDF: {pdf.page_count} pages")
            for page_num, page in enumerate(pdf):
                try:
                    page_text = page.get_text() or ""
                    if page_text.strip():
                        text_parts.append(page_text)
                except Exception:
                    pass
    except Exception as e:
        print(f"[PDF Loader]   PyMuPDF failed: {e}")
    
    print(f"[PDF Loader]   Extracted {len(text_parts)} pages")
    
    return "\n".join(text_parts) if text_parts else ""


def load_pdfs_from_dir(folder: str) -> List[Dict]:
    """Walk a folder and extract text from all .pdf files.

    Args:
        folder: Directory containing PDF files
        
    Returns:
        List of records: {"id": filename, "name": filename (no ext), "text": extracted_text}
    """
    out: List[Dict] = []
    if not os.path.isdir(folder):
        print(f"[PDF Loader] Warning: folder '{folder}' does not exist")
        return out
    
    for root, _, files in os.walk(folder):
        for fname in files:
            if not fname.lower().endswith(".pdf"):
                continue
            full = os.path.join(root, fname)
            print(f"[PDF Loader] Processing: {full}")
            txt = _extract_text_from_pdf(full)
            print(f"[PDF Loader]   Extracted {len(txt)} characters")
            rec = {
                "id": os.path.splitext(fname)[0],
                "name": os.path.splitext(fname)[0],
                "text": txt,
            }
            out.append(rec)
    
    print(f"[PDF Loader] Loaded {len(out)} PDFs from {folder}")
    return out
