"""
SemantiHire – Resume Parser
============================
Extracts raw text from PDF and DOCX resume files.

Supported formats:
  • PDF  – via PyMuPDF (fitz)
  • DOCX – via python-docx
"""

import os

import fitz  # PyMuPDF
from docx import Document


def extract_text_from_pdf(filepath: str) -> str:
    """
    Extract all text from a PDF file using PyMuPDF.

    Args:
        filepath: Absolute path to the PDF file.

    Returns:
        Concatenated text from every page, separated by newlines.
    """
    text_parts = []
    try:
        doc = fitz.open(filepath)
        for page in doc:
            # sort=True ensures top-left → bottom-right reading order
            text_parts.append(page.get_text(sort=True))
        doc.close()
    except Exception as e:
        print(f"[Parser] Error reading PDF '{filepath}': {e}")
    return "\n".join(text_parts)


def extract_text_from_docx(filepath: str) -> str:
    """
    Extract all text from a DOCX file using python-docx.

    Args:
        filepath: Absolute path to the DOCX file.

    Returns:
        Concatenated paragraph text, separated by newlines.
    """
    text_parts = []
    try:
        doc = Document(filepath)
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
    except Exception as e:
        print(f"[Parser] Error reading DOCX '{filepath}': {e}")
    return "\n".join(text_parts)


def parse_resume(filepath: str) -> str:
    """
    Auto-detect file format and extract text.

    Args:
        filepath: Path to the resume file (PDF or DOCX).

    Returns:
        Raw extracted text. Empty string if format is unsupported.

    Raises:
        ValueError: If the file extension is not .pdf or .docx.
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".pdf":
        return extract_text_from_pdf(filepath)
    elif ext == ".docx":
        return extract_text_from_docx(filepath)
    else:
        raise ValueError(f"Unsupported file format: '{ext}'. Use PDF or DOCX.")
