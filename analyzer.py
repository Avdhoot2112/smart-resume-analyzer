"""
analyzer.py - Rule-based AI/NLP Resume Analyzer Module.
Module 1: Text Extraction & Normalization for PDF and DOCX formats.
Rule-based NLP strictly: NO Deep Learning, NO LLMs, NO external paid APIs.
"""

import os
import re
import unicodedata
import zipfile
from typing import Any, Dict, List, Optional, Set


class ParsingError(Exception):
    """Base exception for parsing errors."""
    pass


class UnsupportedFileFormatError(ParsingError):
    """Raised when the uploaded file extension is not supported."""
    pass


class EmptyFileError(ParsingError):
    """Raised when the file has 0 bytes or contains no readable text."""
    pass


class CorruptedFileError(ParsingError):
    """Raised when the file structure is corrupt, invalid, or unreadable."""
    pass


def clean_extracted_text(raw_text: str) -> str:
    """
    Clean and normalize extracted resume text:
    1. Unicode normalization (NFKC).
    2. Normalize line endings (CRLF / CR -> LF).
    3. Remove unprintable/control characters while preserving whitespace and newlines.
    4. Collapse excessive consecutive spaces and horizontal tabs.
    5. Reduce more than two consecutive newlines to two (preserving paragraph breaks).
    6. Strip leading and trailing whitespace.
    """
    if not raw_text:
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFKC", raw_text)

    # Normalize line breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove non-printable control characters (keep \n and \t)
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or unicodedata.category(ch)[0] != "C")

    # Replace tabs and multiple consecutive horizontal spaces with a single space
    lines = []
    for line in text.split("\n"):
        clean_line = re.sub(r"[ \t]+", " ", line).strip()
        lines.append(clean_line)

    # Rejoin lines
    joined = "\n".join(lines)

    # Collapse more than 2 consecutive newlines into 2
    joined = re.sub(r"\n{3,}", "\n\n", joined)

    return joined.strip()


class ResumeAnalyzer:
    """
    Lightweight rule-based NLP analyzer for resume parsing, keyword matching,
    section detection, ATS scoring, and feedback generation.
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".docx"}

    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.spacy_model_name = spacy_model
        self._nlp = None  # Lazy-loaded spaCy model

    def load_nlp(self):
        """Lazy loader for spaCy NLP pipeline."""
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load(self.spacy_model_name)
            except Exception as e:
                print(f"[ResumeAnalyzer] Notice: spaCy model '{self.spacy_model_name}' not loaded: {e}")
                self._nlp = None
        return self._nlp

    def extract_text_from_pdf(self, file_path: str) -> str:
        """
        Extract text from a PDF file using pdfplumber with fallback to pypdf.
        Handles multi-page documents and detects empty / image-only / corrupted PDFs.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found at: {file_path}")

        if os.path.getsize(file_path) == 0:
            raise EmptyFileError("Uploaded PDF file is empty (0 bytes).")

        raw_text = ""
        extraction_attempted = False

        # Attempt 1: pdfplumber (best for layout preservation)
        try:
            import pdfplumber
            extraction_attempted = True
            with pdfplumber.open(file_path) as pdf:
                if len(pdf.pages) == 0:
                    raise EmptyFileError("PDF file has 0 pages.")
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        raw_text += page_text + "\n"
        except EmptyFileError:
            raise
        except Exception as plumber_err:
            # Check for corrupt file error
            err_str = str(plumber_err).lower()
            if "syntaxerror" in err_str or "bad" in err_str or "corrupt" in err_str:
                pass  # Fall through to attempt with pypdf or raise corrupted

        # Attempt 2: pypdf fallback if pdfplumber didn't extract text or failed
        if not raw_text.strip():
            try:
                from pypdf import PdfReader
                from pypdf.errors import PdfReadError
                reader = PdfReader(file_path)
                if len(reader.pages) == 0:
                    raise EmptyFileError("PDF file has 0 pages.")
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        raw_text += page_text + "\n"
            except PdfReadError as pe:
                raise CorruptedFileError(f"Corrupted or invalid PDF file: {pe}") from pe
            except EmptyFileError:
                raise
            except Exception as e:
                if not raw_text.strip():
                    raise CorruptedFileError(f"Unable to read PDF file: {e}") from e

        cleaned = clean_extracted_text(raw_text)
        if not cleaned:
            raise EmptyFileError(
                "No selectable text found in the PDF. The file may be empty or contain only scanned images without a text layer."
            )

        return cleaned

    def extract_text_from_docx(self, file_path: str) -> str:
        """
        Extract text from a DOCX file using python-docx.
        Extracts paragraphs and tables, deduplicating merged table cells via _tc XML element IDs.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"DOCX file not found at: {file_path}")

        if os.path.getsize(file_path) == 0:
            raise EmptyFileError("Uploaded DOCX file is empty (0 bytes).")

        try:
            import docx
            from docx.opc.exceptions import PackageNotFoundError
            doc = docx.Document(file_path)
        except PackageNotFoundError as pe:
            raise CorruptedFileError(f"Corrupted or invalid DOCX document: {pe}") from pe
        except zipfile.BadZipFile as bz:
            raise CorruptedFileError(f"Invalid DOCX file format (not a valid zip package): {bz}") from bz
        except Exception as e:
            raise CorruptedFileError(f"Error opening DOCX file: {e}") from e

        text_lines: List[str] = []

        # 1. Paragraphs
        for p in doc.paragraphs:
            stripped = p.text.strip()
            if stripped:
                text_lines.append(stripped)

        # 2. Tables with merged cell deduplication
        seen_cells: Set[Any] = set()
        for table in doc.tables:
            for row in table.rows:
                row_items: List[str] = []
                for cell in row.cells:
                    # In python-docx, merged cells share the exact same underlying _tc XML element
                    tc_element = getattr(cell, "_tc", None)
                    if tc_element is not None:
                        if tc_element in seen_cells:
                            continue
                        seen_cells.add(tc_element)

                    cell_text = cell.text.strip()
                    if cell_text:
                        row_items.append(cell_text)

                if row_items:
                    text_lines.append(" | ".join(row_items))

        raw_text = "\n".join(text_lines)
        cleaned = clean_extracted_text(raw_text)

        if not cleaned:
            raise EmptyFileError("No readable text found in this DOCX document.")

        return cleaned

    def extract_and_clean_text(self, file_path: str) -> str:
        """
        Dispatch extraction and normalization based on file extension.
        Raises UnsupportedFileFormatError, EmptyFileError, or CorruptedFileError.
        """
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise UnsupportedFileFormatError(
                f"Unsupported file format '{ext}'. Allowed formats: {sorted(list(self.SUPPORTED_EXTENSIONS))}"
            )

        if ext == ".pdf":
            return self.extract_text_from_pdf(file_path)
        elif ext == ".docx":
            return self.extract_text_from_docx(file_path)
        else:
            raise UnsupportedFileFormatError(f"Unsupported file format: {ext}")

    def analyze_resume(self, file_path: str) -> Dict[str, Any]:
        """
        Full analysis pipeline stub (to be expanded in subsequent tasks).
        """
        extracted_text = self.extract_and_clean_text(file_path)

        return {
            "extracted_text": extracted_text,
            "overall_score": 0.0,
            "section_scores": {
                "contact_info": 0.0,
                "education": 0.0,
                "experience": 0.0,
                "skills": 0.0,
                "formatting": 0.0,
            },
            "feedback": [
                "Resume uploaded. Detailed analysis will run once the parsing rules are executed."
            ],
            "detected_sections": [],
            "word_count": len(extracted_text.split()) if extracted_text else 0,
        }


# Singleton instance for modular reuse
analyzer = ResumeAnalyzer()
