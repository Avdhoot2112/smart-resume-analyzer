"""
analyzer.py - Rule-based AI/NLP Resume Analyzer Module.
NOTE: Uses lightweight rule-based NLP (spaCy / NLTK).
Strictly adheres to: NO Deep Learning, NO LLMs, NO external paid APIs.
This module will be expanded with full extraction & scoring logic in subsequent tasks.
"""

import os
from typing import Any, Dict, List, Optional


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
                # Fallback to minimal pipeline if model not yet downloaded
                print(f"[ResumeAnalyzer] Notice: spaCy model '{self.spacy_model_name}' not loaded: {e}")
                self._nlp = None
        return self._nlp

    def extract_text_from_pdf(self, file_path: str) -> str:
        """
        Extract text from a PDF file using pdfplumber or pypdf.
        Placeholder implementation to be expanded in upcoming parsing tasks.
        """
        text = ""
        # Try pdfplumber first
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            if text.strip():
                return text.strip()
        except ImportError:
            pass
        except Exception as e:
            print(f"[ResumeAnalyzer] pdfplumber error: {e}")

        # Fallback to pypdf
        try:
            from pypdf import PdfReader
            reader = PdfReader(file_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except ImportError:
            pass
        except Exception as e:
            print(f"[ResumeAnalyzer] pypdf error: {e}")

        return text.strip()

    def extract_text_from_docx(self, file_path: str) -> str:
        """
        Extract text from a DOCX file using python-docx.
        Placeholder implementation to be expanded in upcoming parsing tasks.
        """
        try:
            import docx
            doc = docx.Document(file_path)
            text_lines = [p.text for p in doc.paragraphs if p.text]
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            text_lines.append(cell.text.strip())
            return "\n".join(text_lines).strip()
        except ImportError:
            return ""
        except Exception as e:
            print(f"[ResumeAnalyzer] python-docx error: {e}")
            return ""

    def extract_text(self, file_path: str) -> str:
        """Dispatch text extraction based on file extension."""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            return self.extract_text_from_pdf(file_path)
        elif ext == ".docx":
            return self.extract_text_from_docx(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Allowed: {self.SUPPORTED_EXTENSIONS}")

    def analyze_resume(self, file_path: str) -> Dict[str, Any]:
        """
        Full analysis pipeline stub:
        1. Extract text from file.
        2. Rule-based section detection (Contact, Experience, Education, Skills, Projects).
        3. Keyword & entity matching using NLTK/spaCy.
        4. Calculate overall & section ATS scores.
        5. Generate constructive rule-based recommendations.
        """
        extracted_text = self.extract_text(file_path)

        # Baseline structure to be populated by subsequent parsing tasks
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
