"""
analyzer.py - Rule-based AI/NLP Resume Analyzer Module.
Modules:
- Module 1: File Upload & Text Extraction (PDF/DOCX)
- Module 2: Information & Section Extraction (spaCy / NLTK)
- Module 3: 100-Point Resume Quality Scorer (Weighted Fresher-Balanced Rubric)
- Module 4: ATS Keyword Checker (4 Roles) & Smart Feedback System

NOTE: Strictly rule-based NLP; NO Deep Learning, NO LLMs, NO external paid APIs.
"""

from datetime import datetime
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import unicodedata
import zipfile

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Fallback Stopwords & Tokenization Utilities
# ---------------------------------------------------------------------------

DEFAULT_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s", "same", "she", "should",
    "so", "some", "such", "t", "than", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "yours", "yourself", "yourselves",
}


def get_stopwords() -> Set[str]:
    """Retrieve stopwords from NLTK if available, otherwise return fallback set."""
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except Exception:
        return DEFAULT_STOPWORDS


def tokenize_text(text: str) -> List[str]:
    """Tokenize text safely using NLTK word_tokenize with regex fallback."""
    try:
        from nltk.tokenize import word_tokenize

        return word_tokenize(text)
    except Exception:
        return re.findall(r"\b[A-Za-z0-9+#.-]+\b", text)


# ---------------------------------------------------------------------------
# Target Roles & Industry Skill Taxonomy
# ---------------------------------------------------------------------------

TARGET_ROLES: Dict[str, List[str]] = {
    "Data Analyst": [
        "SQL", "Python", "R", "Tableau", "Power BI", "Excel", "Statistics",
        "Data Visualization", "Pandas", "NumPy", "Data Cleaning", "ETL",
        "Business Intelligence", "Dashboard", "A/B Testing"
    ],
    "Web Developer": [
        "HTML", "CSS", "JavaScript", "TypeScript", "React", "Node.js", "Express",
        "Python", "Flask", "Django", "REST API", "Git", "Tailwind CSS", "SQL",
        "MongoDB", "Responsive Design"
    ],
    "AI Engineer": [
        "Python", "Machine Learning", "NLP", "spaCy", "NLTK", "TensorFlow",
        "PyTorch", "Scikit-Learn", "Computer Vision", "Deep Learning",
        "Data Preprocessing", "Model Evaluation", "Pandas", "NumPy",
        "Feature Engineering"
    ],
    "Cloud Engineer": [
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "CI/CD",
        "Linux", "Networking", "Cloud Security", "Serverless", "Python", "Bash",
        "Monitoring", "IaC"
    ],
}

# Skill alias normalization mapping (e.g., variations to canonical skill name)
SKILL_ALIASES: Dict[str, str] = {
    "react.js": "React",
    "reactjs": "React",
    "powerbi": "Power BI",
    "power-bi": "Power BI",
    "mysql": "SQL",
    "postgresql": "SQL",
    "sqlite": "SQL",
    "sqlite3": "SQL",
    "postgres": "SQL",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "k8s": "Kubernetes",
    "tf": "TensorFlow",
    "sklearn": "Scikit-Learn",
    "scikit-learn": "Scikit-Learn",
    "vue": "Vue",
    "vue.js": "Vue",
    "vuejs": "Vue",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "google cloud platform": "GCP",
    "google cloud": "GCP",
    "amazon web services": "AWS",
    "azure cloud": "Azure",
    "microsoft azure": "Azure",
    "restful api": "REST API",
    "rest api": "REST API",
    "rest apis": "REST API",
    "machine learning": "Machine Learning",
    "deep learning": "Deep Learning",
    "computer vision": "Computer Vision",
    "natural language processing": "NLP",
    "tailwind": "Tailwind CSS",
    "tailwindcss": "Tailwind CSS",
    "data preprocessing": "Data Preprocessing",
    "model evaluation": "Model Evaluation",
    "feature engineering": "Feature Engineering",
    "business intelligence": "Business Intelligence",
    "data visualization": "Data Visualization",
    "data cleaning": "Data Cleaning",
    "responsive design": "Responsive Design",
    "cloud security": "Cloud Security",
}

# Common technical and professional action verbs
ACTION_VERBS: Set[str] = {
    "developed", "built", "designed", "implemented", "engineered", "managed",
    "led", "created", "optimized", "automated", "analyzed", "deployed",
    "spearheaded", "collaborated", "resolved", "enhanced", "increased",
    "reduced", "delivered", "maintained", "orchestrated", "architected",
    "executed", "integrated", "produced", "streamlined", "configured",
}

# ---------------------------------------------------------------------------
# Text Extraction & Cleaning
# ---------------------------------------------------------------------------


def clean_extracted_text(raw_text: str) -> str:
    """Clean and normalize extracted resume text."""
    if not raw_text:
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFKC", raw_text)

    # Normalize line breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove non-printable control characters (keep \n and \t)
    text = "".join(
        ch
        for ch in text
        if ch == "\n" or ch == "\t" or unicodedata.category(ch)[0] != "C"
    )

    # Clean redundant horizontal spaces
    lines = []
    for line in text.split("\n"):
        clean_line = re.sub(r"[ \t]+", " ", line).strip()
        lines.append(clean_line)

    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


# ---------------------------------------------------------------------------
# ResumeAnalyzer Class
# ---------------------------------------------------------------------------


class ResumeAnalyzer:
    """Lightweight rule-based NLP analyzer for resume parsing and ATS scoring."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx"}

    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.spacy_model_name = spacy_model
        self._nlp = None

    def load_nlp(self):
        """Lazy loader for spaCy pipeline. Falls back to spacy.blank('en')."""
        if self._nlp is None:
            try:
                import spacy

                self._nlp = spacy.load(self.spacy_model_name)
            except Exception:
                try:
                    import spacy

                    self._nlp = spacy.blank("en")
                except Exception:
                    self._nlp = None
        return self._nlp

    # -----------------------------------------------------------------------
    # Module 1: File Parsers
    # -----------------------------------------------------------------------

    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract and clean text from PDF using pdfplumber with fallback to pypdf."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found at: {file_path}")

        if os.path.getsize(file_path) == 0:
            raise EmptyFileError("Uploaded PDF file is empty (0 bytes).")

        raw_text = ""

        # Attempt 1: pdfplumber
        try:
            import pdfplumber

            with pdfplumber.open(file_path) as pdf:
                if len(pdf.pages) == 0:
                    raise EmptyFileError("PDF file has 0 pages.")
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        raw_text += page_text + "\n"
        except EmptyFileError:
            raise
        except Exception:
            pass

        # Attempt 2: pypdf fallback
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
        """Extract text from DOCX, deduplicating merged table cells via _tc XML elements."""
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

        # 2. Tables with deduplicated merged cells
        seen_cells: Set[Any] = set()
        for table in doc.tables:
            for row in table.rows:
                row_items: List[str] = []
                for cell in row.cells:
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
        """Dispatch text extraction based on file extension."""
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

    # -----------------------------------------------------------------------
    # Module 2: Contact Information & Section Extraction
    # -----------------------------------------------------------------------

    def extract_contact_info(self, text: str) -> Dict[str, Any]:
        """
        Extract email, phone, LinkedIn, GitHub, and candidate name.
        Includes robust support for Indian mobile numbers (+91 / 10-digit).
        """
        contact: Dict[str, Any] = {
            "name": None,
            "email": None,
            "phone": None,
            "linkedin": None,
            "github": None,
        }

        # 1. Email Regex
        email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b", text)
        if email_match:
            contact["email"] = email_match.group(0).lower()

        # 2. Phone Regex (Indian +91, 10-digit, and international formats)
        phone_patterns = [
            r"(?:\+91|91|0)?[ -]?[6-9]\d{4}[ -]?\d{5}\b",      # Indian 10-digit mobile
            r"\b[6-9]\d{9}\b",                                    # 10-digit starting with 6-9
            r"\+?\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}\b",
            r"\(\d{3}\)[-.\s]?\d{3}[-.\s]?\d{4}\b",
        ]
        for pattern in phone_patterns:
            phone_match = re.search(pattern, text)
            if phone_match:
                candidate_phone = phone_match.group(0).strip()
                # Ensure it has at least 10 digits
                digits = re.sub(r"\D", "", candidate_phone)
                if 10 <= len(digits) <= 13:
                    contact["phone"] = candidate_phone
                    break

        # 3. LinkedIn Profile
        linkedin_match = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/([A-Za-z0-9_-]+)", text, re.IGNORECASE)
        if linkedin_match:
            contact["linkedin"] = f"https://linkedin.com/in/{linkedin_match.group(1)}"

        # 4. GitHub Profile
        github_match = re.search(r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_-]+)", text, re.IGNORECASE)
        if github_match:
            username = github_match.group(1)
            # Exclude common non-profile endpoints
            if username.lower() not in {"features", "pricing", "explore"}:
                contact["github"] = f"https://github.com/{username}"

        # 5. Candidate Name Extraction via spaCy or heuristic
        contact["name"] = self._extract_candidate_name(text)

        return contact

    def _extract_candidate_name(self, text: str) -> Optional[str]:
        """Extract candidate name from header using spaCy PERSON entity or line heuristic."""
        nlp = self.load_nlp()
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if not lines:
            return None

        header_text = "\n".join(lines[:4])

        # If spaCy model has NER capability (e.g. en_core_web_sm)
        if nlp and "ner" in getattr(nlp, "pipe_names", []):
            try:
                doc = nlp(header_text)
                for ent in doc.ents:
                    if ent.label_ == "PERSON" and len(ent.text.split()) in (2, 3):
                        # Filter out numbers, emails, or symbols
                        if not re.search(r"[@0-9]", ent.text):
                            return ent.text.strip()
            except Exception:
                pass

        # Heuristic fallback: First non-empty line that looks like a name (2-3 title-cased words)
        for line in lines[:3]:
            # Ignore lines containing email, URL, phone, or section names
            if re.search(r"[@/|:\\]|\b(?:resume|curriculum|vitae|email|phone)\b", line, re.IGNORECASE):
                continue
            words = line.split()
            if 1 <= len(words) <= 4:
                # Check that words are alphabetical and title-cased or uppercase
                if all(w.isalpha() for w in words):
                    return line

        return lines[0][:40]

    def extract_sections(self, text: str) -> Dict[str, str]:
        """
        Segment the resume into key functional sections using regex header anchors.
        Returns a dictionary mapping section keys to their text content.
        """
        section_headers = {
            "education": r"\b(?:education|academic(?:s| background)?|qualifications?|degrees?)\b",
            "experience": r"\b(?:work experience|experience|employment(?: history)?|internships?|professional experience|work history)\b",
            "skills": r"\b(?:technical skills|skills|technologies|core competencies|tools & technologies|tech stack)\b",
            "projects": r"\b(?:projects|academic projects|personal projects|key projects)\b",
            "certifications": r"\b(?:certifications?|courses?|licenses?|achievements?|honors?|awards?)\b",
        }

        # Find line-start or isolated header boundaries
        lines = text.split("\n")
        header_indices: List[Tuple[int, str]] = []

        for idx, line in enumerate(lines):
            line_clean = line.strip().lower()
            # If line is short and looks like a header (under 50 chars)
            if 2 <= len(line_clean) <= 50:
                for sec_key, pattern in section_headers.items():
                    if re.search(pattern, line_clean):
                        header_indices.append((idx, sec_key))
                        break

        sections: Dict[str, str] = {
            "contact_info": "",
            "education": "",
            "experience": "",
            "skills": "",
            "projects": "",
            "certifications": "",
        }

        if not header_indices:
            # Fallback: couldn't identify discrete headers, scan entire document for section presence
            for sec_key, pattern in section_headers.items():
                if re.search(pattern, text, re.IGNORECASE):
                    sections[sec_key] = text
            sections["contact_info"] = text[:300]
            return sections

        # Sort indices
        header_indices.sort(key=lambda x: x[0])

        # Pre-header text belongs to contact/header
        first_header_idx = header_indices[0][0]
        sections["contact_info"] = "\n".join(lines[:first_header_idx]).strip()

        # Extract blocks between headers
        for i, (start_idx, sec_key) in enumerate(header_indices):
            end_idx = header_indices[i + 1][0] if (i + 1 < len(header_indices)) else len(lines)
            content = "\n".join(lines[start_idx + 1 : end_idx]).strip()
            sections[sec_key] = (sections[sec_key] + "\n" + content).strip()

        return sections

    # -----------------------------------------------------------------------
    # Module 2 & 4: Skill Matching & Alias Resolution
    # -----------------------------------------------------------------------

    def extract_skills_from_text(self, text: str) -> List[str]:
        """
        Extract skills matching predefined industry skills and aliases with strict word boundaries.
        Prevents false-positive substring matches (e.g., 'R' or 'C' in other words).
        """
        text_lower = text.lower()
        found_skills: Set[str] = set()

        # 1. Collect all known target skills
        all_skills: Set[str] = set()
        for skills in TARGET_ROLES.values():
            all_skills.update(skills)

        # 2. Check for canonical skills with strict word boundaries
        for skill in all_skills:
            pattern = re.escape(skill)
            # Special regex handling for skills containing symbols like C++, C#, .NET
            if "+" in skill or "#" in skill:
                regex = rf"(?:\b|(?<=\s)){pattern}(?:\b|(?=\s)|$)"
            elif skill.startswith("."):
                regex = rf"(?:\b|(?<=\s)){pattern}\b"
            else:
                regex = rf"\b{pattern}\b"

            if re.search(regex, text, re.IGNORECASE):
                found_skills.add(skill)

        # 3. Check for aliases
        for alias, canonical in SKILL_ALIASES.items():
            pattern = re.escape(alias)
            if alias in text_lower:
                regex = rf"\b{pattern}\b"
                if re.search(regex, text_lower):
                    found_skills.add(canonical)

        return sorted(list(found_skills))

    # -----------------------------------------------------------------------
    # Module 3: 100-Point Resume Quality Scorer
    # -----------------------------------------------------------------------

    def calculate_resume_score(
        self, text: str, sections: Dict[str, str], contact: Dict[str, Any]
    ) -> Tuple[float, Dict[str, float], List[str]]:
        """
        Calculate transparent 100-point Resume Quality Score.
        Rubric (Fresher-balanced, strictly capped at 100 max):
        - Contact Info: 15 pts (Email: 5, Phone: 5, LinkedIn/GitHub: 5)
        - Education: 15 pts (Present: 10, Degree/CGPA keywords: 5)
        - Experience/Internships: 20 pts (Present: 10, Action verbs: 5, Quantified impact: 5)
        - Skills: 20 pts MAX (Present: 10, >=5 skills: +5, >=10 skills: +5)
        - Projects: 15 pts (Present: 10, Tools/details: 5)
        - Certifications / Achievements: 5 pts (Present: 5)
        - Formatting & Length: 10 pts (Optimal 150-800 words: 10)
        Total = 15 + 15 + 20 + 20 + 15 + 5 + 10 = 100 pts.
        """
        section_scores: Dict[str, float] = {}
        rule_feedback: List[str] = []

        # 1. Contact Information (15 pts max)
        c_score = 0.0
        if contact.get("email"):
            c_score += 5.0
        else:
            rule_feedback.append("Add a professional email address to the contact section.")

        if contact.get("phone"):
            c_score += 5.0
        else:
            rule_feedback.append("Include an active contact phone number.")

        if contact.get("linkedin") or contact.get("github"):
            c_score += 5.0
        else:
            rule_feedback.append("Include links to your LinkedIn profile and GitHub portfolio to boost recruiter confidence.")

        section_scores["contact_info"] = min(c_score, 15.0)

        # 2. Education Section (15 pts max)
        edu_score = 0.0
        edu_text = sections.get("education", "")
        # Also check whole text if education section wasn't isolated
        target_edu_text = edu_text or text
        degree_pattern = r"\b(?:b\.?tech|b\.?e\.?|bca|mca|m\.?tech|b\.?sc|m\.?sc|bachelor|master|degree|diploma|engineering|computer science|cgpa|gpa|\d{1,2}(?:\.\d{1,2})?%)\b"

        if edu_text or re.search(r"\b(?:education|b\.?tech|bca|b\.?e\.?|degree)\b", text, re.IGNORECASE):
            edu_score += 10.0
            if re.search(degree_pattern, target_edu_text, re.IGNORECASE):
                edu_score += 5.0
            else:
                rule_feedback.append("Explicitly state your degree (e.g., B.Tech, BCA, B.E.) and CGPA or percentage in the Education section.")
        else:
            rule_feedback.append("Add an Education section detailing your degree, institution, and graduation year.")

        section_scores["education"] = min(edu_score, 15.0)

        # 3. Experience & Internships (20 pts max)
        exp_score = 0.0
        exp_text = sections.get("experience", "")
        has_exp_section = bool(exp_text) or bool(re.search(r"\b(?:experience|internship|employment)\b", text, re.IGNORECASE))

        if has_exp_section:
            exp_score += 10.0
            scan_text = exp_text or text

            # Check action verbs
            tokens = [t.lower() for t in tokenize_text(scan_text)]
            used_verbs = set(tokens).intersection(ACTION_VERBS)
            if len(used_verbs) >= 2:
                exp_score += 5.0
            else:
                rule_feedback.append("Begin bullet points in your experience/internship section with strong action verbs (e.g., 'Engineered', 'Optimized', 'Deployed').")

            # Check quantified metrics (e.g., numbers, percentages, currency, metrics)
            metric_match = re.search(r"\b(?:\d+%(?:\s+increase|\s+reduction|\s+growth)?|\$\d+|\d+\+?\s*(?:users|clients|projects|queries|requests|ms|seconds|hours))\b", scan_text, re.IGNORECASE)
            if metric_match or re.search(r"\b\d{2,}\b", scan_text):
                exp_score += 5.0
            else:
                rule_feedback.append("Quantify your achievements with measurable results (e.g., 'improved performance by 25%', 'handled 500+ requests').")
        else:
            rule_feedback.append("Add an Experience or Internship section. Freshers and college students can highlight academic internships or relevant freelance projects.")

        section_scores["experience"] = min(exp_score, 20.0)

        # 4. Skills Section (20 pts max)
        skills_score = 0.0
        detected_skills = self.extract_skills_from_text(text)
        has_skills_section = bool(sections.get("skills")) or bool(re.search(r"\b(?:skills|technologies)\b", text, re.IGNORECASE))

        if has_skills_section:
            skills_score += 10.0
        else:
            rule_feedback.append("Create a dedicated Skills section to help ATS scanners quickly parse your technical competencies.")

        # Scaled skill points: +5 for >= 5 skills, +5 more for >= 10 skills
        if len(detected_skills) >= 10:
            skills_score += 10.0
        elif len(detected_skills) >= 5:
            skills_score += 5.0
        elif has_skills_section:
            rule_feedback.append("List at least 5-10 core technical tools and technologies in your Skills section.")

        section_scores["skills"] = min(skills_score, 20.0)

        # 5. Projects Section (15 pts max)
        proj_score = 0.0
        proj_text = sections.get("projects", "")
        has_proj_section = bool(proj_text) or bool(re.search(r"\b(?:projects|academic projects)\b", text, re.IGNORECASE))

        if has_proj_section:
            proj_score += 10.0
            scan_proj = proj_text or text
            if len(detected_skills) >= 2 or re.search(r"\b(?:using|technologies|built with|stack|python|flask|sql|react)\b", scan_proj, re.IGNORECASE):
                proj_score += 5.0
            else:
                rule_feedback.append("Mention the specific technologies, tools, and libraries used in each project description.")
        else:
            rule_feedback.append("Add a Projects section featuring 2-3 substantial technical projects to demonstrate hands-on problem solving.")

        section_scores["projects"] = min(proj_score, 15.0)

        # 6. Certifications & Achievements (5 pts max)
        cert_score = 0.0
        cert_text = sections.get("certifications", "")
        has_cert = bool(cert_text) or bool(re.search(r"\b(?:certified|certification|licensed|coursework|coursera|udemy|hackathon|nptel)\b", text, re.IGNORECASE))

        if has_cert:
            cert_score = 5.0
        else:
            rule_feedback.append("Include certifications, online courses (Coursera, Udemy, NPTEL), or academic achievements to strengthen your profile.")

        section_scores["certifications"] = min(cert_score, 5.0)

        # 7. Formatting & Length (10 pts max)
        word_count = len(text.split())
        fmt_score = 0.0
        if 150 <= word_count <= 800:
            fmt_score = 10.0
        elif 100 <= word_count < 150:
            fmt_score = 6.0
            rule_feedback.append("Your resume is brief (under 150 words). Expand your bullet points to provide adequate depth.")
        elif word_count > 800:
            fmt_score = 6.0
            rule_feedback.append("Your resume is quite lengthy (over 800 words). Condense descriptions to fit the standard 1-2 page guideline.")
        else:
            fmt_score = 2.0
            rule_feedback.append("Your resume contains very little text (< 100 words). Expand details regarding education, skills, and projects.")

        section_scores["formatting"] = min(fmt_score, 10.0)

        # Final Overall Score (Strictly 100-pt cap)
        overall = sum(section_scores.values())
        overall_capped = min(max(round(overall, 1), 0.0), 100.0)

        return overall_capped, section_scores, rule_feedback

    # -----------------------------------------------------------------------
    # Module 4: ATS Keyword Checker (4 Roles) & Smart Feedback
    # -----------------------------------------------------------------------

    def check_ats_compatibility(
        self, text: str, target_role: str
    ) -> Dict[str, Any]:
        """
        Compare resume keywords against a selected target role.
        Calculates ATS compatibility score (%) and identifies matched & missing skills.
        """
        if target_role not in TARGET_ROLES:
            valid_roles = list(TARGET_ROLES.keys())
            raise ValueError(f"Invalid target role '{target_role}'. Supported roles: {valid_roles}")

        required_skills = TARGET_ROLES[target_role]
        detected_skills = set(self.extract_skills_from_text(text))

        matched_skills = [skill for skill in required_skills if skill in detected_skills]
        missing_skills = [skill for skill in required_skills if skill not in detected_skills]

        total_req = len(required_skills)
        compat_score = round((len(matched_skills) / total_req) * 100, 1) if total_req > 0 else 0.0

        # Construct role-specific actionable feedback
        role_feedback: List[str] = []
        if missing_skills:
            top_missing = missing_skills[:5]
            missing_str = ", ".join(top_missing)
            role_feedback.append(
                f"To boost your ATS compatibility for '{target_role}', consider adding these critical skills: {missing_str}."
            )
        else:
            role_feedback.append(
                f"Outstanding! Your resume covers all primary ATS keywords for the '{target_role}' role."
            )

        return {
            "target_role": target_role,
            "ats_compatibility_score": compat_score,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "matched_count": len(matched_skills),
            "total_role_skills": total_req,
            "role_feedback": role_feedback,
        }

    def check_all_roles_compatibility(self, text: str) -> Dict[str, Dict[str, Any]]:
        """Evaluate resume keywords against all 4 predefined roles simultaneously."""
        results: Dict[str, Dict[str, Any]] = {}
        for role in TARGET_ROLES.keys():
            results[role] = self.check_ats_compatibility(text, role)
        return results

    # -----------------------------------------------------------------------
    # Full Analysis Orchestration
    # -----------------------------------------------------------------------

    def analyze_resume(
        self, file_path_or_text: str, target_role: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Complete end-to-end analysis pipeline:
        1. Extract & clean text if file path provided, else use provided text.
        2. Extract contact information (name, email, phone, links).
        3. Segment sections (education, experience, skills, projects, certifications).
        4. Extract recognized skills with word boundary precision and aliases.
        5. Calculate 100-point Resume Quality Score with section breakdown.
        6. Compute ATS keyword match for target role (or all 4 roles).
        7. Generate prioritized smart feedback suggestions.
        """
        # Determine whether input is file path or text string
        if os.path.exists(file_path_or_text):
            extracted_text = self.extract_and_clean_text(file_path_or_text)
        else:
            extracted_text = clean_extracted_text(file_path_or_text)

        if not extracted_text:
            raise EmptyFileError("No readable text found to analyze.")

        # 1. Contact & Sections
        contact_info = self.extract_contact_info(extracted_text)
        sections = self.extract_sections(extracted_text)
        detected_skills = self.extract_skills_from_text(extracted_text)

        # 2. 100-Point Quality Score
        quality_score, section_scores, general_feedback = self.calculate_resume_score(
            extracted_text, sections, contact_info
        )

        # 3. ATS Keyword Analysis
        ats_analysis = None
        all_roles_analysis = self.check_all_roles_compatibility(extracted_text)

        if target_role and target_role in TARGET_ROLES:
            ats_analysis = self.check_ats_compatibility(extracted_text, target_role)
            # Combine general suggestions with role-specific keyword recommendations
            combined_feedback = general_feedback + ats_analysis["role_feedback"]
        else:
            # Find best-matching role if no specific role was requested
            best_role = max(all_roles_analysis.keys(), key=lambda r: all_roles_analysis[r]["ats_compatibility_score"])
            ats_analysis = all_roles_analysis[best_role]
            combined_feedback = general_feedback + ats_analysis["role_feedback"]

        # Word & Character counts
        word_count = len(extracted_text.split())

        return {
            "extracted_text": extracted_text,
            "overall_score": quality_score,
            "section_scores": section_scores,
            "feedback": combined_feedback,
            "contact_info": contact_info,
            "detected_skills": detected_skills,
            "skills_count": len(detected_skills),
            "ats_analysis": ats_analysis,
            "all_roles_compatibility": {
                r: data["ats_compatibility_score"] for r, data in all_roles_analysis.items()
            },
            "word_count": word_count,
            "character_count": len(extracted_text),
            "detected_sections": [k for k, v in sections.items() if v.strip()],
        }


# Singleton instance for modular reuse
analyzer = ResumeAnalyzer()
