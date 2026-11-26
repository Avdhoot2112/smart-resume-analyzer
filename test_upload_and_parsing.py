"""
test_upload_and_parsing.py - Automated tests for Task 2 (Module 1):
- Uploading .pdf and .docx files
- Text extraction and cleaning
- Merged table cell deduplication in DOCX
- Error handling: unsupported formats, empty files, corrupted files, >5MB limit
- Deletion of saved file from uploads/ upon parsing failure
- Verification of database records
"""

import io
import os
import shutil
import tempfile
import unittest

from app import create_app
from database import get_resume, init_db


def create_minimal_pdf_bytes(lines: list = None) -> bytes:
    """Generate a clean, fully-compliant PDF in memory without external GUI dependencies."""
    if lines is None:
        lines = [
            "Alice Johnson - Software Engineer",
            "Email: alice@example.com | Phone: +1 555-0199",
            "Skills: Python, Flask, Docker, SQLite, Git",
            "Experience: Built scalable REST APIs and data processing pipelines.",
        ]

    stream_lines = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
    for i, line in enumerate(lines):
        safe_line = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if i == 0:
            stream_lines.append(f"({safe_line}) Tj")
        else:
            stream_lines.append(f"T* ({safe_line}) Tj")
    stream_lines.append("ET")
    stream_content = "\n".join(stream_lines).encode("latin1")
    stream_length = len(stream_content)

    obj1 = b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    obj2 = b"2 0 obj\n<< /Type /Pages /Kids [ 3 0 R ] /Count 1 >>\nendobj\n"
    obj3 = (
        b"3 0 obj\n"
        b"<<\n"
        b"  /Type /Page\n"
        b"  /Parent 2 0 R\n"
        b"  /MediaBox [ 0 0 612 792 ]\n"
        b"  /Contents 4 0 R\n"
        b"  /Resources <<\n"
        b"    /Font <<\n"
        b"      /F1 <<\n"
        b"        /Type /Font\n"
        b"        /Subtype /Type1\n"
        b"        /BaseFont /Helvetica\n"
        b"        /Encoding /WinAnsiEncoding\n"
        b"      >>\n"
        b"    >>\n"
        b"  >>\n"
        b">>\n"
        b"endobj\n"
    )
    obj4 = (
        f"4 0 obj\n<< /Length {stream_length} >>\nstream\n".encode("latin1")
        + stream_content
        + b"\nendstream\nendobj\n"
    )

    header = b"%PDF-1.4\n"
    offset1 = len(header)
    offset2 = offset1 + len(obj1)
    offset3 = offset2 + len(obj2)
    offset4 = offset3 + len(obj3)
    xref_offset = offset4 + len(obj4)

    xref = (
        f"xref\n"
        f"0 5\n"
        f"0000000000 65535 f \n"
        f"{offset1:010d} 00000 n \n"
        f"{offset2:010d} 00000 n \n"
        f"{offset3:010d} 00000 n \n"
        f"{offset4:010d} 00000 n \n"
        f"trailer\n"
        f"<< /Size 5 /Root 1 0 R >>\n"
        f"startxref\n"
        f"{xref_offset}\n"
        f"%%EOF\n"
    ).encode("latin1")

    return header + obj1 + obj2 + obj3 + obj4 + xref


def create_sample_docx_bytes(with_merged_cells: bool = True) -> bytes:
    """Generate a sample valid DOCX document with paragraphs and tables."""
    import docx

    doc = docx.Document()
    doc.add_heading("John Smith - Full Stack Developer", level=1)
    doc.add_paragraph("Summary: Experienced Python developer with 4 years building web applications.")
    doc.add_paragraph("Skills: Python, Flask, SQLite, JavaScript, Tailwind CSS")

    # Add a table
    table = doc.add_table(rows=2, cols=2)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Company"
    hdr_cells[1].text = "Role"

    if with_merged_cells:
        # Merge row 1 cells across cols 0 and 1
        row1_cells = table.rows[1].cells
        merged_cell = row1_cells[0].merge(row1_cells[1])
        merged_cell.text = "Tech Corp - Senior Software Engineer (Merged Project Info)"
    else:
        row1_cells = table.rows[1].cells
        row1_cells[0].text = "Tech Corp"
        row1_cells[1].text = "Engineer"

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestResumeUploadAndParsing(unittest.TestCase):
    def setUp(self):
        # Create temporary isolated directory for testing
        self.test_dir = tempfile.mkdtemp()
        self.temp_db_path = os.path.join(self.test_dir, "test_resumes.db")
        self.temp_upload_folder = os.path.join(self.test_dir, "uploads")
        os.makedirs(self.temp_upload_folder, exist_ok=True)

        init_db(self.temp_db_path)

        self.app = create_app(
            {
                "TESTING": True,
                "DATABASE": self.temp_db_path,
                "UPLOAD_FOLDER": self.temp_upload_folder,
                "MAX_CONTENT_LENGTH": 5 * 1024 * 1024,  # 5 MB
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_upload_valid_pdf(self):
        """Test uploading a valid PDF document and verify text extraction and database storage."""
        pdf_bytes = create_minimal_pdf_bytes()
        data = {
            "file": (io.BytesIO(pdf_bytes), "alice_resume.pdf"),
        }

        response = self.client.post(
            "/api/upload",
            data=data,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201)
        res_json = response.get_json()
        self.assertTrue(res_json["success"])
        self.assertIn("resume_id", res_json)
        self.assertEqual(res_json["file_type"], "pdf")
        self.assertGreater(res_json["word_count"], 0)

        # Verify record in SQLite database
        record = get_resume(res_json["resume_id"], db_path=self.temp_db_path)
        self.assertIsNotNone(record)
        self.assertEqual(record["filename"], "alice_resume.pdf")
        self.assertIn("Alice Johnson", record["extracted_text"])
        self.assertIn("Python, Flask", record["extracted_text"])

    def test_upload_valid_docx_with_merged_cells(self):
        """Test uploading a valid DOCX document and verify merged cell deduplication."""
        docx_bytes = create_sample_docx_bytes(with_merged_cells=True)
        data = {
            "file": (io.BytesIO(docx_bytes), "john_resume.docx"),
        }

        response = self.client.post(
            "/api/upload",
            data=data,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201)
        res_json = response.get_json()
        self.assertTrue(res_json["success"])
        self.assertEqual(res_json["file_type"], "docx")

        # Verify database record
        record = get_resume(res_json["resume_id"], db_path=self.temp_db_path)
        self.assertIsNotNone(record)
        extracted = record["extracted_text"]
        self.assertIn("John Smith", extracted)
        self.assertIn("Python, Flask, SQLite", extracted)

        # Verify merged cell deduplication: merged text appears exactly once
        merged_text = "Tech Corp - Senior Software Engineer (Merged Project Info)"
        self.assertEqual(
            extracted.count(merged_text),
            1,
            "Merged cell text must not be duplicated in extraction",
        )

    def test_upload_unsupported_format(self):
        """Test rejection of unsupported file types (e.g. .txt)."""
        data = {
            "file": (io.BytesIO(b"Plain text resume contents"), "resume.txt"),
        }
        response = self.client.post(
            "/api/upload",
            data=data,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertFalse(res_json["success"])
        self.assertIn("Unsupported file format", res_json["error"])

    def test_upload_empty_zero_byte_file_and_cleanup(self):
        """Test handling of 0-byte PDF and verify file deletion from uploads/."""
        data = {
            "file": (io.BytesIO(b""), "empty_resume.pdf"),
        }
        response = self.client.post(
            "/api/upload",
            data=data,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 422)
        res_json = response.get_json()
        self.assertFalse(res_json["success"])

        # Check uploads folder is clean (no orphaned file left behind)
        files = os.listdir(self.temp_upload_folder)
        self.assertEqual(len(files), 0, f"Failed upload must not leave file in uploads/: {files}")

    def test_upload_corrupted_pdf_and_cleanup(self):
        """Test handling of corrupted PDF and verify file deletion from uploads/."""
        corrupted_bytes = b"%PDF-1.4\nCorrupted header garbage content that is invalid PDF stream"
        data = {
            "file": (io.BytesIO(corrupted_bytes), "corrupted.pdf"),
        }
        response = self.client.post(
            "/api/upload",
            data=data,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 422)
        res_json = response.get_json()
        self.assertFalse(res_json["success"])

        # Check uploads folder is clean
        files = os.listdir(self.temp_upload_folder)
        self.assertEqual(len(files), 0, f"Corrupted upload must not leave file in uploads/: {files}")

    def test_upload_corrupted_docx_and_cleanup(self):
        """Test handling of corrupted DOCX and verify file deletion from uploads/."""
        corrupted_bytes = b"PK\x03\x04Corrupted zip content for docx"
        data = {
            "file": (io.BytesIO(corrupted_bytes), "corrupted.docx"),
        }
        response = self.client.post(
            "/api/upload",
            data=data,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 422)
        res_json = response.get_json()
        self.assertFalse(res_json["success"])

        # Check uploads folder is clean
        files = os.listdir(self.temp_upload_folder)
        self.assertEqual(len(files), 0, f"Corrupted docx must not leave file in uploads/: {files}")

    def test_upload_no_file_provided(self):
        """Test request with missing file key."""
        response = self.client.post("/api/upload", data={}, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertFalse(res_json["success"])

    def test_file_size_exceeds_5mb(self):
        """Test that files exceeding 5MB are rejected with HTTP 413 and JSON error."""
        oversized_bytes = b"0" * (5500 * 1024)
        data = {
            "file": (io.BytesIO(oversized_bytes), "large_resume.pdf"),
        }
        response = self.client.post(
            "/api/upload",
            data=data,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 413)
        res_json = response.get_json()
        self.assertFalse(res_json["success"])
        self.assertIn("5 MB", res_json["error"])


if __name__ == "__main__":
    unittest.main()
