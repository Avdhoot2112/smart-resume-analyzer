"""
test_setup.py - Automated verification tests for Task 1:
1. SQLite database initialization and schema verification.
2. CRUD operations on resume metadata, scores, and feedback.
3. Flask app factory, test client, and endpoint status checks.
4. Analyzer module structure validation.
"""

import json
import os
import tempfile
import unittest

from app import create_app
from database import (
    delete_resume,
    get_all_resumes,
    get_db_connection,
    get_resume,
    init_db,
    save_resume_record,
    update_resume_analysis,
)
from analyzer import ResumeAnalyzer, analyzer


class TestTask1Setup(unittest.TestCase):
    def setUp(self):
        # Create a temporary database for isolation
        self.db_fd, self.temp_db_path = tempfile.mkstemp(suffix=".db")
        init_db(self.temp_db_path)

        # Set up Flask test client with test db
        self.app = create_app(
            {
                "TESTING": True,
                "DATABASE": self.temp_db_path,
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        os.close(self.db_fd)
        if os.path.exists(self.temp_db_path):
            os.remove(self.temp_db_path)

    def test_database_schema_initialization(self):
        """Verify that table 'resumes' exists with correct columns."""
        conn = get_db_connection(self.temp_db_path)
        cursor = conn.execute("PRAGMA table_info(resumes);")
        columns = {row["name"]: row["type"] for row in cursor.fetchall()}
        conn.close()

        expected_columns = [
            "id",
            "filename",
            "file_path",
            "file_type",
            "upload_timestamp",
            "extracted_text",
            "overall_score",
            "section_scores",
            "feedback",
            "status",
        ]
        for col in expected_columns:
            self.assertIn(col, columns, f"Column '{col}' should exist in resumes table")

    def test_database_crud_operations(self):
        """Verify insert, retrieve, update, and delete operations on resumes."""
        # 1. Insert
        resume_id = save_resume_record(
            filename="sample_resume.pdf",
            file_path="/uploads/sample_resume.pdf",
            file_type="pdf",
            extracted_text="Jane Doe Software Engineer Python Flask SQL",
            db_path=self.temp_db_path,
        )
        self.assertIsInstance(resume_id, int)
        self.assertGreater(resume_id, 0)

        # 2. Retrieve initial record
        record = get_resume(resume_id, db_path=self.temp_db_path)
        self.assertIsNotNone(record)
        self.assertEqual(record["filename"], "sample_resume.pdf")
        self.assertEqual(record["file_type"], "pdf")
        self.assertEqual(record["status"], "uploaded")

        # 3. Update with analysis results, scores, and feedback
        section_scores = {
            "skills": 85.0,
            "experience": 80.0,
            "education": 90.0,
            "formatting": 75.0,
        }
        feedback = [
            "Strong skills in Python and Flask.",
            "Add more quantifiable metrics to work experience.",
        ]
        updated = update_resume_analysis(
            resume_id=resume_id,
            extracted_text="Jane Doe Software Engineer Python Flask SQL (Updated)",
            overall_score=82.5,
            section_scores=section_scores,
            feedback=feedback,
            status="analyzed",
            db_path=self.temp_db_path,
        )
        self.assertTrue(updated)

        # 4. Verify updated record
        updated_record = get_resume(resume_id, db_path=self.temp_db_path)
        self.assertEqual(updated_record["overall_score"], 82.5)
        self.assertEqual(updated_record["section_scores"], section_scores)
        self.assertEqual(updated_record["feedback"], feedback)
        self.assertEqual(updated_record["status"], "analyzed")

        # 5. List resumes
        all_resumes = get_all_resumes(db_path=self.temp_db_path)
        self.assertEqual(len(all_resumes), 1)

        # 6. Delete record
        deleted = delete_resume(resume_id, db_path=self.temp_db_path)
        self.assertTrue(deleted)
        self.assertIsNone(get_resume(resume_id, db_path=self.temp_db_path))

    def test_flask_root_endpoint(self):
        """Verify Flask index endpoint returns 200 and project status JSON."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "online")
        self.assertIn("Smart Resume Analyzer", data["project"])

    def test_flask_health_endpoint(self):
        """Verify Flask /api/health endpoint reports database connectivity."""
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["database_connected"])
        self.assertTrue(data["upload_folder_ready"])

    def test_flask_resumes_api_endpoints(self):
        """Verify /api/resumes and /api/resumes/<id> work properly."""
        # Insert a record
        resume_id = save_resume_record(
            filename="cv.docx",
            file_path="/uploads/cv.docx",
            file_type="docx",
            db_path=self.temp_db_path,
        )

        # List resumes
        res = self.client.get("/api/resumes")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["count"], 1)

        # Get specific resume
        res_detail = self.client.get(f"/api/resumes/{resume_id}")
        self.assertEqual(res_detail.status_code, 200)
        self.assertEqual(res_detail.get_json()["resume"]["filename"], "cv.docx")

        # Non-existent resume
        res_404 = self.client.get("/api/resumes/99999")
        self.assertEqual(res_404.status_code, 404)

    def test_analyzer_stub_structure(self):
        """Verify ResumeAnalyzer has expected interface."""
        self.assertTrue(hasattr(analyzer, "extract_text_from_pdf"))
        self.assertTrue(hasattr(analyzer, "extract_text_from_docx"))
        self.assertTrue(hasattr(analyzer, "analyze_resume"))
        self.assertEqual(analyzer.SUPPORTED_EXTENSIONS, {".pdf", ".docx"})


if __name__ == "__main__":
    unittest.main()
