"""
test_frontend_routes.py - Automated tests for Task 4 (Module 5):
- Home page (index.html) rendering
- Dashboard page (dashboard.html) rendering with scores, radar chart, badges, text drawer
- Print-to-PDF optimizations
- Static asset serving
"""

import os
import shutil
import tempfile
import unittest

from app import create_app
from database import init_db, save_resume_record


class TestFrontendRoutes(unittest.TestCase):
    def setUp(self):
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
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_home_page_rendering(self):
        """Test GET / renders index.html with drag-and-drop dropzone and roles."""
        response = self.client.get("/", headers={"Accept": "text/html"})
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)

        # Brand & Title
        self.assertIn("Smart Resume Analyzer", html)
        self.assertIn("ATS Feedback", html)

        # Drag-and-drop & file input elements
        self.assertIn('id="dropzone"', html)
        self.assertIn('id="resumeFileInput"', html)
        self.assertIn('id="targetRole"', html)

        # Check that Tailwind CDN and Chart.js CDN are loaded (and no huge local bundles)
        self.assertIn("https://cdn.tailwindcss.com", html)
        self.assertIn("https://cdn.jsdelivr.net/npm/chart.js", html)

        # 4 roles present in select dropdown
        self.assertIn("Data Analyst", html)
        self.assertIn("Web Developer", html)
        self.assertIn("AI Engineer", html)
        self.assertIn("Cloud Engineer", html)

    def test_dashboard_page_rendering(self):
        """Test GET /dashboard/<id> renders dashboard.html with gauges, radar chart, and text drawer."""
        sample_resume_text = (
            "Vikram Singh\n"
            "Email: vikram@example.com | Phone: +91 9876501234\n"
            "LinkedIn: https://linkedin.com/in/vikram-singh\n\n"
            "EDUCATION\nB.Tech in Computer Science, Delhi Technological University (8.7 CGPA)\n\n"
            "SKILLS\nPython, SQL, Tableau, Power BI, Excel, Pandas, NumPy, Statistics, Data Visualization\n\n"
            "EXPERIENCE\nData Analyst Intern at Analytics Corp. Built automated Power BI reports and SQL ETL pipelines.\n\n"
            "PROJECTS\nCustomer Churn Predictor: Analyzed customer behavior using Python and Pandas.\n\n"
            "CERTIFICATIONS\nGoogle Data Analytics Professional Certificate.\n"
        )
        resume_id = save_resume_record(
            filename="vikram_resume.pdf",
            file_path="/uploads/vikram_resume.pdf",
            file_type="pdf",
            extracted_text=sample_resume_text,
            db_path=self.temp_db_path,
        )

        response = self.client.get(f"/dashboard/{resume_id}?role=Data+Analyst")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)

        # Candidate name & target role
        self.assertIn("Vikram Singh", html)
        self.assertIn("Data Analyst", html)

        # SVG score gauge elements
        self.assertIn('id="qualityProgressCircle"', html)
        self.assertIn('id="atsProgressCircle"', html)

        # Refinement 1: Chart.js Radar Chart canvas
        self.assertIn('id="competencyRadarChart"', html)

        # Matched and missing skill badge containers
        self.assertIn('id="matchedKeywordsContainer"', html)
        self.assertIn('id="missingKeywordsContainer"', html)
        self.assertIn("SQL", html)
        self.assertIn("Python", html)
        self.assertIn("Tableau", html)

        # Actionable feedback recommendations
        self.assertIn('id="feedbackContainer"', html)

        # Refinement 2: Extracted text & keyword highlight drawer
        self.assertIn('id="highlightedTextDisplay"', html)
        self.assertIn("<mark", html)

        # Refinement 3: Print-to-PDF button and CSS optimizations
        self.assertIn("window.print()", html)
        self.assertIn("no-print", html)
        self.assertIn("print-color-adjust: exact", html)

    def test_dashboard_invalid_id(self):
        """Test GET /dashboard/99999 returns 404."""
        response = self.client.get("/dashboard/99999")
        self.assertEqual(response.status_code, 404)

    def test_static_main_js_serving(self):
        """Verify static/js/main.js is served properly with client-side 5MB validation."""
        response = self.client.get("/static/js/main.js")
        self.assertEqual(response.status_code, 200)
        content = response.get_data(as_text=True)
        # Check client-side validation logic
        self.assertIn("MAX_FILE_SIZE = 5 * 1024 * 1024", content)
        self.assertIn("ALLOWED_EXTENSIONS", content)
        self.assertIn("validateFile", content)


if __name__ == "__main__":
    unittest.main()
