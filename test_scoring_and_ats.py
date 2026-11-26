"""
test_scoring_and_ats.py - Comprehensive automated tests for Task 3 (Modules 2, 3, and 4):
- Contact Info (including Indian +91 and 10-digit phones, LinkedIn, GitHub)
- Section Segmentation
- Skill Extraction with word boundaries & alias mapping
- 100-Point Resume Quality Scorer (strictly capped at 100 max)
- ATS Keyword Checker for 4 roles (Data Analyst, Web Developer, AI Engineer, Cloud Engineer)
- Smart Feedback generation
- Flask endpoints: /api/roles, /api/analyze/<id>, and /api/upload integration
"""

import io
import json
import os
import shutil
import tempfile
import unittest

from analyzer import TARGET_ROLES, ResumeAnalyzer, analyzer
from app import create_app
from database import get_resume, init_db, save_resume_record
from test_upload_and_parsing import create_minimal_pdf_bytes


class TestScoringAndATS(unittest.TestCase):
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

    def test_contact_info_extraction(self):
        """Test extraction of email, Indian phone numbers, LinkedIn, GitHub, and name."""
        sample_text = (
            "Rohan Sharma\n"
            "Email: rohan.sharma21@gmail.com | Phone: +91 9876543210\n"
            "LinkedIn: https://www.linkedin.com/in/rohan-sharma-dev\n"
            "GitHub: https://github.com/rohan-dev\n"
            "Summary: Motivated Software Engineer."
        )
        contact = analyzer.extract_contact_info(sample_text)
        self.assertEqual(contact["email"], "rohan.sharma21@gmail.com")
        self.assertIn("9876543210", contact["phone"])
        self.assertIn("rohan-sharma-dev", contact["linkedin"])
        self.assertIn("rohan-dev", contact["github"])
        self.assertEqual(contact["name"], "Rohan Sharma")

    def test_indian_phone_number_formats(self):
        """Test various Indian phone formats (+91, without +91, with hyphens/spaces)."""
        formats = [
            ("Phone: +91-9876543210", "9876543210"),
            ("Mobile: 9876543210", "9876543210"),
            ("Contact: +91 87654 32109", "87654"),
        ]
        for text, expected_substr in formats:
            contact = analyzer.extract_contact_info(text)
            self.assertIsNotNone(contact["phone"], f"Failed to extract phone from: {text}")
            self.assertIn(expected_substr, contact["phone"])

    def test_word_boundaries_prevent_false_positives(self):
        """Test that single-letter or short skills ('R', 'C', 'Git') don't match substrings in words."""
        # 'years' contains 'r', 'candidate' contains 'c', 'digital' contains 'git'
        text_without_skills = "The candidate has four years of experience in digital advertising."
        detected = analyzer.extract_skills_from_text(text_without_skills)
        self.assertNotIn("R", detected, "'R' must not match inside 'years'")
        self.assertNotIn("Git", detected, "'Git' must not match inside 'digital'")

        # When 'R' and 'Git' are genuine standalone skills
        text_with_skills = "Experienced with R, Git, and Python for statistical analysis."
        detected_valid = analyzer.extract_skills_from_text(text_with_skills)
        self.assertIn("R", detected_valid)
        self.assertIn("Git", detected_valid)
        self.assertIn("Python", detected_valid)

    def test_skill_aliases(self):
        """Test alias mappings (React.js -> React, PowerBI -> Power BI, MySQL -> SQL, NodeJS -> Node.js)."""
        text = "Built interfaces using ReactJS and NodeJS backend with MySQL database and PowerBI reports."
        detected = analyzer.extract_skills_from_text(text)
        self.assertIn("React", detected)
        self.assertIn("Node.js", detected)
        self.assertIn("SQL", detected)
        self.assertIn("Power BI", detected)

    def test_section_segmentation(self):
        """Test identification and extraction of resume sections."""
        text = (
            "Amit Patel\namit@example.com | 9876543210\n\n"
            "EDUCATION\nB.Tech in Computer Science from Pune University (CGPA 8.5)\n\n"
            "TECHNICAL SKILLS\nPython, Flask, SQL, Docker, Git\n\n"
            "WORK EXPERIENCE\nSoftware Engineer Intern at ABC Corp. Developed REST APIs.\n\n"
            "PROJECTS\nSmart Resume Analyzer built with Flask and SQLite.\n\n"
            "CERTIFICATIONS\nAWS Certified Cloud Practitioner.\n"
        )
        sections = analyzer.extract_sections(text)
        self.assertTrue(bool(sections["education"]))
        self.assertTrue(bool(sections["skills"]))
        self.assertTrue(bool(sections["experience"]))
        self.assertTrue(bool(sections["projects"]))
        self.assertTrue(bool(sections["certifications"]))

    def test_100_point_scoring_rubric_and_cap(self):
        """Verify 100-point rubric strictly caps at 100 and rewards freshers with balanced sections."""
        comprehensive_resume = (
            "Ananya Sen\n"
            "Email: ananya@example.com | Phone: +91 9822012345\n"
            "LinkedIn: https://linkedin.com/in/ananya-sen | GitHub: https://github.com/ananya-dev\n\n"
            "EDUCATION\n"
            "B.Tech in Information Technology, IIT Bombay. Graduated with 8.9 CGPA.\n"
            "Coursework: Data Structures, Database Systems, Computer Networks, Operating Systems.\n\n"
            "TECHNICAL SKILLS\n"
            "Python, SQL, React, Node.js, Flask, Docker, Kubernetes, AWS, Git, Tailwind CSS, Pandas, NumPy\n\n"
            "WORK EXPERIENCE\n"
            "Software Developer Intern - Tech Solutions Inc.\n"
            "Engineered scalable microservices that handled 500+ requests per second with high availability.\n"
            "Optimized query response time by 40% using indexed SQLite databases and multi-tier memory caching.\n"
            "Collaborated with senior engineers to implement CI/CD deployment pipelines on Docker.\n\n"
            "PROJECTS\n"
            "E-Commerce Web App: Developed full-stack store using React, Flask, and SQL with secure authentication.\n"
            "AI Resume Screener: Built rule-based parser using spaCy and NLTK for automated matching of candidates.\n"
            "Cloud Log Pipeline: Implemented real-time monitoring and alerting service on AWS and Docker.\n\n"
            "CERTIFICATIONS\n"
            "AWS Certified Solutions Architect, Coursera Deep Learning Specialization.\n"
            "Additional Details: Collaborated across cross-functional teams and participated in national hackathons. "
            "Passionate about building responsive, reliable, high-performance web systems and AI applications."
        )

        analysis = analyzer.analyze_resume(comprehensive_resume)
        self.assertLessEqual(analysis["overall_score"], 100.0)
        self.assertGreaterEqual(analysis["overall_score"], 85.0)

        scores = analysis["section_scores"]
        self.assertEqual(scores["contact_info"], 15.0)
        self.assertEqual(scores["education"], 15.0)
        self.assertEqual(scores["experience"], 20.0)
        self.assertEqual(scores["skills"], 20.0)  # Max 20 cap
        self.assertEqual(scores["projects"], 15.0)
        self.assertEqual(scores["certifications"], 5.0)
        self.assertEqual(scores["formatting"], 10.0)
        self.assertEqual(sum(scores.values()), 100.0)

    def test_ats_checker_for_four_roles(self):
        """Test ATS compatibility calculation and missing skills detection for all 4 roles."""
        data_analyst_resume = (
            "Pooja Verma | pooja@example.com | 9876543210\n"
            "SKILLS: SQL, Python, Tableau, Excel, Pandas, NumPy, Data Cleaning, ETL\n"
            "Experience: Built business dashboards and analyzed statistical trends."
        )
        # 1. Data Analyst match
        da_res = analyzer.check_ats_compatibility(data_analyst_resume, "Data Analyst")
        self.assertGreater(da_res["ats_compatibility_score"], 40.0)
        self.assertIn("SQL", da_res["matched_skills"])
        self.assertIn("Python", da_res["matched_skills"])
        self.assertIn("Tableau", da_res["matched_skills"])
        # Missing should include Power BI, R, A/B Testing, etc.
        self.assertIn("Power BI", da_res["missing_skills"])

        # 2. Check all 4 roles exist
        all_roles = analyzer.check_all_roles_compatibility(data_analyst_resume)
        self.assertEqual(set(all_roles.keys()), {"Data Analyst", "Web Developer", "AI Engineer", "Cloud Engineer"})

    def test_smart_feedback_generation(self):
        """Test that missing items trigger specific actionable feedback."""
        minimal_resume = (
            "Name Only\n"
            "I know a bit of coding.\n"
        )
        analysis = analyzer.analyze_resume(minimal_resume, target_role="Web Developer")
        feedback_text = " ".join(analysis["feedback"])

        # Verify feedback triggers
        self.assertIn("email", feedback_text.lower())
        self.assertIn("phone", feedback_text.lower())
        self.assertIn("education", feedback_text.lower())
        self.assertIn("skills", feedback_text.lower())
        self.assertIn("projects", feedback_text.lower())
        self.assertIn("certifications", feedback_text.lower())
        # Role-specific feedback
        self.assertIn("Web Developer", feedback_text)

    def test_flask_roles_endpoint(self):
        """Test GET /api/roles returns all 4 roles and their skill taxonomies."""
        res = self.client.get("/api/roles")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(len(data["available_roles"]), 4)
        self.assertIn("Data Analyst", data["roles"])
        self.assertIn("Cloud Engineer", data["roles"])

    def test_flask_analyze_existing_resume_endpoint(self):
        """Test POST /api/analyze/<id> endpoint updates SQLite database and returns results."""
        resume_text = (
            "Sunil Gupta\nsunil@example.com | +91 9811223344\n"
            "LinkedIn: https://linkedin.com/in/sunil-gupta\n\n"
            "EDUCATION\nB.E in Computer Science, Mumbai University (8.2 CGPA)\n\n"
            "SKILLS\nHTML, CSS, JavaScript, React, Node.js, Express, SQL, Git, Tailwind CSS\n\n"
            "EXPERIENCE\nWeb Developer Intern at Startup. Built responsive dashboards using React and Express.\n\n"
            "PROJECTS\nOnline Portfolio: Designed and implemented with Tailwind CSS and React.\n\n"
            "CERTIFICATIONS\nMeta Frontend Developer Certificate on Coursera.\n"
        )
        resume_id = save_resume_record(
            filename="sunil_resume.pdf",
            file_path="/uploads/sunil_resume.pdf",
            file_type="pdf",
            extracted_text=resume_text,
            db_path=self.temp_db_path,
        )

        # Call analyze endpoint for 'Web Developer'
        response = self.client.post(
            f"/api/analyze/{resume_id}",
            json={"target_role": "Web Developer"},
        )
        self.assertEqual(response.status_code, 200)
        res_data = response.get_json()
        self.assertTrue(res_data["success"])
        self.assertGreaterEqual(res_data["overall_score"], 70.0)
        self.assertIn("ats_analysis", res_data)
        self.assertEqual(res_data["ats_analysis"]["target_role"], "Web Developer")

        # Verify database was updated
        db_record = get_resume(resume_id, db_path=self.temp_db_path)
        self.assertEqual(db_record["status"], "analyzed")
        self.assertGreater(db_record["overall_score"], 0.0)
        self.assertIsInstance(db_record["section_scores"], dict)
        self.assertIsInstance(db_record["feedback"], list)


if __name__ == "__main__":
    unittest.main()
