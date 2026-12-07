"""
test_optimization_and_training.py - Automated verification for the expanded keyword
taxonomy, single-pass skill extraction, offline-trained NLP role/quality models,
section segmentation hardening, and HTML highlighting safety.
"""

import os
import shutil
import tempfile
import unittest

from analyzer import ResumeAnalyzer, analyzer
from app import create_app, highlight_keywords_in_text
from database import init_db, save_resume_record
from keywords_taxonomy import (
    ACTION_VERB_LEMMAS,
    SKILL_ALIASES,
    get_all_canonical_skills,
)
from trainer import train_and_save


class TestOptimizationAndTraining(unittest.TestCase):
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

    def test_expanded_taxonomy_counts(self):
        """Verify expanded keyword, alias, and action-verb coverage."""
        self.assertGreaterEqual(len(get_all_canonical_skills()), 180)
        self.assertGreaterEqual(len(SKILL_ALIASES), 240)
        self.assertGreaterEqual(len(ACTION_VERB_LEMMAS), 250)

    def test_special_symbols_and_trailing_punctuation(self):
        """Verify C++, C#, .NET, Go, Node.js, and sentence-ending tokens extract cleanly."""
        text = (
            "Backend engineer skilled in C++, C#, .NET, Go, Node.js, and Express. "
            "Also used NextJS, GenAI, FAISS, K8s, and Snowflake."
        )
        detected = set(analyzer.extract_skills_from_text(text))
        for expected in [
            "C++", "C#", ".NET", "Go", "Node.js", "Express",
            "Next.js", "LLM", "Vector Database", "Kubernetes", "Snowflake",
        ]:
            self.assertIn(expected, detected, f"Expected '{expected}' to be detected")

    def test_adversarial_false_positive_resistance(self):
        """Verify short/ambiguous skills like R, C, Go, Git do not false-positive in prose."""
        prose = (
            "Please go to the office c/o the regional manager for vitamin c. "
            "The candidate has four years of experience in digital marketing."
        )
        detected = set(analyzer.extract_skills_from_text(prose))
        for forbidden in ["R", "C", "Go", "Git"]:
            self.assertNotIn(forbidden, detected)

    def test_section_segmentation_ignores_prose_bullets(self):
        """Verify prose bullets containing 'experience' do not falsely split sections."""
        text = (
            "Priya Nair\npriya@example.com | 9876543210\n\n"
            "SUMMARY\n"
            "3 years of experience with Python and SQL.\n\n"
            "SKILLS\n"
            "Python, SQL, Tableau\n\n"
            "EXPERIENCE\n"
            "Data Analyst at Acme Corp.\n"
        )
        sections = analyzer.extract_sections(text)
        self.assertIn("3 years of experience", sections["summary"])
        self.assertIn("Data Analyst at Acme Corp", sections["experience"])
        self.assertNotIn("3 years of experience", sections["experience"])

    def test_action_verb_lemmas_and_metric_precision(self):
        """Verify base/gerund verbs match and bare calendar years don't fake metrics."""
        no_metrics_text = (
            "Rohan Das\nrohan@example.com | 9876543210\n\n"
            "EXPERIENCE\n"
            "Software Intern (2023 - 2024)\n"
            "Architecting backend modules and optimising database queries."
        )
        sections = analyzer.extract_sections(no_metrics_text)
        impact = analyzer.extract_impact_signals(sections["experience"])
        self.assertIn("architect", impact["action_verbs"])
        self.assertIn("optimize", impact["action_verbs"])
        self.assertEqual(impact["metrics"], [], "Calendar years 2023/2024 must not count as impact metrics")

        with_metrics_text = "Reduced latency by 38% across 15k+ users and 3x faster queries."
        impact_real = analyzer.extract_impact_signals(with_metrics_text)
        self.assertGreaterEqual(len(impact_real["metrics"]), 3)

    def test_trained_model_role_prediction_and_cv_quality(self):
        """Verify trained model loads, achieves high CV accuracy, and predicts unseen roles."""
        _, metrics = train_and_save()
        self.assertGreaterEqual(metrics["cross_validation"]["role_accuracy"], 0.9)
        self.assertEqual(metrics["boundary_validation"]["failures"], [])

        fresh_analyzer = ResumeAnalyzer()
        self.assertTrue(fresh_analyzer._trained_model.loaded)

        ai_text = (
            "Neha Sharma | neha@ai.dev | +91 9876543210 | github.com/nehaai\n"
            "EDUCATION\nM.Tech AI, IIT Delhi, 9.1 CGPA\n"
            "SKILLS\nPython, PyTorch, LangChain, RAG, Hugging Face, Transformers, FastAPI, MLOps\n"
            "EXPERIENCE\nBuilt LLM retrieval pipelines reducing hallucination by 35% across 10,000+ queries.\n"
            "PROJECTS\nSemantic Search Assistant using OpenAI, FAISS, and FastAPI."
        )
        res = fresh_analyzer.analyze_resume(ai_text)
        self.assertEqual(res["ml_role_prediction"]["predicted_role"], "AI Engineer")
        self.assertGreater(res["ml_role_prediction"]["role_confidence"], 50.0)
        self.assertIn("readiness_tier", res["ml_quality_assessment"])

    def test_single_pass_html_highlighting_no_corruption(self):
        """Verify single-pass highlighter highlights aliases & never nests <mark> tags."""
        raw = "Built CSS & ReactJS UI with PostgreSQL and C++."
        highlighted = highlight_keywords_in_text(
            raw, ["CSS", "ReactJS", "React", "PostgreSQL", "SQL", "C++"]
        )
        self.assertIn("<mark", highlighted)
        self.assertEqual(highlighted.count("<mark"), 4)
        self.assertEqual(highlighted.count("</mark>"), 4)
        # Ensure 'class=' inside <mark> was never corrupted by matching 'C' or 'CSS'
        self.assertNotIn("<mark class=\"bg-emerald-400 text-slate-950 font-bold px-1 rounded\">class", highlighted)

    def test_api_model_info_and_enriched_roles(self):
        """Verify /api/model-info and enriched /api/roles endpoints."""
        res_model = self.client.get("/api/model-info")
        self.assertEqual(res_model.status_code, 200)
        m_data = res_model.get_json()
        self.assertTrue(m_data["success"])
        self.assertTrue(m_data["loaded"])
        self.assertGreater(m_data["vocab_size"], 500)

        res_roles = self.client.get("/api/roles")
        self.assertEqual(res_roles.status_code, 200)
        r_data = res_roles.get_json()
        self.assertIn("taxonomy_stats", r_data)
        self.assertGreaterEqual(r_data["taxonomy_stats"]["canonical_skills"], 180)

    def test_dashboard_displays_categorized_skills_and_ml_fit(self):
        """Verify dashboard renders ML Best Fit badge and categorized skills."""
        sample_text = (
            "Ananya Roy\nananya@cloud.dev | +91 9811122233 | github.com/ananyacloud\n\n"
            "EDUCATION\nB.Tech CS, NIT Surathkal, 8.7 CGPA\n\n"
            "SKILLS\nAWS, Docker, Kubernetes, Terraform, CI/CD, Linux, Python, Prometheus, Grafana\n\n"
            "EXPERIENCE\nCloud Intern: Automated EKS deployment pipelines cutting rollout time by 50%.\n"
        )
        rid = save_resume_record(
            filename="ananya.pdf",
            file_path="/uploads/ananya.pdf",
            file_type="pdf",
            extracted_text=sample_text,
            db_path=self.temp_db_path,
        )
        resp = self.client.get(f"/dashboard/{rid}")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_data(as_text=True)
        self.assertIn("AI Best Fit:", body)
        self.assertIn("Cross-Role Compatibility", body)
        self.assertIn("All Detected Keywords", body)


if __name__ == "__main__":
    unittest.main()
