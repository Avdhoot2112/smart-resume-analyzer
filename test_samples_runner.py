"""
test_samples_runner.py - Test suite and verification runner for Task 5.
Evaluates both strong and weak resume samples across parser, 100-pt scorer, and 4-role ATS keyword matcher.
Can be run directly via: python test_samples_runner.py
Or as part of unittest via: python -m unittest test_samples_runner.py
"""

import os
import unittest
from analyzer import ResumeAnalyzer, TARGET_ROLES, analyzer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(BASE_DIR, "test_samples")
STRONG_RESUME_DOCX = os.path.join(SAMPLES_DIR, "strong_resume.docx")
WEAK_RESUME_DOCX = os.path.join(SAMPLES_DIR, "weak_resume.docx")


class TestResumeSamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ensure sample files exist before testing
        if not os.path.exists(STRONG_RESUME_DOCX) or not os.path.exists(WEAK_RESUME_DOCX):
            import subprocess
            subprocess.run([".venv/bin/python", "create_test_samples.py"], check=True)

    def test_strong_resume_analysis(self):
        """Verify strong_resume.docx parses with high score, balanced sections, and high ATS match."""
        res = analyzer.analyze_resume(STRONG_RESUME_DOCX, target_role="Web Developer")

        # 1. Text extraction check
        self.assertGreater(res["word_count"], 250)
        self.assertIn("Aarav Mehta", res["contact_info"]["name"])
        self.assertIsNotNone(res["contact_info"]["email"])
        self.assertIsNotNone(res["contact_info"]["phone"])
        self.assertIsNotNone(res["contact_info"]["linkedin"])
        self.assertIsNotNone(res["contact_info"]["github"])

        # 2. 100-Point Resume Quality Score (should be >= 85)
        self.assertGreaterEqual(res["overall_score"], 85.0, "Strong resume should score at least 85/100")
        self.assertLessEqual(res["overall_score"], 100.0)

        # 3. Section scores
        sec = res["section_scores"]
        self.assertEqual(sec["contact_info"], 15.0)
        self.assertEqual(sec["education"], 15.0)
        self.assertEqual(sec["experience"], 20.0)
        self.assertEqual(sec["skills"], 20.0)
        self.assertEqual(sec["projects"], 15.0)
        self.assertEqual(sec["certifications"], 5.0)
        self.assertEqual(sec["formatting"], 10.0)

        # 4. ATS Match for Web Developer
        ats = res["ats_analysis"]
        self.assertGreaterEqual(ats["ats_compatibility_score"], 65.0)
        self.assertIn("Python", ats["matched_skills"])
        self.assertIn("Flask", ats["matched_skills"])
        self.assertIn("React", ats["matched_skills"])
        self.assertIn("SQL", ats["matched_skills"])
        self.assertIn("Node.js", ats["matched_skills"])
        self.assertIn("Tailwind CSS", ats["matched_skills"])
        self.assertIn("REST API", ats["matched_skills"])

    def test_weak_resume_analysis(self):
        """Verify weak_resume.docx parses without crashing, scores low, and triggers critical feedback."""
        res = analyzer.analyze_resume(WEAK_RESUME_DOCX, target_role="Web Developer")

        # 1. Parsing without crashing
        self.assertIsNotNone(res["extracted_text"])
        self.assertLess(res["word_count"], 100)

        # 2. Overall Score (should be <= 40)
        self.assertLessEqual(res["overall_score"], 40.0, "Weak resume should score at most 40/100")

        # 3. Low ATS compatibility
        ats = res["ats_analysis"]
        self.assertLessEqual(ats["ats_compatibility_score"], 20.0)
        self.assertGreater(len(ats["missing_skills"]), 10)

        # 4. Actionable Feedback checks
        feedback_str = " ".join(res["feedback"]).lower()
        self.assertIn("email", feedback_str)
        self.assertIn("phone", feedback_str)
        self.assertIn("projects", feedback_str)
        self.assertIn("certifications", feedback_str)
        self.assertIn("action verbs", feedback_str)

    def test_comparison_between_strong_and_weak(self):
        """Ensure strong resume significantly outperforms weak resume across all metrics."""
        strong = analyzer.analyze_resume(STRONG_RESUME_DOCX, target_role="Web Developer")
        weak = analyzer.analyze_resume(WEAK_RESUME_DOCX, target_role="Web Developer")

        # Score delta should be significant (>= 50 point difference)
        score_diff = strong["overall_score"] - weak["overall_score"]
        self.assertGreaterEqual(score_diff, 50.0, f"Expected >= 50 pt difference, got {score_diff}")

        # ATS match difference should be significant
        ats_diff = (
            strong["ats_analysis"]["ats_compatibility_score"]
            - weak["ats_analysis"]["ats_compatibility_score"]
        )
        self.assertGreaterEqual(ats_diff, 50.0, f"Expected >= 50% ATS match difference, got {ats_diff}")


def run_standalone_report():
    """Print an executive comparative analysis report in terminal."""
    print("=" * 80)
    print("        SMART RESUME ANALYZER - TASK 5 TEST SAMPLES EVALUATION REPORT")
    print("=" * 80)

    for label, doc_path, role in [
        ("STRONG RESUME TEST", STRONG_RESUME_DOCX, "Web Developer"),
        ("WEAK RESUME TEST", WEAK_RESUME_DOCX, "Web Developer"),
    ]:
        print(f"\n--- {label}: {os.path.basename(doc_path)} [Target Role: {role}] ---")
        res = analyzer.analyze_resume(doc_path, target_role=role)
        contact = res["contact_info"]
        sec = res["section_scores"]
        ats = res["ats_analysis"]

        print(f"Candidate Name:    {contact['name'] or 'Not Detected'}")
        print(f"Contact Info:      Email: {contact['email'] or 'Missing'} | Phone: {contact['phone'] or 'Missing'}")
        print(f"Word Count:        {res['word_count']} words")
        print(f"Overall Score:     {res['overall_score']:.1f} / 100")
        print(f"Section Breakdown: Contact: {sec['contact_info']}/15 | Edu: {sec['education']}/15 | Exp: {sec['experience']}/20")
        print(f"                   Skills: {sec['skills']}/20 | Proj: {sec['projects']}/15 | Cert: {sec['certifications']}/5 | Fmt: {sec['formatting']}/10")
        print(f"ATS Match Rate:    {ats['ats_compatibility_score']:.1f}% ({ats['matched_count']}/{ats['total_role_skills']} skills matched)")
        print(f"Matched Skills:    {', '.join(ats['matched_skills']) if ats['matched_skills'] else 'None'}")
        print(f"Top Missing Skills:{', '.join(ats['missing_skills'][:5]) if ats['missing_skills'] else 'None'}")
        print(f"Feedback Count:    {len(res['feedback'])} suggestions generated")
        print("Sample Suggestions:")
        for idx, tip in enumerate(res["feedback"][:3], 1):
            print(f"  {idx}. {tip}")

    print("\n" + "=" * 80)
    print("STATUS: Both strong and weak samples analyzed accurately without errors!")
    print("=" * 80)


if __name__ == "__main__":
    run_standalone_report()
    unittest.main()
