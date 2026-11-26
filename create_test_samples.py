"""
create_test_samples.py - Utility script to generate realistic strong and weak resume test samples (.docx and .txt)
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)


def create_strong_resume_docx(filepath: str) -> None:
    """Generate a high-quality, comprehensive resume with all sections and ATS keywords."""
    doc = docx.Document()

    # Title / Name
    title = doc.add_heading("Aarav Mehta", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    contact = doc.add_paragraph(
        "Bengaluru, India | +91 9876543210 | aarav.mehta@example.com\n"
        "LinkedIn: https://linkedin.com/in/aarav-mehta-dev | GitHub: https://github.com/aarav-mehta"
    )
    contact.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Summary
    doc.add_heading("Professional Summary", level=2)
    doc.add_paragraph(
        "Results-oriented Full Stack Web Developer and Software Engineer with 2+ years of experience "
        "building scalable web architectures and RESTful microservices. Proficient in Python, Flask, Django, "
        "React, Node.js, and SQL, with a passion for clean code and high-performance system design."
    )

    # Technical Skills
    doc.add_heading("Technical Skills", level=2)
    doc.add_paragraph(
        "• Languages & Frameworks: Python, JavaScript, TypeScript, Flask, Django, React, Node.js, Express, HTML, CSS\n"
        "• Databases & Cloud: SQL, PostgreSQL, MongoDB, Docker, Git, Tailwind CSS, REST API\n"
        "• Concepts: Responsive Design, Microservices, CI/CD, Agile Methodology, Data Structures"
    )

    # Work Experience
    doc.add_heading("Professional Experience", level=2)
    p1 = doc.add_paragraph()
    p1.add_run("Full Stack Developer Intern | Nexus Tech Labs, Bengaluru\n").bold = True
    p1.add_run("June 2024 – Present\n").italic = True
    doc.add_paragraph(
        "• Engineered high-throughput REST APIs using Python Flask and SQL, serving over 15,000 daily active users.\n"
        "• Optimized complex database queries and indexing strategies, reducing API response latency by 38%.\n"
        "• Built dynamic, accessible UI dashboards using React, TypeScript, and Tailwind CSS, improving user retention by 22%.\n"
        "• Implemented automated CI/CD deployment pipelines using Docker and GitHub Actions, cutting release cycles by 50%."
    )

    p2 = doc.add_paragraph()
    p2.add_run("Software Development Intern | Infosys Technologies, Pune\n").bold = True
    p2.add_run("December 2023 – May 2024\n").italic = True
    doc.add_paragraph(
        "• Developed reusable frontend components with React and Node.js for an enterprise client portal.\n"
        "• Collaborated with QA teams to write unit and integration test suites, increasing code coverage to 91%."
    )

    # Projects
    doc.add_heading("Key Projects", level=2)
    doc.add_paragraph(
        "• Smart Resume Analyzer: Developed an automated resume parsing web app using Python Flask, spaCy, and SQLite. "
        "Evaluated resumes against ATS keywords and provided actionable improvement feedback with interactive visual gauges.\n"
        "• E-Commerce Microservices Engine: Designed and deployed a distributed shopping platform using React, Express, "
        "MongoDB, and Docker. Handled asynchronous order processing and payment integrations."
    )

    # Education
    doc.add_heading("Education", level=2)
    doc.add_paragraph(
        "Bachelor of Technology (B.Tech) in Computer Science & Engineering\n"
        "Indian Institute of Technology (IIT) Bombay | 2020 – 2024\n"
        "Cumulative CGPA: 8.85 / 10.0 | Relevant Coursework: Data Structures, Database Systems, Web Architectures"
    )

    # Certifications
    doc.add_heading("Certifications & Achievements", level=2)
    doc.add_paragraph(
        "• Meta Certified Frontend Developer Specialization (Coursera)\n"
        "• AWS Certified Solutions Architect – Associate\n"
        "• Winner, National Level Smart India Hackathon 2023 (1st place out of 120 teams)"
    )

    doc.save(filepath)


def create_weak_resume_docx(filepath: str) -> None:
    """Generate a low-quality, minimal resume missing key sections, contact details, and keywords."""
    doc = docx.Document()

    # Only a first name, no email, no phone, no links
    title = doc.add_heading("Rahul", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph("Looking for a job in software company.")

    # Vague skills
    doc.add_heading("Skills", level=2)
    doc.add_paragraph("Computers, MS Word, Internet, Basic Typing")

    # Vague experience with passive voice and no metrics
    doc.add_heading("Experience", level=2)
    doc.add_paragraph(
        "Worked at a local computer shop for some months. Helped with computer repair and data entry tasks."
    )

    # No proper degree or CGPA
    doc.add_heading("Education", level=2)
    doc.add_paragraph("School completed in 2022.")

    # No projects, no certifications
    doc.save(filepath)


if __name__ == "__main__":
    strong_path = os.path.join(SAMPLES_DIR, "strong_resume.docx")
    weak_path = os.path.join(SAMPLES_DIR, "weak_resume.docx")

    create_strong_resume_docx(strong_path)
    create_weak_resume_docx(weak_path)

    print(f"Generated test resumes in: {SAMPLES_DIR}")
    print(f"- Strong resume: {strong_path}")
    print(f"- Weak resume: {weak_path}")
