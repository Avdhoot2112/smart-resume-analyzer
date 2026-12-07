"""
app.py - Main entry point for the Smart Resume Analyzer Flask backend.
Modules 1-5: Ingestion, NLP parsing, 100-pt scoring, 4-role ATS checking,
offline-trained ML role & readiness scoring, smart feedback, and HTML/Tailwind dashboard.
"""

from datetime import datetime
import html
import os
import re
import uuid
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from analyzer import (
    CorruptedFileError,
    EmptyFileError,
    TARGET_ROLES,
    UnsupportedFileFormatError,
    analyzer,
)
from database import (
    DEFAULT_DB_PATH,
    get_all_resumes,
    get_resume,
    init_db,
    save_resume_record,
    update_resume_analysis,
)
from keywords_taxonomy import (
    ACTION_VERB_LEMMAS,
    SKILL_ALIASES,
    SKILL_CATEGORIES,
    get_all_canonical_skills,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"pdf", "docx"}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB limit per specification

_HL_LEFT = r"(?<![A-Za-z0-9_+#.])"
_HL_RIGHT = r"(?![A-Za-z0-9_+#])(?!\.[A-Za-z0-9])"


def _safe_remove(file_path: str) -> None:
    """Safely delete a file from disk if it exists."""
    try:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
    except OSError:
        pass


def highlight_keywords_in_text(raw_text: str, matched_keywords: list) -> str:
    """
    Safely escape HTML and highlight matched ATS keywords & aliases in a single pass
    so nested/overlapping <mark> tags never corrupt HTML output.
    """
    if not raw_text:
        return ""

    escaped = html.escape(raw_text)
    if not matched_keywords:
        return escaped

    escaped_terms = sorted(
        {html.escape(str(kw).strip()) for kw in matched_keywords if kw and str(kw).strip()},
        key=lambda s: (-len(s), s),
    )
    if not escaped_terms:
        return escaped

    alternation = "|".join(re.escape(term) for term in escaped_terms)
    pattern = re.compile(rf"{_HL_LEFT}({alternation}){_HL_RIGHT}", re.IGNORECASE)
    return pattern.sub(
        r'<mark class="bg-emerald-400 text-slate-950 font-bold px-1 rounded">\1</mark>',
        escaped,
    )


def create_app(test_config=None) -> Flask:
    """Application factory for Flask server."""
    app = Flask(
        __name__,
        template_folder=os.path.join(BASE_DIR, "templates"),
        static_folder=os.path.join(BASE_DIR, "static"),
    )

    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY", "smart-resume-analyzer-dev-key"),
        UPLOAD_FOLDER=UPLOAD_FOLDER,
        MAX_CONTENT_LENGTH=MAX_CONTENT_LENGTH,
        DATABASE=DEFAULT_DB_PATH,
    )

    if test_config:
        app.config.update(test_config)

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    init_db(app.config["DATABASE"])

    def allowed_file(filename: str) -> bool:
        return (
            "." in filename
            and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
        )

    # ---------------------------------------------------------
    # Frontend Page Routes (Module 5)
    # ---------------------------------------------------------

    @app.route("/", methods=["GET"])
    def home():
        """Home page with drag-and-drop resume upload form and role selector."""
        accepts_html = "text/html" in request.accept_mimetypes
        if (
            not accepts_html
            or request.headers.get("Accept") == "application/json"
            or request.args.get("format") == "json"
        ):
            return jsonify(
                {
                    "project": "Smart Resume Analyzer with AI-Based Feedback",
                    "status": "online",
                    "message": "Flask backend and SQLite database initialized successfully.",
                    "database": os.path.basename(app.config["DATABASE"]),
                    "allowed_extensions": sorted(list(ALLOWED_EXTENSIONS)),
                    "supported_roles": list(TARGET_ROLES.keys()),
                    "taxonomy_stats": {
                        "canonical_skills": len(get_all_canonical_skills()),
                        "aliases": len(SKILL_ALIASES),
                        "action_verbs": len(ACTION_VERB_LEMMAS),
                    },
                    "endpoints": {
                        "health": "/api/health",
                        "roles": "/api/roles",
                        "model_info": "/api/model-info",
                        "upload": "/api/upload",
                        "analyze": "/api/analyze/<id>",
                        "list_resumes": "/api/resumes",
                        "resume_detail": "/api/resumes/<id>",
                    },
                }
            )

        roles_list = list(TARGET_ROLES.keys())
        recent_resumes = get_all_resumes(limit=5, db_path=app.config["DATABASE"])
        return render_template(
            "index.html",
            roles=roles_list,
            roles_data=TARGET_ROLES,
            recent_resumes=recent_resumes,
            total_keywords=len(get_all_canonical_skills()),
            total_aliases=len(SKILL_ALIASES),
        )

    @app.route("/dashboard/<int:resume_id>", methods=["GET"])
    def dashboard(resume_id: int):
        """Interactive Results Dashboard displaying scores, gauges, radar chart, and feedback."""
        resume = get_resume(resume_id, parse_json=True, db_path=app.config["DATABASE"])
        if not resume:
            return (
                render_template(
                    "index.html",
                    roles=list(TARGET_ROLES.keys()),
                    roles_data=TARGET_ROLES,
                    recent_resumes=[],
                    total_keywords=len(get_all_canonical_skills()),
                    total_aliases=len(SKILL_ALIASES),
                    error=f"Resume #{resume_id} not found.",
                ),
                404,
            )

        extracted_text = resume.get("extracted_text") or ""
        requested_role = request.args.get("role") or request.args.get("target_role")
        target_role = requested_role if requested_role in TARGET_ROLES else None

        # Run complete analysis (if no role passed, picks best-matching role automatically)
        analysis = analyzer.analyze_resume(extracted_text, target_role=target_role)
        resolved_role = analysis["ats_analysis"]["target_role"]

        # Highlight matched skills and aliases in raw text
        highlight_terms = analysis.get("ats_analysis", {}).get(
            "matched_surface_terms"
        ) or analysis.get("ats_analysis", {}).get("matched_skills", [])
        highlighted = highlight_keywords_in_text(extracted_text, highlight_terms)

        return render_template(
            "dashboard.html",
            resume=resume,
            analysis=analysis,
            target_role=resolved_role,
            available_roles=list(TARGET_ROLES.keys()),
            highlighted_text=highlighted,
        )

    # ---------------------------------------------------------
    # REST API Endpoints
    # ---------------------------------------------------------

    @app.route("/api/health", methods=["GET"])
    def health():
        try:
            get_all_resumes(limit=1, db_path=app.config["DATABASE"])
            return (
                jsonify(
                    {
                        "status": "healthy",
                        "database_connected": True,
                        "upload_folder_ready": os.path.isdir(
                            app.config["UPLOAD_FOLDER"]
                        ),
                        "supported_roles": list(TARGET_ROLES.keys()),
                        "trained_model_loaded": analyzer._trained_model.loaded,
                    }
                ),
                200,
            )
        except Exception as e:
            return (
                jsonify(
                    {
                        "status": "unhealthy",
                        "database_connected": False,
                        "error": str(e),
                    }
                ),
                500,
            )

    @app.route("/api/roles", methods=["GET"])
    def get_supported_roles():
        """Return the 4 predefined target roles and expanded keyword taxonomies."""
        return (
            jsonify(
                {
                    "success": True,
                    "roles": TARGET_ROLES,
                    "available_roles": list(TARGET_ROLES.keys()),
                    "taxonomy_stats": {
                        "canonical_skills": len(get_all_canonical_skills()),
                        "aliases": len(SKILL_ALIASES),
                        "action_verbs": len(ACTION_VERB_LEMMAS),
                        "categories": {
                            cat: len(skills) for cat, skills in SKILL_CATEGORIES.items()
                        },
                    },
                }
            ),
            200,
        )

    @app.route("/api/model-info", methods=["GET"])
    def model_info():
        """Return metadata & cross-validation metrics for the offline-trained NLP model."""
        tm = analyzer._trained_model
        return (
            jsonify(
                {
                    "success": True,
                    "loaded": tm.loaded,
                    "vocab_size": len(tm.vocab),
                    "roles": tm.roles,
                    "metadata": tm.metadata,
                }
            ),
            200,
        )

    @app.route("/api/upload", methods=["POST"])
    def upload_resume():
        """
        Upload, extract, and analyze a resume file (.pdf or .docx).
        Accepts multipart/form-data:
        - file: resume document
        - target_role: optional role string
        """
        if "file" not in request.files:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "No file part in the request. Please provide a file with key 'file'.",
                    }
                ),
                400,
            )

        file = request.files["file"]
        if not file or file.filename.strip() == "":
            return jsonify({"success": False, "error": "No file selected for upload."}), 400

        if not allowed_file(file.filename):
            allowed_list = ", ".join(f".{ext}" for ext in sorted(ALLOWED_EXTENSIONS))
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Unsupported file format. Only {allowed_list} files are accepted.",
                    }
                ),
                400,
            )

        original_filename = secure_filename(file.filename)
        file_ext = original_filename.rsplit(".", 1)[1].lower()
        unique_prefix = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        saved_filename = f"{unique_prefix}_{original_filename}"
        saved_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_filename)

        try:
            file.save(saved_path)
        except Exception as e:
            return jsonify({"success": False, "error": f"Failed to save uploaded file: {str(e)}"}), 500

        target_role = request.form.get("target_role")
        if target_role and target_role not in TARGET_ROLES:
            _safe_remove(saved_path)
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Invalid target_role '{target_role}'. Allowed: {list(TARGET_ROLES.keys())}",
                    }
                ),
                400,
            )

        try:
            analysis_result = analyzer.analyze_resume(saved_path, target_role=target_role)
            extracted_text = analysis_result["extracted_text"]
        except UnsupportedFileFormatError as uf:
            _safe_remove(saved_path)
            return jsonify({"success": False, "error": str(uf)}), 400
        except EmptyFileError as ef:
            _safe_remove(saved_path)
            return jsonify({"success": False, "error": str(ef)}), 422
        except CorruptedFileError as cf:
            _safe_remove(saved_path)
            return jsonify({"success": False, "error": str(cf)}), 422
        except Exception as e:
            _safe_remove(saved_path)
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Unexpected error during resume parsing: {str(e)}",
                    }
                ),
                500,
            )

        try:
            resume_id = save_resume_record(
                filename=original_filename,
                file_path=saved_path,
                file_type=file_ext,
                extracted_text=extracted_text,
                db_path=app.config["DATABASE"],
            )

            update_resume_analysis(
                resume_id=resume_id,
                extracted_text=extracted_text,
                overall_score=analysis_result["overall_score"],
                section_scores=analysis_result["section_scores"],
                feedback=analysis_result["feedback"],
                status="analyzed",
                db_path=app.config["DATABASE"],
            )
        except Exception as db_err:
            _safe_remove(saved_path)
            return jsonify({"success": False, "error": f"Database insertion failed: {str(db_err)}"}), 500

        preview = (
            extracted_text[:300] + "..."
            if len(extracted_text) > 300
            else extracted_text
        )

        return (
            jsonify(
                {
                    "success": True,
                    "message": "Resume uploaded and analyzed successfully.",
                    "resume_id": resume_id,
                    "filename": original_filename,
                    "file_type": file_ext,
                    "target_role": target_role or analysis_result["ats_analysis"]["target_role"],
                    "overall_score": analysis_result["overall_score"],
                    "section_scores": analysis_result["section_scores"],
                    "feedback": analysis_result["feedback"],
                    "contact_info": analysis_result["contact_info"],
                    "detected_skills": analysis_result["detected_skills"],
                    "skill_categories": analysis_result["skill_categories"],
                    "detected_soft_skills": analysis_result["detected_soft_skills"],
                    "impact_signals": analysis_result["impact_signals"],
                    "ats_analysis": analysis_result["ats_analysis"],
                    "all_roles_compatibility": analysis_result["all_roles_compatibility"],
                    "ml_role_prediction": analysis_result["ml_role_prediction"],
                    "ml_quality_assessment": analysis_result["ml_quality_assessment"],
                    "word_count": analysis_result["word_count"],
                    "character_count": analysis_result["character_count"],
                    "preview": preview,
                    "status": "analyzed",
                }
            ),
            201,
        )

    @app.route("/api/analyze/<int:resume_id>", methods=["POST"])
    def analyze_resume_endpoint(resume_id: int):
        resume = get_resume(resume_id, parse_json=True, db_path=app.config["DATABASE"])
        if not resume:
            return jsonify({"success": False, "error": f"Resume ID {resume_id} not found."}), 404

        extracted_text = resume.get("extracted_text")
        if not extracted_text:
            return jsonify({"success": False, "error": "Resume has no extracted text to analyze."}), 422

        data = request.get_json(silent=True) or {}
        target_role = data.get("target_role") or request.args.get("target_role")

        if target_role and target_role not in TARGET_ROLES:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Invalid target_role '{target_role}'. Allowed: {list(TARGET_ROLES.keys())}",
                    }
                ),
                400,
            )

        try:
            analysis = analyzer.analyze_resume(extracted_text, target_role=target_role)
            update_resume_analysis(
                resume_id=resume_id,
                extracted_text=extracted_text,
                overall_score=analysis["overall_score"],
                section_scores=analysis["section_scores"],
                feedback=analysis["feedback"],
                status="analyzed",
                db_path=app.config["DATABASE"],
            )
        except Exception as e:
            return jsonify({"success": False, "error": f"Analysis failed: {str(e)}"}), 500

        return (
            jsonify(
                {
                    "success": True,
                    "resume_id": resume_id,
                    "filename": resume["filename"],
                    "target_role": target_role or analysis["ats_analysis"]["target_role"],
                    "overall_score": analysis["overall_score"],
                    "section_scores": analysis["section_scores"],
                    "feedback": analysis["feedback"],
                    "contact_info": analysis["contact_info"],
                    "detected_skills": analysis["detected_skills"],
                    "skill_categories": analysis["skill_categories"],
                    "detected_soft_skills": analysis["detected_soft_skills"],
                    "impact_signals": analysis["impact_signals"],
                    "ats_analysis": analysis["ats_analysis"],
                    "all_roles_compatibility": analysis["all_roles_compatibility"],
                    "ml_role_prediction": analysis["ml_role_prediction"],
                    "ml_quality_assessment": analysis["ml_quality_assessment"],
                    "word_count": analysis["word_count"],
                    "character_count": analysis["character_count"],
                    "status": "analyzed",
                }
            ),
            200,
        )

    @app.route("/api/resumes", methods=["GET"])
    def list_resumes():
        limit = request.args.get("limit", default=50, type=int)
        resumes = get_all_resumes(limit=limit, db_path=app.config["DATABASE"])
        return jsonify({"count": len(resumes), "resumes": resumes}), 200

    @app.route("/api/resumes/<int:resume_id>", methods=["GET"])
    def resume_detail(resume_id: int):
        resume = get_resume(resume_id, db_path=app.config["DATABASE"])
        if not resume:
            return jsonify({"error": f"Resume with ID {resume_id} not found."}), 404
        return jsonify({"resume": resume}), 200

    # ---------------------------------------------------------
    # Error Handlers
    # ---------------------------------------------------------

    @app.errorhandler(404)
    def not_found(error):
        if request.accept_mimetypes.accept_html and not request.path.startswith("/api/"):
            return (
                render_template(
                    "index.html",
                    roles=list(TARGET_ROLES.keys()),
                    roles_data=TARGET_ROLES,
                    recent_resumes=[],
                    total_keywords=len(get_all_canonical_skills()),
                    total_aliases=len(SKILL_ALIASES),
                    error="Page not found.",
                ),
                404,
            )
        return jsonify({"success": False, "error": "Resource not found"}), 404

    @app.errorhandler(413)
    def request_entity_too_large(error):
        max_mb = app.config.get("MAX_CONTENT_LENGTH", MAX_CONTENT_LENGTH) // (
            1024 * 1024
        )
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"File exceeds maximum allowed size of {max_mb} MB.",
                }
            ),
            413,
        )

    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({"success": False, "error": "Internal server error"}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
