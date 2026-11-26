"""
app.py - Main entry point for the Smart Resume Analyzer Flask backend.
Modules 1-4: Upload, text extraction, 100-pt Resume Scoring, 4-Role ATS Checker, and Smart Feedback.
"""

from datetime import datetime
import os
import uuid
from flask import Flask, jsonify, request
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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"pdf", "docx"}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB limit per specification


def _safe_remove(file_path: str) -> None:
    """Safely delete a file from disk if it exists."""
    try:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
    except OSError:
        pass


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
    # Routes
    # ---------------------------------------------------------

    @app.route("/", methods=["GET"])
    def index():
        return jsonify(
            {
                "project": "Smart Resume Analyzer with AI-Based Feedback",
                "status": "online",
                "message": "Flask backend and SQLite database initialized successfully.",
                "database": os.path.basename(app.config["DATABASE"]),
                "allowed_extensions": sorted(list(ALLOWED_EXTENSIONS)),
                "max_upload_size_mb": app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024),
                "supported_roles": list(TARGET_ROLES.keys()),
                "endpoints": {
                    "health": "GET /api/health",
                    "roles": "GET /api/roles",
                    "upload": "POST /api/upload",
                    "analyze": "POST /api/analyze/<id>",
                    "list_resumes": "GET /api/resumes",
                    "resume_detail": "GET /api/resumes/<id>",
                },
            }
        )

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
        """Return the 4 predefined target roles and their required keyword taxonomies."""
        return (
            jsonify(
                {
                    "success": True,
                    "roles": TARGET_ROLES,
                    "available_roles": list(TARGET_ROLES.keys()),
                }
            ),
            200,
        )

    @app.route("/api/upload", methods=["POST"])
    def upload_resume():
        """
        Upload, extract, and optionally analyze a resume file.
        Accepts form-data:
        - file: resume file (.pdf or .docx)
        - target_role: optional role ('Data Analyst', 'Web Developer', 'AI Engineer', 'Cloud Engineer')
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

        # Extract text and run analysis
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

        # Store in SQLite database
        try:
            resume_id = save_resume_record(
                filename=original_filename,
                file_path=saved_path,
                file_type=file_ext,
                extracted_text=extracted_text,
                db_path=app.config["DATABASE"],
            )

            # Update analysis scores and feedback in DB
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
                    "overall_score": analysis_result["overall_score"],
                    "section_scores": analysis_result["section_scores"],
                    "feedback": analysis_result["feedback"],
                    "contact_info": analysis_result["contact_info"],
                    "detected_skills": analysis_result["detected_skills"],
                    "ats_analysis": analysis_result["ats_analysis"],
                    "all_roles_compatibility": analysis_result["all_roles_compatibility"],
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
        """
        Run or re-run analysis on an existing resume against a specific target role.
        Expects optional JSON: {"target_role": "Data Analyst"}.
        """
        resume = get_resume(resume_id, parse_json=True, db_path=app.config["DATABASE"])
        if not resume:
            return jsonify({"success": False, "error": f"Resume ID {resume_id} not found."}), 404

        extracted_text = resume.get("extracted_text")
        if not extracted_text:
            return jsonify({"success": False, "error": "Resume has no extracted text to analyze."}), 422

        # Extract target_role from JSON body or query param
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
            # Update database record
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
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Analysis failed: {str(e)}",
                    }
                ),
                500,
            )

        return (
            jsonify(
                {
                    "success": True,
                    "resume_id": resume_id,
                    "filename": resume["filename"],
                    "overall_score": analysis["overall_score"],
                    "section_scores": analysis["section_scores"],
                    "feedback": analysis["feedback"],
                    "contact_info": analysis["contact_info"],
                    "detected_skills": analysis["detected_skills"],
                    "ats_analysis": analysis["ats_analysis"],
                    "all_roles_compatibility": analysis["all_roles_compatibility"],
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
