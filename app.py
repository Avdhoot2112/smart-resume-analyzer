"""
app.py - Main entry point for the Smart Resume Analyzer Flask backend.
Configures server settings, initializes SQLite database, and exposes upload and API endpoints.
Module 1: File upload and text extraction with error handling.
"""

from datetime import datetime
import os
import uuid
from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

from analyzer import (
    CorruptedFileError,
    EmptyFileError,
    UnsupportedFileFormatError,
    analyzer,
)
from database import (
    DEFAULT_DB_PATH,
    get_all_resumes,
    get_resume,
    init_db,
    save_resume_record,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"pdf", "docx"}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB limit per project specification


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

    # Base configuration
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY", "smart-resume-analyzer-dev-key"),
        UPLOAD_FOLDER=UPLOAD_FOLDER,
        MAX_CONTENT_LENGTH=MAX_CONTENT_LENGTH,
        DATABASE=DEFAULT_DB_PATH,
    )

    if test_config:
        app.config.update(test_config)

    # Ensure upload folder exists
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # Ensure SQLite tables exist
    init_db(app.config["DATABASE"])

    def allowed_file(filename: str) -> bool:
        """Check if uploaded file has an allowed extension (.pdf or .docx)."""
        return (
            "." in filename
            and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
        )

    # ---------------------------------------------------------
    # Routes
    # ---------------------------------------------------------

    @app.route("/", methods=["GET"])
    def index():
        """Root endpoint - reports server and project status."""
        return jsonify(
            {
                "project": "Smart Resume Analyzer with AI-Based Feedback",
                "status": "online",
                "message": "Flask backend and SQLite database initialized successfully.",
                "database": os.path.basename(app.config["DATABASE"]),
                "allowed_extensions": sorted(list(ALLOWED_EXTENSIONS)),
                "max_upload_size_mb": app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024),
                "endpoints": {
                    "health": "/api/health",
                    "upload": "POST /api/upload",
                    "list_resumes": "/api/resumes",
                    "resume_detail": "/api/resumes/<id>",
                },
            }
        )

    @app.route("/api/health", methods=["GET"])
    def health():
        """Health check endpoint verifying server state and database connectivity."""
        try:
            resumes = get_all_resumes(limit=1, db_path=app.config["DATABASE"])
            return (
                jsonify(
                    {
                        "status": "healthy",
                        "database_connected": True,
                        "upload_folder_ready": os.path.isdir(
                            app.config["UPLOAD_FOLDER"]
                        ),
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

    @app.route("/api/upload", methods=["POST"])
    def upload_resume():
        """
        Upload and parse a resume file (.pdf or .docx).
        1. Validates file presence, format, and size.
        2. Saves locally to uploads/ with collision-resistant naming.
        3. Extracts and normalizes text via ResumeAnalyzer.
        4. In case of error (empty, corrupted), deletes uploaded file from disk.
        5. Persists metadata and extracted text into SQLite database.
        """
        # 1. Validate file in request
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
            return (
                jsonify(
                    {"success": False, "error": "No file selected for upload."}
                ),
                400,
            )

        # 2. Validate extension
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

        # 3. Secure filename with timestamp and unique prefix to prevent collisions
        original_filename = secure_filename(file.filename)
        file_ext = original_filename.rsplit(".", 1)[1].lower()
        unique_prefix = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        saved_filename = f"{unique_prefix}_{original_filename}"
        saved_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_filename)

        try:
            file.save(saved_path)
        except Exception as e:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Failed to save uploaded file: {str(e)}",
                    }
                ),
                500,
            )

        # 4. Extract and clean text with cleanup on failure
        try:
            extracted_text = analyzer.extract_and_clean_text(saved_path)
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

        # 5. Persist record in SQLite
        try:
            resume_id = save_resume_record(
                filename=original_filename,
                file_path=saved_path,
                file_type=file_ext,
                extracted_text=extracted_text,
                db_path=app.config["DATABASE"],
            )
        except Exception as db_err:
            _safe_remove(saved_path)
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Database insertion failed: {str(db_err)}",
                    }
                ),
                500,
            )

        # 6. Response payload
        word_count = len(extracted_text.split())
        preview_length = 300
        preview = (
            extracted_text[:preview_length] + "..."
            if len(extracted_text) > preview_length
            else extracted_text
        )

        return (
            jsonify(
                {
                    "success": True,
                    "message": "Resume uploaded and parsed successfully.",
                    "resume_id": resume_id,
                    "filename": original_filename,
                    "stored_filename": saved_filename,
                    "file_type": file_ext,
                    "word_count": word_count,
                    "character_count": len(extracted_text),
                    "preview": preview,
                    "status": "uploaded",
                }
            ),
            201,
        )

    @app.route("/api/resumes", methods=["GET"])
    def list_resumes():
        """List stored resume records."""
        limit = request.args.get("limit", default=50, type=int)
        resumes = get_all_resumes(limit=limit, db_path=app.config["DATABASE"])
        return jsonify({"count": len(resumes), "resumes": resumes}), 200

    @app.route("/api/resumes/<int:resume_id>", methods=["GET"])
    def resume_detail(resume_id: int):
        """Retrieve detailed metadata, extracted text, scores, and feedback for a resume."""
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
        return (
            jsonify({"success": False, "error": "Internal server error"}),
            500,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
