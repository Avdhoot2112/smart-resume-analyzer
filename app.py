"""
app.py - Main entry point for the Smart Resume Analyzer Flask backend.
Configures server settings, initializes SQLite database, and exposes health and API endpoints.
Note: Frontend UI is omitted in Task 1 per project requirements.
"""

import os
from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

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
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB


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
        """
        Root endpoint - reports server and project status.
        Frontend UI is planned for a subsequent task.
        """
        return jsonify(
            {
                "project": "Smart Resume Analyzer with AI-Based Feedback",
                "status": "online",
                "message": "Flask backend and SQLite database initialized successfully.",
                "database": os.path.basename(app.config["DATABASE"]),
                "allowed_extensions": sorted(list(ALLOWED_EXTENSIONS)),
                "endpoints": {
                    "health": "/api/health",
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
        return jsonify({"error": "Resource not found"}), 404

    @app.errorhandler(413)
    def request_entity_too_large(error):
        return (
            jsonify(
                {
                    "error": f"File exceeds maximum allowed size ({MAX_CONTENT_LENGTH // (1024 * 1024)} MB)"
                }
            ),
            413,
        )

    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({"error": "Internal server error"}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
