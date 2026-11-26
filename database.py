"""
database.py - SQLite database management for Smart Resume Analyzer.
Handles database initialization, schema definition, and CRUD operations for resumes.
"""

import json
import os
import sqlite3
from typing import Any, Dict, List, Optional

# Default database file path in the project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "resume_analyzer.db")


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Establish a connection to the SQLite database.
    Sets row_factory to sqlite3.Row for dictionary-like column access.
    """
    target_path = db_path or DEFAULT_DB_PATH
    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """
    Initialize SQLite database schema.
    Creates the 'resumes' table and relevant indexes if they do not exist.
    """
    conn = get_db_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS resumes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    upload_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    extracted_text TEXT,
                    overall_score REAL DEFAULT 0.0,
                    section_scores TEXT,
                    feedback TEXT,
                    status TEXT DEFAULT 'uploaded'
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_resumes_upload_timestamp
                ON resumes (upload_timestamp DESC);
                """
            )
    finally:
        conn.close()


def save_resume_record(
    filename: str,
    file_path: str,
    file_type: str,
    extracted_text: Optional[str] = None,
    db_path: Optional[str] = None,
) -> int:
    """
    Insert a newly uploaded resume record into the database.
    Returns the auto-generated resume id.
    """
    conn = get_db_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO resumes (filename, file_path, file_type, extracted_text, status)
                VALUES (?, ?, ?, ?, 'uploaded');
                """,
                (filename, file_path, file_type.lower(), extracted_text),
            )
            return cursor.lastrowid
    finally:
        conn.close()


def update_resume_analysis(
    resume_id: int,
    extracted_text: Optional[str] = None,
    overall_score: float = 0.0,
    section_scores: Optional[Any] = None,
    feedback: Optional[Any] = None,
    status: str = "analyzed",
    db_path: Optional[str] = None,
) -> bool:
    """
    Update resume record with extraction results, ATS/section scores, and rule-based feedback.
    Serializes section_scores and feedback to JSON strings if passed as dict/list.
    """
    sec_scores_str = (
        json.dumps(section_scores)
        if isinstance(section_scores, (dict, list))
        else section_scores
    )
    feedback_str = (
        json.dumps(feedback)
        if isinstance(feedback, (dict, list))
        else feedback
    )

    conn = get_db_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                UPDATE resumes
                SET extracted_text = COALESCE(?, extracted_text),
                    overall_score = ?,
                    section_scores = ?,
                    feedback = ?,
                    status = ?
                WHERE id = ?;
                """,
                (
                    extracted_text,
                    overall_score,
                    sec_scores_str,
                    feedback_str,
                    status,
                    resume_id,
                ),
            )
            return cursor.rowcount > 0
    finally:
        conn.close()


def get_resume(
    resume_id: int, parse_json: bool = True, db_path: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Retrieve a single resume by its ID.
    Optionally parses JSON fields (section_scores, feedback).
    """
    conn = get_db_connection(db_path)
    try:
        cursor = conn.execute(
            """
            SELECT id, filename, file_path, file_type, upload_timestamp,
                   extracted_text, overall_score, section_scores, feedback, status
            FROM resumes
            WHERE id = ?;
            """,
            (resume_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        record = dict(row)
        if parse_json:
            for field in ("section_scores", "feedback"):
                if record.get(field):
                    try:
                        record[field] = json.loads(record[field])
                    except (json.JSONDecodeError, TypeError):
                        pass
        return record
    finally:
        conn.close()


def get_all_resumes(
    limit: int = 50, parse_json: bool = True, db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Retrieve all resumes ordered by latest upload first.
    """
    conn = get_db_connection(db_path)
    try:
        cursor = conn.execute(
            """
            SELECT id, filename, file_path, file_type, upload_timestamp,
                   extracted_text, overall_score, section_scores, feedback, status
            FROM resumes
            ORDER BY upload_timestamp DESC
            LIMIT ?;
            """,
            (limit,),
        )
        rows = cursor.fetchall()
        results = []
        for row in rows:
            record = dict(row)
            if parse_json:
                for field in ("section_scores", "feedback"):
                    if record.get(field):
                        try:
                            record[field] = json.loads(record[field])
                        except (json.JSONDecodeError, TypeError):
                            pass
            results.append(record)
        return results
    finally:
        conn.close()


def delete_resume(resume_id: int, db_path: Optional[str] = None) -> bool:
    """
    Delete a resume record from SQLite by ID.
    """
    conn = get_db_connection(db_path)
    try:
        with conn:
            cursor = conn.execute("DELETE FROM resumes WHERE id = ?;", (resume_id,))
            return cursor.rowcount > 0
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Database initialized successfully at: {DEFAULT_DB_PATH}")
