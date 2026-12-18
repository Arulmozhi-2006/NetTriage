
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "Data" / "alert_history.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS alert_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analyzed_at TEXT NOT NULL,
                evidence_id TEXT NOT NULL,
                run_id TEXT,
                window_id TEXT,
                input_data TEXT NOT NULL,
                status TEXT NOT NULL,
                review_queue TEXT,
                confidence REAL,
                supporting_alert_ids TEXT,
                missing_fields TEXT,
                invalid_fields TEXT,
                missing_request_rate_change INTEGER,
                review_reason TEXT
            )
        """)


def save_alert(record, result):
    analyzed_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO alert_history (
                analyzed_at,
                evidence_id,
                run_id,
                window_id,
                input_data,
                status,
                review_queue,
                confidence,
                supporting_alert_ids,
                missing_fields,
                invalid_fields,
                missing_request_rate_change,
                review_reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            analyzed_at,
            record.get("evidence_id", ""),
            record.get("run_id"),
            record.get("window_id"),
            json.dumps(record),
            result.get("status"),
            result.get("review_queue"),
            result.get("confidence"),
            json.dumps(result.get("supporting_alert_ids", [])),
            json.dumps(result.get("missing_fields", [])),
            json.dumps(result.get("invalid_fields", [])),
            int(bool(result.get("missing_request_rate_change", False))),
            result.get("review_reason"),
        ))

        return cursor.lastrowid


def get_alerts(search=None, status=None):
    query = "SELECT * FROM alert_history WHERE 1=1"
    parameters = []

    if search:
        query += """
            AND (
                evidence_id LIKE ?
                OR run_id LIKE ?
                OR window_id LIKE ?
            )
        """
        pattern = f"%{search}%"
        parameters.extend([pattern, pattern, pattern])

    if status and status != "All":
        query += " AND status = ?"
        parameters.append(status)

    query += " ORDER BY analyzed_at DESC, id DESC"

    with get_connection() as connection:
        return connection.execute(query, parameters).fetchall()


def get_alert_by_id(alert_id):
    with get_connection() as connection:
        return connection.execute(
            "SELECT * FROM alert_history WHERE id = ?",
            (alert_id,)
        ).fetchone()
