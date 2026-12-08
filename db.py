import os
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = os.getenv("DB_PATH", "meter_data.db")


def get_connection() -> sqlite3.Connection:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT UNIQUE,
                reading REAL,
                state TEXT,
                image_file TEXT
            )
        """)
        # Optional non-breaking column if you want to track origin later:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(readings)")}
        if "source" not in cols:
            conn.execute("ALTER TABLE readings ADD COLUMN source TEXT DEFAULT 'cv'")
        conn.commit()


def infer_state(dt_obj: datetime) -> str:
    return "Leave" if 4 <= dt_obj.hour <= 12 else "Enter"


def insert_reading(
    reading: float,
    timestamp_iso: str,
    state: str | None = None,
    image_file: str | None = None,
    source: str = "siri",
) -> int:
    dt_obj = datetime.fromisoformat(timestamp_iso)
    resolved_state = state or infer_state(dt_obj)
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO readings (timestamp, reading, state, image_file, source)
            VALUES (?, ?, ?, ?, ?)
            """,
            (dt_obj.isoformat(), float(reading), resolved_state, image_file, source),
        )
        conn.commit()
        return int(cur.lastrowid)
