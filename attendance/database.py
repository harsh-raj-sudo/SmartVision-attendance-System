import sqlite3
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).resolve().parents[1]
DB = BASE / "database" / "attendance.db"

def get_connection():
    """Create the database folder and return a connection."""
    DB.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row

    return con

def init_db():
    """Create the attendance table if it does not exist."""
    with get_connection() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                confidence REAL,
                UNIQUE(name, date)
            )
            """
        )


def mark_attendance(name, confidence):
    """
    Record a person's first attendance for the current day.

    Returns True if a new record was inserted.
    Returns False if the person already has a record today.
    """
    if not name or name.strip().lower() == "unknown":
        return False

    name = name.strip()
    now = datetime.now()

    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    init_db()

    with get_connection() as con:
        cursor = con.execute(
            """
            INSERT OR IGNORE INTO attendance
                (name, date, time, confidence)
            VALUES (?, ?, ?, ?)
            """,
            (name, date, time, float(confidence)),
        )

        return cursor.rowcount == 1


def get_attendance(limit=None):
    """Return attendance records, newest first."""
    init_db()

    query = """
        SELECT id, name, date, time, confidence
        FROM attendance
        ORDER BY date DESC, time DESC, id DESC
    """

    params = ()

    if limit is not None:
        query += " LIMIT ?"
        params = (max(0, int(limit)),)

    with get_connection() as con:
        rows = con.execute(query, params).fetchall()

    return [dict(row) for row in rows]


if __name__ == "__main__":
    init_db()
    print(f"Attendance database ready: {DB}")
    print("Existing attendance records:", len(get_attendance()))
