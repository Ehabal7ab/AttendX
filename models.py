import sqlite3
from datetime import datetime, date
from typing import Optional, Dict, List, Tuple
import json
import logging
import os

logger = logging.getLogger(__name__)

DB_PATH = "attendance_system.db"

# Fallback daily session window
DEFAULT_SESSION_NAME = "Daily Session"
DEFAULT_SESSION_START = "00:00"
DEFAULT_SESSION_END = "23:59"


def init_database() -> bool:
    """
    Initialize the SQLite database with students and attendance tables.
    Returns True if successful.
    """
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        
        # Students table with face embeddings
        cur.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                face_embedding TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Sessions table (new) and attendance schema migration
        _ensure_sessions_table(cur)
        _ensure_attendance_schema(conn, cur)

        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"ERROR initializing database: {e}")
        return False


# ==================== SCHEMA HELPERS ====================

def _ensure_sessions_table(cur: sqlite3.Cursor) -> None:
    """Create sessions table if missing."""
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_name TEXT,
            session_date TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(session_date, start_time, end_time)
        )
        """
    )


def _ensure_attendance_schema(conn: sqlite3.Connection, cur: sqlite3.Cursor) -> None:
    """Add session_id column and adjust uniqueness to allow multiple sessions per day."""
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='attendance'")
    table_exists = cur.fetchone() is not None

    if not table_exists:
        cur.execute(
            """
            CREATE TABLE attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                date TEXT NOT NULL,
                time_in TEXT,
                time_out TEXT,
                session_id INTEGER,
                status TEXT NOT NULL DEFAULT 'present',
                FOREIGN KEY (student_id) REFERENCES students(id),
                FOREIGN KEY (session_id) REFERENCES sessions(id),
                UNIQUE(student_id, date, session_id)
            )
            """
        )
        conn.commit()
        return

    cur.execute("PRAGMA table_info(attendance)")
    columns = {row[1] for row in cur.fetchall()}

    needs_rebuild = False
    has_session_id = "session_id" in columns
    has_status = "status" in columns

    if not has_session_id:
        # Older schema: no session_id column
        needs_rebuild = True
    else:
        # Check if unique constraint covers session_id; if not, rebuild
        cur.execute("PRAGMA index_list(attendance)")
        indexes = cur.fetchall()
        has_desired_unique = False
        for idx in indexes:
            if idx[2]:  # unique flag
                cur.execute(f"PRAGMA index_info({idx[1]})")
                cols = [r[2] for r in cur.fetchall()]
                if cols == ["student_id", "date", "session_id"]:
                    has_desired_unique = True
                    break
        if not has_desired_unique:
            needs_rebuild = True

    if not has_status and not needs_rebuild:
        # Lightweight migration: add status column for existing tables
        cur.execute("ALTER TABLE attendance ADD COLUMN status TEXT NOT NULL DEFAULT 'present'")
        conn.commit()

    if needs_rebuild:
        cur.execute("ALTER TABLE attendance RENAME TO attendance_old")
        cur.execute(
            """
            CREATE TABLE attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                date TEXT NOT NULL,
                time_in TEXT,
                time_out TEXT,
                session_id INTEGER,
                status TEXT NOT NULL DEFAULT 'present',
                FOREIGN KEY (student_id) REFERENCES students(id),
                FOREIGN KEY (session_id) REFERENCES sessions(id),
                UNIQUE(student_id, date, session_id)
            )
            """
        )
        cur.execute(
            """
            INSERT INTO attendance (id, student_id, date, time_in, time_out, session_id, status)
            SELECT id, student_id, date, time_in, time_out, NULL, 'present' FROM attendance_old
            """
        )
        cur.execute("DROP TABLE attendance_old")
        conn.commit()


# ==================== STUDENT OPERATIONS ====================

def save_student(student_id: str, name: str, embedding: List[float]) -> bool:
    """
    Insert or replace a student with their face embedding.
    """
    if not student_id or not name or not embedding:
        return False
    
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        emb_text = json.dumps(embedding, separators=(",", ":"))
        
        cur.execute(
            "REPLACE INTO students (id, name, face_embedding) VALUES (?, ?, ?)",
            (student_id, name, emb_text)
        )
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"ERROR saving student: {e}")
        return False


def get_student(student_id: str) -> Optional[Dict]:
    """
    Retrieve a student by ID.
    Returns dict with id, name, face_embedding (as list).
    """
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        cur.execute("SELECT id, name, face_embedding FROM students WHERE id = ?", (student_id,))
        row = cur.fetchone()
        conn.close()
        
        if row:
            return {
                "id": row[0],
                "name": row[1],
                "face_embedding": json.loads(row[2])
            }
        return None
    except Exception as e:
        print(f"ERROR getting student: {e}")
        return None


def load_all_students() -> Dict[str, Dict]:
    """
    Load all students from database.
    Returns dict: { student_id: {"name": name, "embedding": embedding_list} }
    """
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        cur.execute("SELECT id, name, face_embedding FROM students")
        rows = cur.fetchall()
        conn.close()
        
        result = {}
        for student_id, name, emb_text in rows:
            try:
                emb = json.loads(emb_text)
                if isinstance(emb, list):
                    result[student_id] = {
                        "name": name,
                        "embedding": [float(x) for x in emb]
                    }
            except Exception:
                continue
        
        return result
    except Exception as e:
        print(f"ERROR loading students: {e}")
        return {}


# ==================== ATTENDANCE OPERATIONS ====================

def record_attendance(student_id: str, student_name: str, session_id_override: Optional[int] = None) -> Tuple[bool, str]:
    """
    Record attendance for a student with guaranteed session linkage and immediate persistence.
    - Always resolves a valid session_id (override validated, otherwise active or default daily).
    - Writes through to DB with commit and CSV backup.
    """
    try:
        now = datetime.now()
        today = now.date().isoformat()
        current_time = now.strftime("%H:%M:%S")

        session = _resolve_session(now, session_id_override)
        if session is None:
            return False, "Unable to resolve session for attendance"
        session_id = session["id"]
        session_date = today

        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()

        cur.execute("SELECT id FROM students WHERE id = ?", (student_id,))
        if not cur.fetchone():
            conn.close()
            return False, f"Student {student_id} not found in database"

        cur.execute(
            "SELECT id, time_in, time_out, status FROM attendance WHERE student_id = ? AND date = ? AND session_id = ?",
            (student_id, session_date, session_id)
        )
        existing = cur.fetchone()

        if existing:
            record_id, existing_time_in, existing_time_out, existing_status = existing

            if existing_time_in is None:
                cur.execute(
                    "UPDATE attendance SET time_in = ?, status = 'present', time_out = NULL WHERE id = ?",
                    (current_time, record_id)
                )
                conn.commit()
                conn.close()
                _append_attendance_log(student_id, student_name, session_id, session_date, current_time, None, "converted")
                return True, f"Converted absence to present for {student_name} in session '{session.get('session_name') or session_id}'"

            if existing_time_out:
                conn.close()
                return True, f"Attendance already completed for {student_name} in session '{session.get('session_name') or session_id}'"

            cur.execute(
                "UPDATE attendance SET time_out = ?, status = 'present' WHERE id = ?",
                (current_time, record_id)
            )
            conn.commit()
            conn.close()
            _append_attendance_log(student_id, student_name, session_id, session_date, existing_time_in, current_time, "time_out")
            return True, f"Updated time_out for {student_name} in session '{session.get('session_name') or session_id}'"
        else:
            cur.execute(
                "INSERT INTO attendance (student_id, date, time_in, session_id, status) VALUES (?, ?, ?, ?, 'present')",
                (student_id, session_date, current_time, session_id)
            )
            conn.commit()
            conn.close()
            _append_attendance_log(student_id, student_name, session_id, session_date, current_time, None, "time_in")
            return True, f"Recorded time_in for {student_name} in session '{session.get('session_name') or session_id}'"
            
    except Exception as e:
        print(f"ERROR recording attendance: {e}")
        return False, f"Database error: {str(e)}"


def _format_time_out(time_out_value: Optional[str], status: str) -> str:
    """Display-friendly time_out string that highlights absences."""
    if status == "absent":
        return "Absent"
    return time_out_value if time_out_value else "Not checked out"


def mark_absent_for_finished_sessions(now: Optional[datetime] = None) -> int:
    """
    For sessions that have ended today, insert an 'absent' attendance row for any
    student who never checked in. Returns the count of new absent rows inserted.
    """
    try:
        now = now or datetime.now()
        today = now.date().isoformat()
        current_time = now.strftime("%H:%M")

        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()

        # Sessions that ended today up to current time
        cur.execute(
            """
            SELECT id, session_date FROM sessions
            WHERE session_date = ? AND end_time <= ?
            """,
            (today, current_time)
        )
        ended_sessions = cur.fetchall()
        if not ended_sessions:
            conn.close()
            return 0

        # All student IDs
        cur.execute("SELECT id FROM students")
        student_ids = [row[0] for row in cur.fetchall()]
        if not student_ids:
            conn.close()
            return 0

        inserted = 0
        for session_id, session_date in ended_sessions:
            # Which students already have a row for this session?
            cur.execute(
                "SELECT student_id FROM attendance WHERE session_id = ? AND date = ?",
                (session_id, session_date)
            )
            existing = {row[0] for row in cur.fetchall()}

            missing = [sid for sid in student_ids if sid not in existing]
            for sid in missing:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO attendance (student_id, date, time_in, time_out, session_id, status)
                    VALUES (?, ?, NULL, NULL, ?, 'absent')
                    """,
                    (sid, session_date, session_id)
                )
                if cur.rowcount > 0:
                    inserted += 1

        conn.commit()
        conn.close()
        return inserted
    except Exception as exc:
        logger.error("Failed to mark absences: %s", exc)
        return 0


def get_today_attendance() -> List[Dict]:
    """
    Get all attendance records for today.
    Returns list of dicts with student info and attendance times.
    """
    try:
        today = date.today().isoformat()
        # Auto-mark absences for any sessions that have already ended today
        mark_absent_for_finished_sessions()
        
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        
        cur.execute("""
            SELECT 
                a.id,
                a.student_id,
                s.name,
                a.date,
                a.time_in,
                a.time_out,
                a.session_id,
                sess.session_name,
                sess.start_time,
                sess.end_time,
                a.status
            FROM attendance a
            JOIN students s ON a.student_id = s.id
            LEFT JOIN sessions sess ON a.session_id = sess.id
            WHERE a.date = ?
            ORDER BY a.time_in DESC
        """, (today,))
        
        rows = cur.fetchall()
        conn.close()
        
        result = []
        for row in rows:
            result.append({
                "id": row[0],
                "student_id": row[1],
                "student_name": row[2],
                "date": row[3],
                "time_in": row[4] if row[4] else "—",
                "time_out": _format_time_out(row[5], row[10]),
                "session_id": row[6],
                "session_name": row[7],
                "session_start": row[8],
                "session_end": row[9],
                "status": row[10]
            })
        
        return result
        
    except Exception as e:
        print(f"ERROR getting today's attendance: {e}")
        return []


def get_all_attendance(limit: int = 500) -> List[Dict]:
    """
    Get all attendance records (for admin viewing).
    """
    try:
        # Ensure absences are reflected before returning history
        mark_absent_for_finished_sessions()

        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        
        cur.execute("""
            SELECT 
                a.id,
                a.student_id,
                s.name,
                a.date,
                a.time_in,
                a.time_out,
                a.session_id,
                sess.session_name,
                sess.start_time,
                sess.end_time,
                a.status
            FROM attendance a
            JOIN students s ON a.student_id = s.id
            LEFT JOIN sessions sess ON a.session_id = sess.id
            ORDER BY a.date DESC, a.time_in DESC
            LIMIT ?
        """, (limit,))
        
        rows = cur.fetchall()
        conn.close()
        
        result = []
        for row in rows:
            result.append({
                "id": row[0],
                "student_id": row[1],
                "student_name": row[2],
                "date": row[3],
                "time_in": row[4] if row[4] else "—",
                "time_out": _format_time_out(row[5], row[10]),
                "session_id": row[6],
                "session_name": row[7],
                "session_start": row[8],
                "session_end": row[9],
                "status": row[10]
            })
        
        return result
        
    except Exception as e:
        print(f"ERROR getting attendance: {e}")
        return []


# ==================== SESSION OPERATIONS ====================

def create_session(session_date: str, start_time: str, end_time: str, session_name: Optional[str] = None) -> Tuple[bool, str, Optional[int]]:
    """Create a lecture session (date format YYYY-MM-DD, times HH:MM)."""
    if not session_date or not start_time or not end_time:
        return False, "Missing session fields", None
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO sessions (session_name, session_date, start_time, end_time) VALUES (?, ?, ?, ?)",
            (session_name, session_date, start_time, end_time)
        )
        session_id = cur.lastrowid
        conn.commit()
        conn.close()
        return True, "Session created", session_id
    except sqlite3.IntegrityError:
        return False, "Session already exists for that window", None
    except Exception as e:
        return False, f"Error creating session: {e}", None


def list_sessions(session_date: Optional[str] = None) -> List[Dict]:
    """List sessions, optionally filtered by date."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        if session_date:
            cur.execute(
                "SELECT id, session_name, session_date, start_time, end_time FROM sessions WHERE session_date = ? ORDER BY start_time",
                (session_date,)
            )
        else:
            cur.execute(
                "SELECT id, session_name, session_date, start_time, end_time FROM sessions ORDER BY session_date DESC, start_time"
            )
        rows = cur.fetchall()
        conn.close()
        return [
            {
                "id": r[0],
                "session_name": r[1],
                "session_date": r[2],
                "start_time": r[3],
                "end_time": r[4],
            }
            for r in rows
        ]
    except Exception:
        return []


def delete_session(session_id: int) -> Tuple[bool, str]:
    """Delete a session and any attendance entries tied to it."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()

        # Ensure session exists
        cur.execute("SELECT id FROM sessions WHERE id = ?", (session_id,))
        row = cur.fetchone()
        if not row:
            conn.close()
            return False, "Session not found"

        # Remove attendance linked to this session, then the session itself
        cur.execute("DELETE FROM attendance WHERE session_id = ?", (session_id,))
        cur.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
        conn.close()
        return True, "Session deleted"
    except Exception as exc:
        return False, f"Error deleting session: {exc}"


def delete_all_sessions() -> Tuple[bool, str, int]:
    """Delete all sessions and their linked attendance entries. Returns (success, message, count)."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()

        # Count sessions before deletion
        cur.execute("SELECT COUNT(*) FROM sessions")
        count = cur.fetchone()[0]

        # Remove attendance linked to any session, then drop all sessions
        cur.execute("DELETE FROM attendance WHERE session_id IS NOT NULL")
        cur.execute("DELETE FROM sessions")
        conn.commit()
        conn.close()
        return True, "All sessions deleted", count
    except Exception as exc:
        return False, f"Error deleting sessions: {exc}", 0


def get_active_session(now: datetime) -> Optional[Dict]:
    """Return the session that covers the current timestamp, if any."""
    try:
        session_date = now.date().isoformat()
        current_time = now.strftime("%H:%M")
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, session_name, session_date, start_time, end_time
            FROM sessions
            WHERE session_date = ? AND start_time <= ? AND end_time >= ?
            ORDER BY start_time LIMIT 1
            """,
            (session_date, current_time, current_time)
        )
        row = cur.fetchone()
        conn.close()
        if row:
            return {
                "id": row[0],
                "session_name": row[1],
                "session_date": row[2],
                "start_time": row[3],
                "end_time": row[4],
            }
        return None
    except Exception:
        return None


def _resolve_session(now: datetime, session_id_override: Optional[int]) -> Optional[Dict]:
    """Resolve a valid session record. Validate override; otherwise active; otherwise default daily session."""
    if session_id_override is not None:
        session = _get_session_by_id(session_id_override)
        if session:
            return session
        return None

    session = get_active_session(now)
    if session:
        return session

    # Fallback: ensure a default daily session exists and return it
    created = _ensure_daily_session(now.date().isoformat())
    return _get_session_by_id(created) if created else None


def _ensure_daily_session(session_date: str) -> Optional[int]:
    """Create or fetch the default daily session covering the whole day."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM sessions WHERE session_date = ? AND session_name = ?",
            (session_date, DEFAULT_SESSION_NAME)
        )
        row = cur.fetchone()
        if row:
            conn.close()
            return row[0]

        cur.execute(
            "INSERT INTO sessions (session_name, session_date, start_time, end_time) VALUES (?, ?, ?, ?)",
            (DEFAULT_SESSION_NAME, session_date, DEFAULT_SESSION_START, DEFAULT_SESSION_END)
        )
        session_id = cur.lastrowid
        conn.commit()
        conn.close()
        return session_id
    except Exception:
        return None


def _append_attendance_log(student_id: str, student_name: str, session_id: int, date_val: str, time_in: Optional[str], time_out: Optional[str], action: str) -> None:
    """Write-through CSV log for redundancy (best-effort)."""
    try:
        os.makedirs("logs", exist_ok=True)
        path = os.path.join("logs", "attendance_log.csv")
        line = f"{date_val},{time_in or ''},{time_out or ''},{student_id},{student_name},{session_id},{action}\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        return


def _get_session_by_id(session_id: Optional[int]) -> Optional[Dict]:
    """Fetch a session by id; returns None if not found."""
    if session_id is None:
        return None
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        cur.execute(
            "SELECT id, session_name, session_date, start_time, end_time FROM sessions WHERE id = ?",
            (session_id,)
        )
        row = cur.fetchone()
        conn.close()
        if row:
            return {
                "id": row[0],
                "session_name": row[1],
                "session_date": row[2],
                "start_time": row[3],
                "end_time": row[4],
            }
        return None
    except Exception:
        return None
