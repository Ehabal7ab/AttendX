"""
Student Analytics Engine for AttendX Teacher Insight Dashboard.

Provides:
- JSON-based analytics storage per student
- Automatic pattern detection (absences, lateness, trends)
- Smart alert generation with priority levels
- Teacher recommendation engine
- Real-time recognition event feed
- Class-level aggregate statistics
"""

import json
import os
import sqlite3
import threading
import logging
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional, Tuple
from collections import deque

logger = logging.getLogger(__name__)

ANALYTICS_FILE = "student_analytics.json"
DB_PATH = "attendance_system.db"

# Alert priority levels
ALERT_CRITICAL = "critical"      # 🚨
ALERT_WARNING = "warning"        # ⚠️
ALERT_SUGGESTION = "suggestion"  # 💡
ALERT_POSITIVE = "positive"      # 🎯

ALERT_ICONS = {
    ALERT_CRITICAL: "\U0001f6a8",
    ALERT_WARNING: "\u26a0\ufe0f",
    ALERT_SUGGESTION: "\U0001f4a1",
    ALERT_POSITIVE: "\U0001f3af",
}

# Thresholds for alert generation
CONSECUTIVE_ABSENCE_CRITICAL = 3
CONSECUTIVE_ABSENCE_WARNING = 2
LATENESS_CHRONIC_MINUTES = 10
ATTENDANCE_RATE_WARNING = 75
ATTENDANCE_RATE_CRITICAL = 60
GRADE_DROP_WARNING = 10
PERFECT_ATTENDANCE_STREAK = 10


class RecognitionFeed:
    """Thread-safe real-time feed of recognition events."""

    def __init__(self, max_events: int = 200):
        self._events: deque = deque(maxlen=max_events)
        self._lock = threading.Lock()
        self._counter = 0

    def add_event(self, student_id: str, student_name: str,
                  event_type: str = "check_in", extra: Optional[Dict] = None) -> Dict:
        """Add a recognition event and return it."""
        with self._lock:
            self._counter += 1
            event = {
                "id": self._counter,
                "student_id": student_id,
                "student_name": student_name,
                "event_type": event_type,
                "timestamp": datetime.now().isoformat(),
                "time_display": datetime.now().strftime("%H:%M:%S"),
                "extra": extra or {},
            }
            self._events.appendleft(event)
            return event

    def get_events(self, limit: int = 50, since_id: int = 0) -> List[Dict]:
        """Return recent events, optionally only those newer than since_id."""
        with self._lock:
            if since_id > 0:
                return [e for e in self._events if e["id"] > since_id][:limit]
            return list(self._events)[:limit]

    def clear(self):
        with self._lock:
            self._events.clear()
            self._counter = 0


# Module-level singleton
recognition_feed = RecognitionFeed()


class StudentAnalyticsEngine:
    """Core analytics engine managing per-student insights and class stats."""

    def __init__(self, analytics_path: str = ANALYTICS_FILE, db_path: str = DB_PATH):
        self.analytics_path = analytics_path
        self.db_path = db_path
        self._lock = threading.Lock()
        self._data: Dict[str, Dict] = {}
        self._load()

    # ─── Persistence ────────────────────────────────────────────────────

    def _load(self):
        """Load analytics JSON from disk."""
        if os.path.exists(self.analytics_path):
            try:
                with open(self.analytics_path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception as exc:
                logger.error("Failed to load analytics: %s", exc)
                self._data = {}
        else:
            self._data = {}

    def _save(self):
        """Persist analytics JSON to disk (best-effort)."""
        try:
            with open(self.analytics_path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2, ensure_ascii=False)
        except Exception as exc:
            logger.error("Failed to save analytics: %s", exc)

    # ─── Student Profile ────────────────────────────────────────────────

    def _ensure_profile(self, student_id: str, student_name: str = "") -> Dict:
        """Get or create a student analytics profile."""
        if student_id not in self._data:
            self._data[student_id] = {
                "name": student_name,
                "attendance": {
                    "monthly_rate": 100,
                    "absences_this_month": 0,
                    "avg_late_minutes": 0,
                    "last_absence": None,
                    "total_days_present": 0,
                    "total_days_absent": 0,
                    "current_streak": 0,
                    "best_streak": 0,
                    "consecutive_absences": 0,
                },
                "academic": {
                    "overall_grade": None,
                    "trend": "stable",
                    "weak_subjects": [],
                    "strong_subjects": [],
                    "grade_history": [],
                },
                "alerts": [],
                "teacher_notes": "",
                "interventions": [],
                "last_seen": None,
                "first_registered": datetime.now().isoformat(),
            }
        profile = self._data[student_id]
        if student_name and profile.get("name") != student_name:
            profile["name"] = student_name
        return profile

    def get_student_analytics(self, student_id: str) -> Optional[Dict]:
        """Return full analytics for a student, computing live stats from DB."""
        with self._lock:
            profile = self._data.get(student_id)
            if profile is None:
                # Try to build from DB
                profile = self._build_profile_from_db(student_id)
            if profile is None:
                return None
            # Augment with live computed stats
            profile["attendance"] = self._compute_attendance_stats(student_id, profile)
            profile["alerts"] = self._generate_alerts(student_id, profile)
            profile["recommendations"] = self._generate_recommendations(student_id, profile)
            self._save()
            return profile

    def get_all_profiles(self) -> Dict[str, Dict]:
        """Return all student analytics profiles."""
        with self._lock:
            return dict(self._data)

    # ─── Event Processing ───────────────────────────────────────────────

    def on_student_recognized(self, student_id: str, student_name: str,
                              check_in_time: Optional[str] = None) -> Dict:
        """
        Called when a student is recognized by the camera.
        Updates analytics, generates alerts, returns quick insight summary.
        """
        with self._lock:
            profile = self._ensure_profile(student_id, student_name)

            now = datetime.now()
            profile["last_seen"] = now.isoformat()

            # Recompute attendance from DB
            profile["attendance"] = self._compute_attendance_stats(student_id, profile)

            # Check lateness
            late_minutes = 0
            if check_in_time:
                try:
                    # Assume session starts at the earliest session start today
                    session_start = self._get_session_start_today()
                    if session_start:
                        start_dt = datetime.strptime(session_start, "%H:%M")
                        check_dt = datetime.strptime(check_in_time[:5], "%H:%M")
                        diff = (check_dt - start_dt).total_seconds() / 60
                        if diff > 0:
                            late_minutes = int(diff)
                except Exception:
                    pass

            # Generate alerts
            profile["alerts"] = self._generate_alerts(student_id, profile)
            recommendations = self._generate_recommendations(student_id, profile)
            profile["recommendations"] = recommendations

            self._save()

            # Build quick overlay summary
            att = profile["attendance"]
            top_alert = profile["alerts"][0] if profile["alerts"] else None
            top_rec = recommendations[0] if recommendations else None

            summary = {
                "student_id": student_id,
                "student_name": student_name,
                "check_in_time": check_in_time or now.strftime("%H:%M:%S"),
                "monthly_rate": att.get("monthly_rate", 0),
                "avg_late_minutes": att.get("avg_late_minutes", 0),
                "overall_grade": profile.get("academic", {}).get("overall_grade"),
                "current_streak": att.get("current_streak", 0),
                "late_minutes": late_minutes,
                "top_alert": top_alert,
                "top_recommendation": top_rec,
                "alerts_count": len(profile.get("alerts", [])),
                "trend": profile.get("academic", {}).get("trend", "stable"),
            }

            # Push to live feed
            recognition_feed.add_event(
                student_id, student_name, "check_in",
                extra={
                    "monthly_rate": att.get("monthly_rate", 0),
                    "avg_late": att.get("avg_late_minutes", 0),
                    "grade": profile.get("academic", {}).get("overall_grade"),
                    "alert": top_alert.get("message") if top_alert else None,
                    "alert_type": top_alert.get("type") if top_alert else None,
                    "streak": att.get("current_streak", 0),
                }
            )

            return summary

    # ─── Attendance Statistics (computed live from DB) ───────────────────

    def _compute_attendance_stats(self, student_id: str, profile: Dict) -> Dict:
        """Compute attendance metrics from the SQLite database."""
        att = profile.get("attendance", {})
        try:
            conn = sqlite3.connect(self.db_path, timeout=5)
            cur = conn.cursor()
            today = date.today()
            month_start = today.replace(day=1).isoformat()
            today_iso = today.isoformat()

            # Monthly attendance
            cur.execute(
                "SELECT COUNT(*) FROM attendance WHERE student_id = ? AND date >= ? AND status = 'present'",
                (student_id, month_start),
            )
            present_this_month = cur.fetchone()[0]

            cur.execute(
                "SELECT COUNT(*) FROM attendance WHERE student_id = ? AND date >= ? AND status = 'absent'",
                (student_id, month_start),
            )
            absent_this_month = cur.fetchone()[0]

            total_month = present_this_month + absent_this_month
            monthly_rate = round((present_this_month / total_month * 100) if total_month > 0 else 100)

            # All-time counts
            cur.execute(
                "SELECT COUNT(*) FROM attendance WHERE student_id = ? AND status = 'present'",
                (student_id,),
            )
            total_present = cur.fetchone()[0]

            cur.execute(
                "SELECT COUNT(*) FROM attendance WHERE student_id = ? AND status = 'absent'",
                (student_id,),
            )
            total_absent = cur.fetchone()[0]

            # Last absence date
            cur.execute(
                "SELECT date FROM attendance WHERE student_id = ? AND status = 'absent' ORDER BY date DESC LIMIT 1",
                (student_id,),
            )
            row = cur.fetchone()
            last_absence = row[0] if row else att.get("last_absence")

            # Consecutive absences (most recent streak)
            cur.execute(
                "SELECT date, status FROM attendance WHERE student_id = ? ORDER BY date DESC LIMIT 30",
                (student_id,),
            )
            rows = cur.fetchall()
            consecutive_absences = 0
            for r in rows:
                if r[1] == "absent":
                    consecutive_absences += 1
                else:
                    break

            # Current presence streak
            current_streak = 0
            for r in rows:
                if r[1] == "present":
                    current_streak += 1
                else:
                    break

            # Average lateness from time_in data (compared to session start)
            avg_late = self._compute_avg_lateness(cur, student_id)

            conn.close()

            att_updated = {
                "monthly_rate": monthly_rate,
                "absences_this_month": absent_this_month,
                "avg_late_minutes": avg_late,
                "last_absence": last_absence,
                "total_days_present": total_present,
                "total_days_absent": total_absent,
                "current_streak": current_streak,
                "best_streak": max(att.get("best_streak", 0), current_streak),
                "consecutive_absences": consecutive_absences,
            }
            return att_updated

        except Exception as exc:
            logger.error("Error computing attendance stats for %s: %s", student_id, exc)
            return att

    def _compute_avg_lateness(self, cur: sqlite3.Cursor, student_id: str) -> int:
        """Compute average late minutes based on time_in vs session start_time."""
        try:
            cur.execute(
                """
                SELECT a.time_in, s.start_time
                FROM attendance a
                LEFT JOIN sessions s ON a.session_id = s.id
                WHERE a.student_id = ? AND a.time_in IS NOT NULL AND s.start_time IS NOT NULL
                ORDER BY a.date DESC LIMIT 30
                """,
                (student_id,),
            )
            rows = cur.fetchall()
            if not rows:
                return 0

            total_late = 0
            late_count = 0
            for time_in, start_time in rows:
                try:
                    t_in = datetime.strptime(time_in[:5], "%H:%M")
                    t_start = datetime.strptime(start_time[:5], "%H:%M")
                    diff = (t_in - t_start).total_seconds() / 60
                    if diff > 1:  # more than 1 min late
                        total_late += diff
                        late_count += 1
                except Exception:
                    continue

            return round(total_late / late_count) if late_count > 0 else 0
        except Exception:
            return 0

    def _get_session_start_today(self) -> Optional[str]:
        """Get the earliest session start time for today."""
        try:
            conn = sqlite3.connect(self.db_path, timeout=5)
            cur = conn.cursor()
            today = date.today().isoformat()
            cur.execute(
                "SELECT start_time FROM sessions WHERE session_date = ? ORDER BY start_time LIMIT 1",
                (today,),
            )
            row = cur.fetchone()
            conn.close()
            return row[0] if row else None
        except Exception:
            return None

    # ─── Alert Generation ───────────────────────────────────────────────

    def _generate_alerts(self, student_id: str, profile: Dict) -> List[Dict]:
        """Generate prioritized alerts based on patterns."""
        alerts: List[Dict] = []
        att = profile.get("attendance", {})
        academic = profile.get("academic", {})

        # Critical: Multiple consecutive absences
        consec = att.get("consecutive_absences", 0)
        if consec >= CONSECUTIVE_ABSENCE_CRITICAL:
            alerts.append({
                "type": ALERT_CRITICAL,
                "icon": ALERT_ICONS[ALERT_CRITICAL],
                "message": f"{consec} consecutive absences — immediate attention needed",
                "priority": 1,
            })
        elif consec >= CONSECUTIVE_ABSENCE_WARNING:
            alerts.append({
                "type": ALERT_WARNING,
                "icon": ALERT_ICONS[ALERT_WARNING],
                "message": f"Missed {consec} consecutive days recently",
                "priority": 2,
            })

        # Critical: Very low attendance rate
        rate = att.get("monthly_rate", 100)
        if rate <= ATTENDANCE_RATE_CRITICAL:
            alerts.append({
                "type": ALERT_CRITICAL,
                "icon": ALERT_ICONS[ALERT_CRITICAL],
                "message": f"Monthly attendance critically low at {rate}%",
                "priority": 1,
            })
        elif rate <= ATTENDANCE_RATE_WARNING:
            alerts.append({
                "type": ALERT_WARNING,
                "icon": ALERT_ICONS[ALERT_WARNING],
                "message": f"Monthly attendance below target at {rate}%",
                "priority": 2,
            })

        # Warning: Chronic lateness
        avg_late = att.get("avg_late_minutes", 0)
        if avg_late >= LATENESS_CHRONIC_MINUTES:
            alerts.append({
                "type": ALERT_WARNING,
                "icon": ALERT_ICONS[ALERT_WARNING],
                "message": f"Chronically late — average {avg_late} min behind schedule",
                "priority": 2,
            })

        # Warning: Grade decline
        trend = academic.get("trend", "stable")
        if trend == "declining":
            grade = academic.get("overall_grade")
            msg = "Academic performance declining"
            if grade is not None:
                msg += f" (current grade: {grade}%)"
            alerts.append({
                "type": ALERT_WARNING,
                "icon": ALERT_ICONS[ALERT_WARNING],
                "message": msg,
                "priority": 2,
            })

        # Positive: Perfect attendance streak
        streak = att.get("current_streak", 0)
        if streak >= PERFECT_ATTENDANCE_STREAK:
            alerts.append({
                "type": ALERT_POSITIVE,
                "icon": ALERT_ICONS[ALERT_POSITIVE],
                "message": f"Outstanding! {streak}-day perfect attendance streak",
                "priority": 4,
            })
        elif streak >= 5:
            alerts.append({
                "type": ALERT_POSITIVE,
                "icon": ALERT_ICONS[ALERT_POSITIVE],
                "message": f"Good attendance — {streak} days in a row",
                "priority": 4,
            })

        # Positive: Improving trend
        if trend == "improving":
            alerts.append({
                "type": ALERT_POSITIVE,
                "icon": ALERT_ICONS[ALERT_POSITIVE],
                "message": "Academic performance is improving — keep it up!",
                "priority": 4,
            })

        # Positive: High attendance
        if rate >= 95 and att.get("total_days_present", 0) > 5:
            alerts.append({
                "type": ALERT_POSITIVE,
                "icon": ALERT_ICONS[ALERT_POSITIVE],
                "message": f"Excellent attendance record at {rate}%",
                "priority": 4,
            })

        # Sort by priority (critical first)
        alerts.sort(key=lambda a: a.get("priority", 5))
        return alerts

    # ─── Recommendation Engine ──────────────────────────────────────────

    def _generate_recommendations(self, student_id: str, profile: Dict) -> List[Dict]:
        """Generate actionable teacher recommendations."""
        recs: List[Dict] = []
        att = profile.get("attendance", {})
        academic = profile.get("academic", {})

        consec = att.get("consecutive_absences", 0)
        rate = att.get("monthly_rate", 100)
        avg_late = att.get("avg_late_minutes", 0)
        grade = academic.get("overall_grade")
        trend = academic.get("trend", "stable")
        weak = academic.get("weak_subjects", [])
        strong = academic.get("strong_subjects", [])

        # Attendance-based recommendations
        if consec >= 3:
            recs.append({
                "icon": "\U0001f4de",
                "action": "Schedule parent/guardian meeting to discuss attendance",
                "urgency": "high",
            })
        elif consec >= 2:
            recs.append({
                "icon": "\U0001f4ac",
                "action": "Have a private conversation about recent absences",
                "urgency": "medium",
            })

        if rate < ATTENDANCE_RATE_CRITICAL:
            recs.append({
                "icon": "\U0001f4cb",
                "action": "Create individualized attendance improvement plan",
                "urgency": "high",
            })

        if avg_late >= LATENESS_CHRONIC_MINUTES:
            recs.append({
                "icon": "\u23f0",
                "action": "Discuss punctuality and identify barriers to arriving on time",
                "urgency": "medium",
            })

        # Academic recommendations
        if weak:
            subjects_str = ", ".join(weak)
            recs.append({
                "icon": "\U0001f4da",
                "action": f"Offer extra support in: {subjects_str}",
                "urgency": "medium",
            })

        if trend == "declining":
            recs.append({
                "icon": "\U0001f4c9",
                "action": "Review recent assignments and identify struggle points",
                "urgency": "high",
            })

        if strong and rate >= 85:
            subjects_str = ", ".join(strong)
            recs.append({
                "icon": "\U0001f91d",
                "action": f"Consider as peer tutor in: {subjects_str}",
                "urgency": "low",
            })

        if trend == "improving":
            recs.append({
                "icon": "\u2b50",
                "action": "Acknowledge improvement with praise or recognition",
                "urgency": "low",
            })

        # Positive reinforcement
        streak = att.get("current_streak", 0)
        if streak >= PERFECT_ATTENDANCE_STREAK:
            recs.append({
                "icon": "\U0001f3c6",
                "action": f"Celebrate {streak}-day attendance streak with class recognition",
                "urgency": "low",
            })

        return recs

    # ─── Class-Level Analytics ──────────────────────────────────────────

    def get_class_analytics(self) -> Dict:
        """Compute class-wide analytics for the dashboard."""
        try:
            conn = sqlite3.connect(self.db_path, timeout=5)
            cur = conn.cursor()
            today = date.today().isoformat()

            # Total registered students
            cur.execute("SELECT COUNT(*) FROM students")
            total_students = cur.fetchone()[0]

            # Present today
            cur.execute(
                "SELECT COUNT(DISTINCT student_id) FROM attendance WHERE date = ? AND status = 'present'",
                (today,),
            )
            present_today = cur.fetchone()[0]

            # Absent today
            cur.execute(
                "SELECT COUNT(DISTINCT student_id) FROM attendance WHERE date = ? AND status = 'absent'",
                (today,),
            )
            absent_today = cur.fetchone()[0]

            # Late arrivals today (time_in after session start + 5 min)
            late_today = self._count_late_today(cur, today)

            # Today's attendance rate
            attendance_rate = round((present_today / total_students * 100) if total_students > 0 else 0)

            # Weekly attendance trend (last 7 days)
            weekly_trend = self._compute_weekly_trend(cur, total_students)

            # Students needing attention (with critical/warning alerts)
            attention_needed = []
            positive_highlights = []
            with self._lock:
                for sid, profile in self._data.items():
                    alerts = self._generate_alerts(sid, profile)
                    critical_warnings = [a for a in alerts if a["type"] in (ALERT_CRITICAL, ALERT_WARNING)]
                    positives = [a for a in alerts if a["type"] == ALERT_POSITIVE]
                    if critical_warnings:
                        attention_needed.append({
                            "student_id": sid,
                            "student_name": profile.get("name", sid),
                            "alerts": critical_warnings[:2],
                            "monthly_rate": profile.get("attendance", {}).get("monthly_rate", 0),
                        })
                    if positives and not critical_warnings:
                        positive_highlights.append({
                            "student_id": sid,
                            "student_name": profile.get("name", sid),
                            "highlight": positives[0].get("message", ""),
                            "monthly_rate": profile.get("attendance", {}).get("monthly_rate", 100),
                        })

            # Top absentees this month
            month_start = date.today().replace(day=1).isoformat()
            cur.execute(
                """
                SELECT a.student_id, s.name, COUNT(*) as absence_count
                FROM attendance a
                JOIN students s ON a.student_id = s.id
                WHERE a.date >= ? AND a.status = 'absent'
                GROUP BY a.student_id
                ORDER BY absence_count DESC
                LIMIT 5
                """,
                (month_start,),
            )
            top_absentees = [
                {"student_id": r[0], "student_name": r[1], "absences": r[2]}
                for r in cur.fetchall()
            ]

            conn.close()

            return {
                "today": {
                    "date": today,
                    "total_students": total_students,
                    "present": present_today,
                    "absent": absent_today,
                    "late": late_today,
                    "not_yet": max(0, total_students - present_today - absent_today),
                    "attendance_rate": attendance_rate,
                },
                "weekly_trend": weekly_trend,
                "attention_needed": sorted(
                    attention_needed, key=lambda x: x.get("monthly_rate", 100)
                )[:10],
                "positive_highlights": sorted(
                    positive_highlights, key=lambda x: x.get("monthly_rate", 0), reverse=True
                )[:5],
                "top_absentees": top_absentees,
            }

        except Exception as exc:
            logger.error("Error computing class analytics: %s", exc)
            return {
                "today": {"date": date.today().isoformat(), "total_students": 0, "present": 0, "absent": 0, "late": 0, "not_yet": 0, "attendance_rate": 0},
                "weekly_trend": [],
                "attention_needed": [],
                "positive_highlights": [],
                "top_absentees": [],
            }

    def _count_late_today(self, cur: sqlite3.Cursor, today: str) -> int:
        """Count students who checked in more than 5 minutes after session start."""
        try:
            cur.execute(
                """
                SELECT a.time_in, s.start_time
                FROM attendance a
                LEFT JOIN sessions s ON a.session_id = s.id
                WHERE a.date = ? AND a.status = 'present' AND a.time_in IS NOT NULL AND s.start_time IS NOT NULL
                """,
                (today,),
            )
            late = 0
            for time_in, start_time in cur.fetchall():
                try:
                    t_in = datetime.strptime(time_in[:5], "%H:%M")
                    t_start = datetime.strptime(start_time[:5], "%H:%M")
                    if (t_in - t_start).total_seconds() > 300:  # 5 min
                        late += 1
                except Exception:
                    continue
            return late
        except Exception:
            return 0

    def _compute_weekly_trend(self, cur: sqlite3.Cursor, total_students: int) -> List[Dict]:
        """Attendance rate for each of the last 7 days."""
        trend = []
        today = date.today()
        for i in range(6, -1, -1):
            d = (today - timedelta(days=i)).isoformat()
            cur.execute(
                "SELECT COUNT(DISTINCT student_id) FROM attendance WHERE date = ? AND status = 'present'",
                (d,),
            )
            present = cur.fetchone()[0]
            rate = round((present / total_students * 100) if total_students > 0 else 0)
            trend.append({
                "date": d,
                "day": (today - timedelta(days=i)).strftime("%a"),
                "present": present,
                "rate": rate,
            })
        return trend

    # ─── Profile Building from DB ───────────────────────────────────────

    def _build_profile_from_db(self, student_id: str) -> Optional[Dict]:
        """Create a basic analytics profile from existing DB data."""
        try:
            conn = sqlite3.connect(self.db_path, timeout=5)
            cur = conn.cursor()
            cur.execute("SELECT id, name FROM students WHERE id = ?", (student_id,))
            row = cur.fetchone()
            conn.close()
            if not row:
                return None
            profile = self._ensure_profile(student_id, row[1])
            self._save()
            return profile
        except Exception:
            return None

    # ─── Teacher Data Entry ─────────────────────────────────────────────

    def update_academic_data(self, student_id: str, data: Dict) -> bool:
        """Update academic data for a student (grade, trend, subjects)."""
        with self._lock:
            profile = self._data.get(student_id)
            if profile is None:
                profile = self._build_profile_from_db(student_id)
            if profile is None:
                return False
            academic = profile.setdefault("academic", {})

            if "overall_grade" in data:
                old_grade = academic.get("overall_grade")
                new_grade = data["overall_grade"]
                academic["overall_grade"] = new_grade
                # Track grade history
                history = academic.setdefault("grade_history", [])
                history.append({
                    "grade": new_grade,
                    "date": date.today().isoformat(),
                })
                # Keep last 20 entries
                academic["grade_history"] = history[-20:]
                # Auto-detect trend
                if old_grade is not None and new_grade is not None:
                    if new_grade >= old_grade + 5:
                        academic["trend"] = "improving"
                    elif new_grade <= old_grade - 5:
                        academic["trend"] = "declining"
                    else:
                        academic["trend"] = "stable"

            if "trend" in data:
                academic["trend"] = data["trend"]
            if "weak_subjects" in data:
                academic["weak_subjects"] = data["weak_subjects"]
            if "strong_subjects" in data:
                academic["strong_subjects"] = data["strong_subjects"]

            self._save()
            return True

    def update_teacher_notes(self, student_id: str, notes: str) -> bool:
        """Update or append teacher notes."""
        with self._lock:
            profile = self._data.get(student_id)
            if profile is None:
                profile = self._build_profile_from_db(student_id)
            if profile is None:
                return False
            profile["teacher_notes"] = notes
            self._save()
            return True

    def add_intervention(self, student_id: str, description: str) -> bool:
        """Record a teacher intervention (parent call, meeting, etc.)."""
        with self._lock:
            profile = self._data.get(student_id)
            if profile is None:
                profile = self._build_profile_from_db(student_id)
            if profile is None:
                return False
            interventions = profile.setdefault("interventions", [])
            interventions.append({
                "date": date.today().isoformat(),
                "description": description,
            })
            # Keep last 50
            profile["interventions"] = interventions[-50:]
            self._save()
            return True

    def sync_all_students(self):
        """Ensure every student in the DB has an analytics profile."""
        try:
            conn = sqlite3.connect(self.db_path, timeout=5)
            cur = conn.cursor()
            cur.execute("SELECT id, name FROM students")
            rows = cur.fetchall()
            conn.close()
            with self._lock:
                for sid, name in rows:
                    self._ensure_profile(sid, name)
                self._save()
        except Exception as exc:
            logger.error("Error syncing students: %s", exc)


# Module-level singleton
analytics_engine = StudentAnalyticsEngine()
