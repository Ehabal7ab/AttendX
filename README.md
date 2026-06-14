# AttendX — Web-Based Face Recognition Attendance

ArcFace (via DeepFace) powers face embeddings; cosine similarity is used for recognition. Flask serves the web UI and API, and SQLite stores students and attendance.

## Project structure

| File | Role |
|------|------|
| `app.py` | Flask server: registration, live recognition, attendance, sessions, analytics |
| `models.py` | SQLite database layer |
| `utils.py` | Face detection, embeddings, and similarity helpers |
| `student_analytics.py` | Teacher dashboard analytics engine |
| `static/index.html` | Main UI: register students and run live recognition |
| `static/dashboard.html` | Attendance dashboard |
| `static/teacher_dashboard.html` | Teacher insights and analytics |

## Setup

1. (Optional) Create and activate a virtualenv.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Run

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Usage

- **Register students** — use the registration modal in the web UI (camera capture + face embedding).
- **Take attendance** — start recognition from the dashboard; optionally lock to a session.
- **View reports** — open `/dashboard` or `/teacher` for attendance and analytics.
- **Manage data** — use the web UI database controls, or delete local data files on disk.

## Notes

- Embeddings are 512-dim ArcFace vectors (L2-normalized). Thresholds can be tuned in `app.py`.
- Database file: `attendance_system.db` (students + attendance + sessions). No face images are stored.

## Local data (not published to GitHub)

These files are created on your machine when you use the app and are listed in `.gitignore`:

| File | Contains |
|------|----------|
| `attendance_system.db` | Student IDs, names, face embeddings, attendance |
| `student_analytics.json` | Analytics, teacher notes, alerts per student |
| `logs/attendance_log.csv` | Attendance event log |

Only the code is pushed to GitHub. Your real data stays local.

After cloning the repo, run the app and register students again, or copy your local data files into the project folder (they will not be committed).

Example empty analytics file: `student_analytics.example.json`.
