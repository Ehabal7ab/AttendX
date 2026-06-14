from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
from datetime import datetime
import os
import cv2
import numpy as np
import json
import threading
import time
import sqlite3
import random
import queue
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from deepface import DeepFace

from models import (
    init_database,
    record_attendance,
    get_today_attendance,
    get_all_attendance,
    DB_PATH,
    get_student,
    save_student,
    load_all_students,
    create_session,
    list_sessions,
    delete_session,
    delete_all_sessions,
)

from utils import (
    get_embedding,
    cosine_similarity,
    FastHaarDetector,
    resize_for_processing,
    FaceTracker,
)

from student_analytics import (
    analytics_engine,
    recognition_feed,
    ALERT_ICONS,
)

app = Flask(__name__, static_folder='static', static_url_path='')

CORS(app)

# Recognition and registration config
SIMILARITY_THRESHOLD = 0.35
SIMILARITY_MARGIN = 0.10
REG_TARGET_SAMPLES = 1
REG_MIN_SAMPLES = 1
REG_COOLDOWN_RANGE = (0.7, 1.0)

PERFORMANCE_CONFIG = {
    "display_fps": 30,
    "processing_fps": 10,
    "frame_skip": 3,
    "async_db": True,
    "fast_detect": True,
    "resize_width": 320,
    "use_face_tracking": True,
}

init_database()

# Sync analytics profiles for all registered students on startup
try:
    analytics_engine.sync_all_students()
except Exception:
    pass

# ==================== MODEL PRE-WARMING ====================
# Pre-load the DeepFace ArcFace model in a background thread so that
# the first recognition / registration call doesn't stall for 10-15 s.

_warmup_state = {"ready": False, "status": "loading", "message": "Loading AI model..."}

def _warmup_model():
    """Background task: load ArcFace weights into memory once."""
    global _warmup_state
    try:
        from utils import initialize_deepface
        initialize_deepface()
        _warmup_state = {"ready": True, "status": "ready", "message": "AI model loaded"}
        print("[Warmup] DeepFace ArcFace model loaded successfully.")
    except Exception as exc:
        _warmup_state = {"ready": False, "status": "error", "message": str(exc)}
        print(f"[Warmup] Failed to pre-load model: {exc}")

_warmup_thread = threading.Thread(target=_warmup_model, daemon=True)
_warmup_thread.start()

# ==================== BASIC ROUTES & ATTENDANCE ENDPOINTS ====================

@app.route('/')
def index():
    """Serve the main control panel HTML."""
    return send_from_directory('static', 'index.html')


@app.route('/dashboard')
def dashboard():
    """Serve the simple dashboard HTML."""
    return send_from_directory('static', 'dashboard.html')


@app.route('/teacher')
def teacher_dashboard():
    """Serve the Teacher Insight Dashboard."""
    return send_from_directory('static', 'teacher_dashboard.html')


@app.route('/attendance', methods=['POST'])
def post_attendance():
    """
    Endpoint to record attendance.
    
    Expected JSON:
    {
        "student_id": "ID_HERE",
        "student_name": "NAME_HERE"
    }
    
    Response:
    {
        "success": true/false,
        "message": "descriptive message",
        "timestamp": "current_time"
    }
    """
    try:
        data = request.get_json(silent=True)
        
        if not data:
            return jsonify({
                "success": False,
                "error": "Invalid JSON or empty body"
            }), 400
        
        
        student_id = data.get("student_id")
        student_name = data.get("student_name")
        session_id = data.get("session_id")
        
        if not student_id:
            return jsonify({
                "success": False,
                "error": "Missing student_id"
            }), 400
        
        if not student_name:
            return jsonify({
                "success": False,
                "error": "Missing student_name"
            }), 400
        
        # Record attendance (auto-detects time_in vs time_out)
        success, message = record_attendance(student_id, student_name, session_id_override=session_id)
        
        if success:
            return jsonify({
                "success": True,
                "message": message,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "student_id": student_id,
                "student_name": student_name
            }), 200
        else:
            return jsonify({
                "success": False,
                "error": message
            }), 500
            
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Server error: {str(e)}"
        }), 500


@app.route('/attendance/today', methods=['GET'])
def get_attendance_today():
    """
    Get all attendance records for today.
    
    Response:
    {
        "success": true,
        "date": "YYYY-MM-DD",
        "count": number,
        "records": [
            {
                "id": int,
                "student_id": str,
                "student_name": str,
                "date": str,
                "time_in": str,
                "time_out": str or "Not checked out"
            },
            ...
        ]
    }
    """
    try:
        records = get_today_attendance()
        
        return jsonify({
            "success": True,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "count": len(records),
            "records": records
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Server error: {str(e)}"
        }), 500


@app.route('/attendance/all', methods=['GET'])
def get_attendance_all():
    """
    Get all attendance records (limited to last 500).
    
    Response: Same format as /attendance/today
    """
    try:
        limit = request.args.get('limit', 500, type=int)
        records = get_all_attendance(limit=limit)
        
        return jsonify({
            "success": True,
            "count": len(records),
            "records": records
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Server error: {str(e)}"
        }), 500


@app.route('/student/<student_id>', methods=['GET'])
def get_student_info(student_id):
    """
    Get student information by ID.
    
    Response:
    {
        "success": true,
        "student": {
            "id": str,
            "name": str
        }
    }
    """
    try:
        student = get_student(student_id)
        
        if student:
            return jsonify({
                "success": True,
                "student": {
                    "id": student["id"],
                    "name": student["name"]
                }
            }), 200
        else:
            return jsonify({
                "success": False,
                "error": "Student not found"
            }), 404
            
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Server error: {str(e)}"
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Simple health check endpoint."""
    return jsonify({
        "status": "ok",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }), 200


@app.route('/warmup/status', methods=['GET'])
def warmup_status():
    """Check whether the AI model has finished pre-loading."""
    return jsonify({
        "success": True,
        "ready": _warmup_state["ready"],
        "status": _warmup_state["status"],
        "message": _warmup_state["message"],
    }), 200


@app.route('/sessions', methods=['GET'])
def list_sessions_route():
    """List lecture sessions; optional query param ?date=YYYY-MM-DD."""
    try:
        session_date = request.args.get('date')
        sessions = list_sessions(session_date)
        return jsonify({
            "success": True,
            "count": len(sessions),
            "sessions": sessions
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/sessions', methods=['POST'])
def create_session_route():
    """Create a lecture session (body: session_date YYYY-MM-DD, start_time HH:MM, end_time HH:MM, optional session_name)."""
    data = request.get_json(silent=True) or {}
    session_date = data.get('session_date')
    start_time = data.get('start_time')
    end_time = data.get('end_time')
    session_name = data.get('session_name')

    success, message, session_id = create_session(session_date, start_time, end_time, session_name)
    status = 200 if success else 400
    return jsonify({
        "success": success,
        "message": message,
        "session_id": session_id
    }), status


@app.route('/sessions/<int:session_id>', methods=['DELETE'])
def delete_session_route(session_id: int):
    """Delete a session and its attendance rows."""
    success, message = delete_session(session_id)
    status = 200 if success else 404
    return jsonify({
        "success": success,
        "message": message
    }), status


@app.route('/sessions', methods=['DELETE'])
def delete_all_sessions_route():
    """Delete all sessions and their attendance rows."""
    success, message, count = delete_all_sessions()
    status = 200 if success else 500
    return jsonify({
        "success": success,
        "message": message,
        "deleted": count
    }), status


# ==================== WEBCAM & REGISTRATION ENDPOINTS ====================

# Global variables for camera and registration state
camera = None
camera_lock = threading.Lock()
registration_state = {
    "active": False,
    "student_id": None,
    "student_name": None,
    "embeddings": [],
    "status": "idle",
    "message": "",
}
recognition_state = {
    "active": False,
    "last_recognized": {},
    "cooldown": {},
    "show_window": False,
    "paused": False,
    "status": "idle",
    "fps": 0.0,
    "display_fps": 0.0,
    "process_fps": 0.0,
    "frame_skip": PERFORMANCE_CONFIG["frame_skip"],
    "last_heartbeat": 0.0,
}


def _resolve_session_id_for_start(session_id):
    """Validate or create a session id for recognition startup."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        if session_id is not None:
            cur.execute("SELECT id FROM sessions WHERE id = ?", (session_id,))
            row = cur.fetchone()
            conn.close()
            if row:
                return True, session_id, None
            return False, None, "Session not found"

        # Fallback: ensure a daily session exists for today
        today = datetime.now().date().isoformat()
        cur.execute(
            "SELECT id FROM sessions WHERE session_date = ? AND session_name = ?",
            (today, "Daily Session"),
        )
        row = cur.fetchone()
        if row:
            conn.close()
            return True, row[0], None

        cur.execute(
            "INSERT INTO sessions (session_name, session_date, start_time, end_time) VALUES (?, ?, ?, ?)",
            ("Daily Session", today, "00:00", "23:59"),
        )
        sid = cur.lastrowid
        conn.commit()
        conn.close()
        return True, sid, None
    except Exception as exc:
        return False, None, f"Session validation failed: {exc}"


def _normalize_embeddings(students_dict):
    student_ids = list(students_dict.keys())
    names = []
    embeddings = []
    for sid in student_ids:
        entry = students_dict[sid]
        names.append(entry["name"])
        vec = np.array(entry["embedding"], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            embeddings.append(vec / norm)
        else:
            embeddings.append(vec)
    return student_ids, names, embeddings


def _extract_embedding_and_box(frame):
    """Return (embedding list, bbox tuple) using DeepFace with graceful failure."""
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        reps = DeepFace.represent(
            rgb,
            model_name="ArcFace",
            detector_backend="opencv",
            enforce_detection=False,
            align=True,
        )
        if not reps:
            return None, None

        def _area(rep):
            area = rep.get("facial_area") or {}
            return float(area.get("w", 0) * area.get("h", 0))

        chosen = max(reps, key=_area)
        raw_emb = np.array(chosen.get("embedding", []), dtype=np.float32)
        if raw_emb.size == 0:
            return None, None
        norm = np.linalg.norm(raw_emb)
        if norm == 0:
            return None, None
        emb = (raw_emb / norm).tolist()

        facial_area = chosen.get("facial_area") or {}
        bbox = (
            int(facial_area.get("x", 0)),
            int(facial_area.get("y", 0)),
            int(facial_area.get("w", 0)),
            int(facial_area.get("h", 0)),
        )
        return emb, bbox
    except Exception as exc:
        print(f"[Recognition Debug] DeepFace extraction error: {exc}")
        return None, None

def get_camera():
    """Get or initialize camera."""
    global camera
    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return camera

def release_camera():
    """Release camera resource."""
    global camera
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None

def generate_camera_frames():
    """Generate camera frames for video streaming."""
    while True:
        cam = get_camera()
        if cam is None or not cam.isOpened():
            break
            
        success, frame = cam.read()
        if not success:
            break
        
        # Add status overlay
        if registration_state["active"]:
            cv2.putText(frame, f"Capturing: {len(registration_state['embeddings'])}/{REG_TARGET_SAMPLES}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, registration_state["message"], 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if recognition_state["active"]:
            cv2.putText(frame, "Recognition Active", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if recognition_state["last_recognized"]:
                last = recognition_state["last_recognized"]
                cv2.putText(frame, f"Last: {last.get('name', 'Unknown')}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        time.sleep(0.033)  # ~30 FPS

@app.route('/camera/stream')
def camera_stream():
    """Video streaming route."""
    return Response(generate_camera_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/camera/status', methods=['GET'])
def camera_status():
    """Check camera availability."""
    try:
        cam = get_camera()
        if cam and cam.isOpened():
            return jsonify({"success": True, "available": True}), 200
        else:
            return jsonify({"success": True, "available": False}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/register/start', methods=['POST'])
def start_registration():
    """Start student registration process."""
    global registration_state
    
    data = request.get_json()
    student_id = data.get('student_id')
    student_name = data.get('student_name')
    
    if not student_id or not student_name:
        return jsonify({"success": False, "error": "Missing student_id or student_name"}), 400
    
    # Reset registration state
    registration_state = {
        "active": True,
        "student_id": student_id,
        "student_name": student_name,
        "embeddings": [],
        "status": "capturing",
        "message": "Center face, follow prompts"
    }
    
    # Start background capture thread
    thread = threading.Thread(target=capture_embeddings_background)
    thread.daemon = True
    thread.start()
    
    return jsonify({
        "success": True,
        "message": "Registration started",
        "student_id": student_id,
        "student_name": student_name
    }), 200

def capture_embeddings_background():
    """Background thread to capture face embeddings."""
    global registration_state
    
    capture_prompts = [
        "Face forward, neutral",
        "Turn head slightly left",
        "Turn head slightly right",
        "Tilt chin up a bit",
        "Tilt chin down slightly",
        "Relaxed face",
        "Light smile"
    ]

    last_capture_time = 0.0
    cooldown = random.uniform(*REG_COOLDOWN_RANGE)

    while registration_state["active"] and len(registration_state["embeddings"]) < REG_TARGET_SAMPLES:
        cam = get_camera()
        if not cam or not cam.isOpened():
            registration_state["status"] = "error"
            registration_state["message"] = "Camera not available"
            break

        ret, frame = cam.read()
        if not ret:
            continue

        now = time.time()
        if now - last_capture_time >= cooldown:
            emb = get_embedding(frame)
            if emb is not None:
                registration_state["embeddings"] = [emb]
                registration_state["status"] = "processing"
                registration_state["message"] = "Captured 1/1 - processing"
                print("[Registration] Captured 1/1")
                break
            else:
                registration_state["message"] = "No face detected - hold steady"
            last_capture_time = now
            cooldown = random.uniform(*REG_COOLDOWN_RANGE)

        time.sleep(0.1)

    # Save captured embedding (single-shot)
    if len(registration_state["embeddings"]) >= REG_MIN_SAMPLES:
        try:
            best_embedding = registration_state["embeddings"][0]
            success = save_student(
                registration_state["student_id"],
                registration_state["student_name"],
                best_embedding
            )

            if success:
                registration_state["status"] = "completed"
                registration_state["message"] = "Registration successful!"
                print(f"[Registration] Successfully registered {registration_state['student_name']}")
            else:
                registration_state["status"] = "error"
                registration_state["message"] = "Failed to save to database"
        except Exception as e:
            registration_state["status"] = "error"
            registration_state["message"] = f"Error: {str(e)}"
            print(f"[Registration Error] {str(e)}")
    else:
        registration_state["status"] = "error"
        registration_state["message"] = f"Need at least {REG_MIN_SAMPLES} clear captures"

    time.sleep(2)
    registration_state["active"] = False

@app.route('/register/status', methods=['GET'])
def registration_status():
    """Get registration status."""
    return jsonify({
        "success": True,
        "active": registration_state["active"],
        "status": registration_state["status"],
        "message": registration_state["message"],
        "captured": len(registration_state["embeddings"]),
        "total": REG_TARGET_SAMPLES
    }), 200

@app.route('/register/cancel', methods=['POST'])
def cancel_registration():
    """Cancel ongoing registration."""
    global registration_state
    registration_state["active"] = False
    registration_state["status"] = "cancelled"
    return jsonify({"success": True, "message": "Registration cancelled"}), 200

@app.route('/recognition/start', methods=['POST'])
def start_recognition():
    """Start live face recognition (optionally locked to a session)."""
    global recognition_state
    data = request.get_json(silent=True) or {}
    session_id = data.get('session_id')
    display_mode = str(data.get('display_mode') or data.get('display') or 'window').lower()
    show_window = data.get('show_window')
    show_window = (display_mode != 'web') if show_window is None else bool(show_window)

    cfg = PERFORMANCE_CONFIG.copy()

    ok, resolved_session_id, session_err = _resolve_session_id_for_start(session_id)
    if not ok or resolved_session_id is None:
        return jsonify({"success": False, "error": session_err or "Invalid session"}), 400

    students = load_all_students()
    if not students:
        return jsonify({"success": False, "error": "No students in database"}), 400

    frame_skip = cfg.get("frame_skip", 3)
    now_ts = time.time()

    recognition_state = {
        "active": True,
        "paused": False,
        "status": "running",
        "fps": 0.0,
        "display_fps": 0.0,
        "process_fps": 0.0,
        "frame_skip": frame_skip,
        "show_window": show_window,
        "last_recognized": {},
        "cooldown": {},
        "students": students,
        "session_id": resolved_session_id,
        "config": cfg,
        "last_heartbeat": now_ts,
    }

    thread = threading.Thread(target=recognition_background)
    thread.daemon = True
    thread.start()

    return jsonify({
        "success": True,
        "message": "Recognition started",
        "students_count": len(students),
        "session_id": resolved_session_id,
        "show_window": show_window,
        "display_mode": display_mode
    }), 200


def recognition_background():
    """Lightweight face recognition loop running in a background thread."""
    global recognition_state

    cfg = recognition_state.get("config", PERFORMANCE_CONFIG)
    show_window = recognition_state.get("show_window", False)
    frame_skip = max(1, int(recognition_state.get("frame_skip", cfg.get("frame_skip", 3))))
    session_id = recognition_state.get("session_id")

    # Detection and tracking helpers
    detector = FastHaarDetector() if cfg.get("fast_detect", True) else None
    tracker = FaceTracker() if cfg.get("use_face_tracking", True) else None

    # Prepare embeddings matrix once
    students_dict = recognition_state.get("students", {})
    student_ids, student_names, embeddings = _normalize_embeddings(students_dict)
    emb_matrix = np.vstack(embeddings) if embeddings else np.zeros((0, 0), dtype=np.float32)

    font = cv2.FONT_HERSHEY_SIMPLEX
    WINDOW_NAME = "Recognition"
    COOLDOWN_SEC = 10
    overlay_text = "Starting..."
    overlay_color = (0, 255, 255)
    sticky_text = None
    sticky_color = (0, 255, 255)
    status_until = 0.0
    frame_idx = 0
    last_bbox = None
    analytics_overlay = None  # holds multi-line analytics info for display

    display_times = deque(maxlen=60)
    message_queue: queue.Queue = queue.Queue()
    db_executor = ThreadPoolExecutor(max_workers=1)

    def _submit_db_task(student_id: str, student_name: str):
        """Offload attendance writes so UI thread does not stall."""
        def _task():
            success, message = record_attendance(student_id, student_name, session_id_override=session_id)
            return {
                "type": "db_result",
                "student_id": student_id,
                "student_name": student_name,
                "success": success,
                "message": message,
            }

        fut = db_executor.submit(_task)
        fut.add_done_callback(lambda f: message_queue.put(f.result()))

    try:
        while recognition_state.get("active", False):
            cam = get_camera()
            if not cam or not cam.isOpened():
                recognition_state["status"] = "camera_error"
                overlay_text = "Camera unavailable"
                overlay_color = (0, 0, 255)
                sticky_text = overlay_text
                sticky_color = overlay_color
                status_until = time.time() + 3.0
                break

            ret, frame = cam.read()
            if not ret:
                continue

            now_ts = time.time()

            # Heartbeat timeout: auto-stop if the frontend disappears
            last_hb = recognition_state.get("last_heartbeat", now_ts)
            if now_ts - last_hb > 5.0:
                overlay_text = "No heartbeat - stopping"
                overlay_color = (0, 0, 255)
                sticky_text = overlay_text
                sticky_color = overlay_color
                status_until = time.time() + 3.0
                recognition_state["active"] = False
                break

            display_times.append(now_ts)
            if len(display_times) >= 2:
                span = display_times[-1] - display_times[0]
                recognition_state["display_fps"] = len(display_times) / span if span > 0 else 0.0
                recognition_state["fps"] = recognition_state["display_fps"]

            if recognition_state.get("paused"):
                recognition_state["status"] = "paused"
                overlay_text = "Paused"
                overlay_color = (0, 215, 255)
                sticky_text = overlay_text
                sticky_color = overlay_color
                status_until = time.time() + 3.0
                last_bbox = None
                time.sleep(0.05)
                continue

            # Default per-frame text (overridden by sticky messages below if active)
            base_text = "No face"
            base_color = (0, 0, 255)

            faces = []
            if detector:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = detector.detect(gray)

            if not faces:
                last_bbox = None
            else:
                largest = max(faces, key=lambda b: b[2] * b[3])
                last_bbox = largest
                if tracker and not tracker.should_process(largest, now_ts):
                    base_text = "Tracking"
                    base_color = (0, 215, 255)
                elif frame_idx % frame_skip == 0:
                    x, y, w, h = largest
                    crop = frame[max(y - 8, 0): y + h + 8, max(x - 8, 0): x + w + 8].copy()
                    crop = resize_for_processing(crop, cfg.get("resize_width", 320))
                    embedding, _ = _extract_embedding_and_box(crop)

                    best_id = None
                    best_name = None
                    best_score = -1.0
                    if embedding and emb_matrix.size > 0:
                        vec = np.array(embedding, dtype=np.float32)
                        sims = np.dot(emb_matrix, vec)
                        best_idx = int(np.argmax(sims))
                        best_score = float(sims[best_idx])
                        if best_score >= SIMILARITY_THRESHOLD:
                            best_id = student_ids[best_idx]
                            best_name = student_names[best_idx]

                    if best_id:
                        last_time = recognition_state["cooldown"].get(best_id, 0)
                        if now_ts - last_time >= COOLDOWN_SEC:
                            recognition_state["cooldown"][best_id] = now_ts
                            base_text = "Processing attendance..."
                            base_color = (0, 200, 0)
                            recognition_state["last_recognized"] = {
                                "id": best_id,
                                "name": best_name,
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "message": "Submitting...",
                                "score": best_score,
                            }
                            _submit_db_task(best_id, best_name)
                        else:
                            base_text = "Cooldown"
                            base_color = (0, 215, 255)
                    else:
                        base_text = "No match"
                        base_color = (0, 0, 255)

            # Consume any async DB results without blocking the frame loop
            try:
                while True:
                    msg = message_queue.get_nowait()
                    if msg.get("type") == "db_result":
                        sid = msg.get("student_id")
                        sname = msg.get("student_name")
                        success = msg.get("success", False)
                        message = msg.get("message", "")

                        # ─── Analytics Integration ───────────────────────
                        insight = None
                        try:
                            check_time = datetime.now().strftime("%H:%M:%S")
                            insight = analytics_engine.on_student_recognized(sid, sname, check_time)
                        except Exception as analytics_exc:
                            print(f"[Analytics] Error: {analytics_exc}")

                        recognition_state["last_recognized"] = {
                            "id": sid,
                            "name": sname,
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "message": message,
                            "score": recognition_state.get("last_recognized", {}).get("score"),
                            "insight": insight,
                        }

                        # Build analytics overlay lines for the camera window
                        if insight and success:
                            rate = insight.get("monthly_rate", 0)
                            avg_late = insight.get("avg_late_minutes", 0)
                            grade = insight.get("overall_grade")
                            top_alert = insight.get("top_alert")
                            top_rec = insight.get("top_recommendation")

                            lines = []
                            check_t = insight.get("check_in_time", "")
                            lines.append((f"  {sname} - CHECKED IN ({check_t})", (0, 220, 0)))

                            stat_parts = [f"Attendance: {rate}%", f"Avg. Late: {avg_late}min"]
                            if grade is not None:
                                stat_parts.append(f"Grade: {grade}%")
                            lines.append(("  " + " | ".join(stat_parts), (255, 255, 200)))

                            if top_alert:
                                atype = top_alert.get("type", "")
                                amsg = top_alert.get("message", "")
                                acolor = {
                                    "critical": (0, 0, 255),
                                    "warning": (0, 165, 255),
                                    "suggestion": (255, 200, 0),
                                    "positive": (0, 220, 0),
                                }.get(atype, (200, 200, 200))
                                icon = top_alert.get("icon", "")
                                lines.append((f"  {icon} {amsg}", acolor))

                            if top_rec:
                                icon = top_rec.get("icon", "")
                                action = top_rec.get("action", "")
                                lines.append((f"  {icon} {action}", (255, 200, 0)))

                            analytics_overlay = {"lines": lines, "until": time.time() + 4.0}

                        sticky_text = message if message else ("Checked" if success else "DB error")
                        sticky_color = (0, 200, 0) if success else (0, 0, 255)
                        status_until = time.time() + 4.0
                    else:
                        # Future-proof: ignore unexpected messages
                        continue
            except queue.Empty:
                pass

            # Decide what to draw: sticky status if still fresh, otherwise latest base text
            if time.time() < status_until and sticky_text:
                overlay_text = sticky_text
                overlay_color = sticky_color
            else:
                overlay_text = base_text
                overlay_color = base_color

            if show_window:
                if last_bbox:
                    x, y, w, h = last_bbox
                    cv2.rectangle(frame, (x, y), (x + w, y + h), overlay_color, 2)
                cv2.putText(frame, overlay_text, (10, 30), font, 0.8, overlay_color, 2)
                cv2.putText(frame, f"FPS: {recognition_state.get('display_fps', 0.0):.1f}", (10, 60), font, 0.6, (255, 255, 255), 2)

                # ─── Analytics Overlay ───────────────────────────
                if analytics_overlay and time.time() < analytics_overlay.get("until", 0):
                    y_pos = 90
                    # Draw semi-transparent background
                    overlay_h = 20 + len(analytics_overlay["lines"]) * 28
                    sub_frame = frame[y_pos:min(y_pos + overlay_h, frame.shape[0]), 0:frame.shape[1]]
                    if sub_frame.size > 0:
                        dark = (sub_frame * 0.3).astype(np.uint8)
                        frame[y_pos:y_pos + dark.shape[0], 0:dark.shape[1]] = dark

                    y_pos += 22
                    for line_text, line_color in analytics_overlay["lines"]:
                        cv2.putText(frame, line_text, (10, y_pos), font, 0.55, line_color, 1, cv2.LINE_AA)
                        y_pos += 28
                elif analytics_overlay and time.time() >= analytics_overlay.get("until", 0):
                    analytics_overlay = None

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    recognition_state["active"] = False
                if key == ord('p'):
                    recognition_state["paused"] = not recognition_state.get("paused", False)

            frame_idx += 1

    finally:
        if show_window:
            try:
                cv2.destroyWindow(WINDOW_NAME)
            except Exception:
                pass
        release_camera()
        db_executor.shutdown(wait=False)
        recognition_state["status"] = "stopped"
        recognition_state["active"] = False


@app.route('/recognition/status', methods=['GET'])
def recognition_status():
    """Get recognition status."""
    return jsonify({
        "success": True,
        "active": recognition_state["active"],
        "paused": recognition_state.get("paused", False),
        "show_window": recognition_state.get("show_window", False),
        "status": recognition_state.get("status"),
        "fps": recognition_state.get("fps"),
        "display_fps": recognition_state.get("display_fps"),
        "process_fps": recognition_state.get("process_fps"),
        "frame_skip": recognition_state.get("frame_skip"),
        "last_heartbeat": recognition_state.get("last_heartbeat"),
        "session_id": recognition_state.get("session_id"),
        "last_recognized": recognition_state["last_recognized"]
    }), 200


@app.route('/recognition/heartbeat', methods=['POST'])
def recognition_heartbeat():
    """Heartbeat from web UI to keep camera alive."""
    if recognition_state.get("active"):
        recognition_state["last_heartbeat"] = time.time()
        return jsonify({"success": True, "active": True}), 200
    return jsonify({"success": False, "active": False}), 200


@app.route('/recognition/stop', methods=['POST'])
def stop_recognition():
    """Stop live recognition."""
    global recognition_state
    recognition_state["active"] = False
    recognition_state["last_heartbeat"] = 0.0
    release_camera()
    return jsonify({"success": True, "message": "Recognition stopped"}), 200


# ==================== DATABASE MANAGEMENT ENDPOINTS ====================
@app.route('/db/students', methods=['GET'])
def get_all_students():
    """Get list of all registered students."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT id, name, created_at FROM students ORDER BY id")
        students = [dict(row) for row in cur.fetchall()]
        conn.close()
        
        return jsonify({
            "success": True,
            "students": students,
            "count": len(students)
        }), 200
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/db/student/<student_id>', methods=['DELETE'])
def delete_student(student_id):
    """Delete a specific student and their attendance records."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        
        # Check if student exists
        cur.execute("SELECT name FROM students WHERE id = ?", (student_id,))
        student = cur.fetchone()
        
        if not student:
            conn.close()
            return jsonify({
                "success": False,
                "error": f"Student '{student_id}' not found"
            }), 404
        
        student_name = student[0]
        
        # Delete attendance records
        cur.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
        attendance_deleted = cur.rowcount
        
        # Delete student
        cur.execute("DELETE FROM students WHERE id = ?", (student_id,))
        
        conn.commit()
        conn.close()
        
        return jsonify({
            "success": True,
            "message": f"Deleted student '{student_name}' (ID: {student_id})",
            "attendance_records_deleted": attendance_deleted
        }), 200
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/db/attendance/clear', methods=['DELETE'])
def clear_attendance_records():
    """Clear all attendance records (keep students)."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        
        cur.execute("SELECT COUNT(*) FROM attendance")
        count = cur.fetchone()[0]
        
        if count == 0:
            conn.close()
            return jsonify({
                "success": True,
                "message": "No attendance records to clear",
                "records_deleted": 0
            }), 200
        
        cur.execute("DELETE FROM attendance")
        conn.commit()
        conn.close()
        
        return jsonify({
            "success": True,
            "message": f"Cleared {count} attendance record(s)",
            "records_deleted": count
        }), 200
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/db/reset', methods=['DELETE'])
def reset_database():
    """Delete all students and attendance records."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        
        cur.execute("SELECT COUNT(*) FROM students")
        student_count = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM attendance")
        attendance_count = cur.fetchone()[0]
        
        cur.execute("DELETE FROM attendance")
        cur.execute("DELETE FROM students")
        
        conn.commit()
        conn.close()
        
        return jsonify({
            "success": True,
            "message": "Database reset complete",
            "students_deleted": student_count,
            "attendance_deleted": attendance_count
        }), 200
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ==================== TEACHER INSIGHT DASHBOARD API ====================

@app.route('/api/analytics/dashboard', methods=['GET'])
def api_analytics_dashboard():
    """Full dashboard data: class analytics + feed + alerts."""
    try:
        class_data = analytics_engine.get_class_analytics()
        feed = recognition_feed.get_events(limit=50)
        return jsonify({"success": True, "class": class_data, "feed": feed}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/analytics/student/<student_id>', methods=['GET'])
def api_analytics_student(student_id):
    """Get full analytics for a specific student."""
    try:
        data = analytics_engine.get_student_analytics(student_id)
        if data is None:
            return jsonify({"success": False, "error": "Student not found"}), 404
        return jsonify({"success": True, "student_id": student_id, "analytics": data}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/analytics/student/<student_id>', methods=['POST'])
def api_update_student_analytics(student_id):
    """Update academic data, teacher notes, or add intervention."""
    try:
        data = request.get_json(silent=True) or {}
        updated = False

        if "academic" in data:
            updated = analytics_engine.update_academic_data(student_id, data["academic"]) or updated
        if "teacher_notes" in data:
            updated = analytics_engine.update_teacher_notes(student_id, data["teacher_notes"]) or updated
        if "intervention" in data:
            updated = analytics_engine.add_intervention(student_id, data["intervention"]) or updated

        if updated:
            return jsonify({"success": True, "message": "Student analytics updated"}), 200
        return jsonify({"success": False, "error": "No valid fields or student not found"}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/analytics/class', methods=['GET'])
def api_analytics_class():
    """Class-level aggregate analytics."""
    try:
        data = analytics_engine.get_class_analytics()
        return jsonify({"success": True, "data": data}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/analytics/feed', methods=['GET'])
def api_analytics_feed():
    """Real-time recognition event feed (poll-based)."""
    try:
        since_id = request.args.get('since_id', 0, type=int)
        limit = request.args.get('limit', 50, type=int)
        events = recognition_feed.get_events(limit=limit, since_id=since_id)
        return jsonify({"success": True, "events": events, "count": len(events)}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/analytics/alerts', methods=['GET'])
def api_analytics_alerts():
    """Get all active alerts across all students."""
    try:
        all_alerts = []
        profiles = analytics_engine.get_all_profiles()
        for sid, profile in profiles.items():
            student_alerts = analytics_engine._generate_alerts(sid, profile)
            for alert in student_alerts:
                alert["student_id"] = sid
                alert["student_name"] = profile.get("name", sid)
                all_alerts.append(alert)
        all_alerts.sort(key=lambda a: a.get("priority", 5))
        return jsonify({"success": True, "alerts": all_alerts, "count": len(all_alerts)}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/analytics/sync', methods=['POST'])
def api_analytics_sync():
    """Sync all students from DB into analytics profiles."""
    try:
        analytics_engine.sync_all_students()
        return jsonify({"success": True, "message": "Analytics synced"}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ==================== SYSTEM TEST ENDPOINT ====================

@app.route('/test/system', methods=['GET'])
def test_system():
    """Run system tests and return results."""
    results = {
        "health": False,
        "database": False,
        "students_count": 0,
        "attendance_count": 0,
        "camera": False
    }
    
    try:
        # Test 1: Health check
        results["health"] = True
        
        # Test 2: Database connectivity
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.cursor()
        
        cur.execute("SELECT COUNT(*) FROM students")
        results["students_count"] = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM attendance")
        results["attendance_count"] = cur.fetchone()[0]
        
        results["database"] = True
        conn.close()
        
        # Test 3: Camera availability
        test_cam = cv2.VideoCapture(0)
        if test_cam.isOpened():
            results["camera"] = True
            test_cam.release()
        
        success = results["health"] and results["database"]
        
        return jsonify({
            "success": success,
            "results": results,
            "message": "System test complete" if success else "Some tests failed"
        }), 200
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "results": results
        }), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint not found"
    }), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "success": False,
        "error": "Internal server error"
    }), 500


if __name__ == '__main__':
    # Create static directory if it doesn't exist
    if not os.path.exists('static'):
        os.makedirs('static')
    
    print("=" * 50)
    print("Face Recognition Attendance System")
    print("=" * 50)
    print(f"Server starting on http://127.0.0.1:5000")
    print(f"Dashboard: http://127.0.0.1:5000/")
    print(f"Teacher Insights: http://127.0.0.1:5000/teacher")
    print(f"API Endpoints:")
    print(f"  POST /attendance - Record attendance")
    print(f"  GET  /attendance/today - Get today's attendance")
    print(f"  GET  /attendance/all - Get all attendance records")
    print(f"  GET  /api/analytics/dashboard - Teacher dashboard data")
    print(f"  GET  /api/analytics/student/<id> - Student analytics")
    print(f"  GET  /api/analytics/feed - Real-time event feed")
    print("=" * 50)
    
    # Run on localhost for development
    app.run(host='127.0.0.1', port=5000, debug=True)
