from typing import Optional, Dict, List, Tuple, Any
import json
import sqlite3
import os
import threading
import time
import numpy as np
import cv2
from deepface import DeepFace

DB_PATH = "attendance_system.db"

ARC_FACE_MODEL = "ArcFace"
ARC_FACE_THRESHOLD = 0.4  # cosine similarity threshold

# Caches
_deepface_initialized = False
_cached_students: List[Dict[str, Any]] = []  # {id, name, embedding(np.ndarray)}
_cache_loaded = False


class FastHaarDetector:
    """Lightweight face detector using OpenCV Haar cascades."""

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 3, min_size: Tuple[int, int] = (60, 60)):
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        self.cascade = cv2.CascadeClassifier(cascade_path)
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, gray_frame) -> List[Tuple[int, int, int, int]]:
        if gray_frame is None or self.cascade.empty():
            return []
        faces = self.cascade.detectMultiScale(
            gray_frame,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def resize_for_processing(frame: np.ndarray, target_width: int = 320) -> np.ndarray:
    if frame is None or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    if w <= 0 or target_width <= 0:
        return frame
    if w <= target_width:
        return frame
    ratio = target_width / float(w)
    new_h = max(1, int(h * ratio))
    return cv2.resize(frame, (target_width, new_h))


class FaceTracker:
    """Thread-safe tracker to avoid re-processing the same face every frame."""

    def __init__(self, min_interval: float = 1.0, iou_threshold: float = 0.35):
        self.min_interval = min_interval
        self.iou_threshold = iou_threshold
        self.tracks: List[Dict[str, Any]] = []
        self.lock = threading.Lock()

    def _iou(self, a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def should_process(self, bbox: Tuple[int, int, int, int], now: Optional[float] = None) -> bool:
        now = now or time.time()
        with self.lock:
            for track in self.tracks:
                if self._iou(track["bbox"], bbox) >= self.iou_threshold:
                    if now - track["last_ts"] >= self.min_interval:
                        track["last_ts"] = now
                        track["bbox"] = bbox
                        return True
                    return False
            self.tracks.append({"bbox": bbox, "last_ts": now})
            return True


def initialize_deepface() -> None:
    """Load ArcFace model once to cache weights for faster subsequent calls."""
    global _deepface_initialized
    if _deepface_initialized:
        return
    try:
        dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
        DeepFace.represent(
            dummy_img,
            model_name=ARC_FACE_MODEL,
            detector_backend="opencv",
            enforce_detection=False,
        )
        _deepface_initialized = True
    except Exception:
        return


def _select_largest_face(representations: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not representations:
        return None
    if len(representations) == 1:
        return representations[0]
    def _area(rep: Dict[str, Any]) -> float:
        area = rep.get("facial_area") or {}
        return float(area.get("w", 0) * area.get("h", 0))
    return max(representations, key=_area)


def get_face_embedding(image_path_or_array) -> Optional[np.ndarray]:
    """
    Extract a 512-d ArcFace embedding from an image (path or BGR/RGB array).
    Returns np.ndarray or None if no face detected.
    """
    try:
        initialize_deepface()

        if isinstance(image_path_or_array, str):
            frame = cv2.imread(image_path_or_array)
            if frame is None:
                return None
        else:
            frame = np.array(image_path_or_array)
            if frame is None or frame.size == 0:
                return None

        # Ensure RGB for DeepFace
        if frame.shape[-1] == 3:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            rgb_frame = frame

        reps = DeepFace.represent(
            rgb_frame,
            model_name=ARC_FACE_MODEL,
            detector_backend="opencv",
            enforce_detection=True,
            align=True,
        )

        if not reps:
            return None

        chosen = _select_largest_face(reps)
        if not chosen or "embedding" not in chosen:
            return None

        embedding = np.array(chosen["embedding"], dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return None
        return embedding / norm
    except Exception:
        return None


def get_embedding(frame: np.ndarray, face_mesh=None) -> Optional[List[float]]:
    """Backward-compatible wrapper used by the app; returns list of floats."""
    emb = get_face_embedding(frame)
    return emb.tolist() if emb is not None else None


def cosine_similarity(vecA: List[float], vecB: List[float]) -> float:
    """
    Compute cosine similarity between two vectors (lists or numpy arrays).
    Returns similarity as float in [-1, 1]. Handles zero vectors defensively.
    """
    a = np.array(vecA, dtype=float)
    b = np.array(vecB, dtype=float)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return -1.0  # treat as totally dissimilar
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return sim


def load_embeddings_cache(conn: sqlite3.Connection, force_refresh: bool = False) -> List[Dict[str, Any]]:
    """
    Load all student embeddings from SQLite into memory.
    Caches results for faster repeated recognition.
    Each item: {"id": str, "name": str, "embedding": np.ndarray}
    """
    global _cached_students, _cache_loaded
    if _cache_loaded and not force_refresh:
        return _cached_students

    cur = conn.cursor()
    cur.execute("SELECT id, name, face_embedding FROM students")
    rows = cur.fetchall()

    loaded: List[Dict[str, Any]] = []
    for sid, name, emb_text in rows:
        try:
            emb_list = json.loads(emb_text)
            vec = np.array(emb_list, dtype=float)
            if vec.size == 0:
                continue
            norm = np.linalg.norm(vec)
            if norm == 0:
                continue
            vec = vec / norm
            loaded.append({"id": str(sid), "name": name, "embedding": vec})
        except Exception:
            continue

    _cached_students = loaded
    _cache_loaded = True
    return _cached_students


def compare_faces(current_embedding: np.ndarray,
                  registered_students_list: List[Dict[str, Any]],
                  threshold: float = ARC_FACE_THRESHOLD) -> Tuple[Optional[str], Optional[str], float]:
    """
    Compare current embedding against cached student embeddings.
    Returns (student_id, name, similarity). If no match, returns (None, None, best_similarity).
    """
    if current_embedding is None or current_embedding.size == 0:
        return None, None, -1.0

    best_id: Optional[str] = None
    best_name: Optional[str] = None
    best_sim = -1.0

    for entry in registered_students_list:
        sim = cosine_similarity(current_embedding, entry["embedding"])
        if sim > best_sim:
            best_sim = sim
            best_id = entry["id"]
            best_name = entry["name"]

    if best_sim >= threshold:
        return best_id, best_name, best_sim
    return None, None, best_sim


def recognize_from_image(image_path: str, db_connection: sqlite3.Connection) -> Dict[str, Any]:
    """
    End-to-end helper: read image -> embedding -> compare with DB -> return status dict.
    Expected output structure matches existing pipeline.
    """
    emb = get_face_embedding(image_path)
    if emb is None:
        return {
            "status": "unknown",
            "student_id": None,
            "student_name": None,
            "similarity": -1.0,
            "message": "No face detected"
        }

    students = load_embeddings_cache(db_connection)
    sid, name, sim = compare_faces(emb, students)

    if sid is None:
        return {
            "status": "unknown",
            "student_id": None,
            "student_name": None,
            "similarity": float(sim),
            "message": "No match"
        }

    return {
        "status": "success",
        "student_id": sid,
        "student_name": name,
        "similarity": float(sim),
        "message": f"Recognized as {name}"
    }


# ------------------- SQLite DB Helpers -------------------


def init_db(path: str = DB_PATH) -> bool:
    """
    Initialize SQLite DB file and create faces table if not exists.
    Table schema: faces(student_id TEXT PRIMARY KEY, embedding TEXT)
    embedding stored as JSON list of floats.
    """
    try:
        conn = sqlite3.connect(path, timeout=5)
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS faces (student_id TEXT PRIMARY KEY, embedding TEXT NOT NULL)"
        )
        conn.commit()
        conn.close()
        return True
    except Exception:
        return False


def save_embedding(student_id: str, embedding: List[float], path: str = DB_PATH) -> bool:
    """
    Insert or replace embedding for student_id.
    Embedding is stored as JSON text.
    """
    if not student_id or not isinstance(embedding, list):
        return False
    try:
        # Ensure DB exists
        init_db(path)
        conn = sqlite3.connect(path, timeout=5)
        cur = conn.cursor()
        emb_text = json.dumps(embedding, separators=(",", ":"))
        cur.execute(
            "REPLACE INTO faces (student_id, embedding) VALUES (?, ?)",
            (student_id, emb_text),
        )
        conn.commit()
        conn.close()
        return True
    except Exception:
        return False


def load_db(path: str = DB_PATH) -> Dict[str, List[float]]:
    """
    Load all embeddings from SQLite DB.
    Returns dict: { student_id: embedding_list }
    If DB doesn't exist or is invalid, returns empty dict.
    """
    if not os.path.exists(path):
        return {}
    try:
        conn = sqlite3.connect(path, timeout=5)
        cur = conn.cursor()
        cur.execute("SELECT student_id, embedding FROM faces")
        rows = cur.fetchall()
        conn.close()
        result: Dict[str, List[float]] = {}
        for sid, emb_text in rows:
            try:
                emb = json.loads(emb_text)
                if isinstance(emb, list) and all(isinstance(x, (float, int)) for x in emb):
                    result[str(sid)] = [float(x) for x in emb]
            except Exception:
                continue
        return result
    except Exception:
        return {}