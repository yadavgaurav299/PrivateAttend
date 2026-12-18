import threading
from pathlib import Path

import cv2
import numpy as np

try:
    from .config import LIVENESS_ENABLED, LIVENESS_THRESHOLD
except ImportError:
    from config import LIVENESS_ENABLED, LIVENESS_THRESHOLD


MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

MODELS = [
    ("2.7_80x80_MiniFASNetV2.onnx", 2.7),
    ("4_0_0_80x80_MiniFASNetV1SE.onnx", 4.0),
]

INPUT_SIZE = 80
REAL_CLASS = 1

_sessions = None
_load_lock = threading.Lock()


def _get_sessions():
    global _sessions

    with _load_lock:
        if _sessions is None:
            import onnxruntime as ort

            loaded = []

            for file_name, scale in MODELS:
                path = MODEL_DIR / file_name

                if not path.is_file():
                    raise FileNotFoundError(f"Anti-spoofing model missing: {path}")

                session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                loaded.append((session, scale))

            _sessions = loaded

    return _sessions


def _crop(frame, x, y, box_w, box_h, scale):
    src_h, src_w = frame.shape[:2]

    scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, scale)

    new_w = box_w * scale
    new_h = box_h * scale
    center_x = x + box_w / 2
    center_y = y + box_h / 2

    left = center_x - new_w / 2
    top = center_y - new_h / 2
    right = center_x + new_w / 2
    bottom = center_y + new_h / 2

    if left < 0:
        right -= left
        left = 0

    if top < 0:
        bottom -= top
        top = 0

    if right > src_w - 1:
        left -= right - src_w + 1
        right = src_w - 1

    if bottom > src_h - 1:
        top -= bottom - src_h + 1
        bottom = src_h - 1

    left, top, right, bottom = int(left), int(top), int(right), int(bottom)

    patch = frame[top:bottom + 1, left:right + 1]

    if patch.size == 0:
        return None

    return cv2.resize(patch, (INPUT_SIZE, INPUT_SIZE))


def liveness_score(frame, face):
    """Probability (0..1) that the face in `frame` is a live person, not a photo/screen."""
    x1, y1, x2, y2 = [float(value) for value in face.bbox]
    box_w = x2 - x1
    box_h = y2 - y1

    if box_w < 20 or box_h < 20:
        return 0.0

    total = 0.0
    count = 0

    for session, scale in _get_sessions():
        patch = _crop(frame, x1, y1, box_w, box_h, scale)

        if patch is None:
            return 0.0

        # The original models take raw BGR pixel values (0-255), channels first.
        tensor = patch.transpose((2, 0, 1)).astype(np.float32)[np.newaxis, ...]
        probabilities = session.run(None, {"input": tensor})[0][0]

        total += float(probabilities[REAL_CLASS])
        count += 1

    return total / count


def check_liveness(frame, face, threshold=None):
    """Return (is_live, score). Always (True, 1.0) when liveness is disabled."""
    if not LIVENESS_ENABLED:
        return True, 1.0

    if threshold is None:
        threshold = LIVENESS_THRESHOLD

    score = liveness_score(frame, face)

    return score >= threshold, score


def yaw_ratio(face):
    """Positive when the nose points toward the right edge of the image, negative toward the left."""
    kps = getattr(face, "kps", None)

    if kps is None or len(kps) < 3:
        return 0.0

    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    eye_distance = float(np.linalg.norm(right_eye - left_eye))

    if eye_distance < 1:
        return 0.0

    eye_mid_x = (float(left_eye[0]) + float(right_eye[0])) / 2

    return (float(nose[0]) - eye_mid_x) / eye_distance
