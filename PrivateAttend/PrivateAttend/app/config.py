import json
import os
from pathlib import Path

CALIBRATION_FILE = Path(__file__).resolve().parent.parent / "calibration.json"


def _load_calibration():
    try:
        with open(CALIBRATION_FILE, "r") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


_calibration = _load_calibration()

RECOGNITION_MODEL = _calibration.get("recognition_model")

CAMERA_ID = 0

DETECTION_SIZE = (640, 640)

# Written by tools/calibrate_recognition.py and tools/calibrate_liveness.py into
# calibration.json. The numbers below are only the fallbacks used before calibration.
RECOGNITION_THRESHOLD = float(_calibration.get("recognition_threshold", 0.70))
AMBIGUOUS_MARGIN = float(_calibration.get("ambiguous_margin", 0.05))

# Anti-spoofing. Set PRIVATEATTEND_LIVENESS=0 to disable (not recommended).
LIVENESS_ENABLED = os.environ.get("PRIVATEATTEND_LIVENESS", "1") != "0"
LIVENESS_THRESHOLD = float(_calibration.get("liveness_threshold", 0.70))

# Head-turn challenge at class start: nose offset from the eye midpoint divided
# by the inter-eye distance. These are heuristics, tune them for your camera.
YAW_TURN_RATIO = 0.20
YAW_FRONT_RATIO = 0.10
FRONT_HITS_REQUIRED = 2

REQUIRED_FRAMES = 5

MIN_FACE_SIZE = 80
MIN_BLUR_SCORE = 25  # lower = more forgiving of soft webcams
MIN_BRIGHTNESS = 40
MAX_BRIGHTNESS = 220

CAPTURE_INSTRUCTIONS = [
    "LOOK STRAIGHT",
    "LOOK LEFT",
    "LOOK RIGHT",
    "LOOK UP",
    "LOOK DOWN",
    "LOOK SLIGHTLY LEFT",
    "LOOK SLIGHTLY RIGHT",
    "LOOK STRAIGHT",
    "NATURAL FACE",
    "LOOK STRAIGHT"
]

NUMBER_OF_SAMPLES = len(CAPTURE_INSTRUCTIONS)

PROFESSOR_CODE = os.environ.get("PRIVATEATTEND_PROFESSOR_CODE", "12345")

DEPARTMENTS = [
    "DSE",
    "EECS",
    "Chemical"
]