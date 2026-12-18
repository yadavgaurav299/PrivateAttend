import cv2
import numpy as np
from insightface.app import FaceAnalysis

try:
    from .config import DETECTION_SIZE
except ImportError:
    from config import DETECTION_SIZE


face_app = FaceAnalysis(
    name="buffalo_s",
    allowed_modules=["detection", "recognition"]
)

face_app.prepare(
    ctx_id=0,
    det_size=DETECTION_SIZE
)


def detect_faces(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    if np.mean(l_channel) < 85:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        frame = cv2.cvtColor(
            cv2.merge((l_channel, a_channel, b_channel)),
            cv2.COLOR_LAB2BGR
        )

    faces = face_app.get(frame)

    for face in faces:
        face.bbox = face.bbox.astype(int)

    return faces