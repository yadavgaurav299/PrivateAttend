import cv2
import numpy as np
from pathlib import Path
from datetime import date

try:
    from .detection import detect_faces
    from .liveness import check_liveness
    from .database import load_professors, load_classes, save_classes
    from .camera import open_camera
    from .config import PROFESSOR_CODE, RECOGNITION_THRESHOLD
    from .recognition import recognize
except ImportError:
    from detection import detect_faces
    from liveness import check_liveness
    from database import load_professors, load_classes, save_classes
    from camera import open_camera
    from config import PROFESSOR_CODE, RECOGNITION_THRESHOLD
    from recognition import recognize

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = BASE_DIR / "data" / "professor_templates"

def cosine_similarity(a, b):
    a = a / np.linalg.norm(a)    #unit vecor of a
    b = b / np.linalg.norm(b)    #unit vector of b

    return np.dot(a, b)

def verify_professor(professor_id, cap=None):
    file_path = TEMPLATE_DIR / f"{professor_id}.npy"

    if not file_path.exists():
        print("Professor biometric data not found.")
        return False

    templates = np.load(file_path)

    print()
    print("Professor face verification")
    print("Look at the camera.")
    print("Press Q to cancel.")
    print()

    own_camera = cap is None

    if own_camera:
        cap = open_camera()

    if cap is None:     #If camera could not be opened, return False
        return False

    verified = False
    failed_reads = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            failed_reads += 1

            if failed_reads > 30:
                break

            continue

        failed_reads = 0

        faces = detect_faces(frame)

        if len(faces) == 1:   #no of faces detected in frame is exactly 1
            face = faces[0]

            embedding = face.normed_embedding   #normed_embedding is an provided by the InsightFace library.

            best_score = -1

            best_score = max(cosine_similarity(embedding, t) for t in templates)

            live, live_score = check_liveness(frame, face)

            x1 = int(face.bbox[0])
            y1 = int(face.bbox[1])
            x2 = int(face.bbox[2])
            y2 = int(face.bbox[3])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)    #Draw a rectangle around the detected face with green color and thickness of 2 pixels

            cv2.putText(
                frame,
                "Checking professor...",
                ((x1, y1 - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            if not live:
                cv2.putText(
                    frame,
                    f"SPOOF? liveness {live_score:.2f}",
                    (x1, y2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            elif best_score >= RECOGNITION_THRESHOLD:
                cv2.putText(
                    frame,
                    "PROFESSOR VERIFIED",
                    (x1, y2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.imshow("Professor Verification", frame)
                cv2.waitKey(1000)

                verified = True
                break

        else:
            cv2.putText(
                frame,
                "SHOW ONE FACE",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow("Professor Verification", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cv2.destroyWindow("Professor Verification")
    cv2.waitKey(1)

    if own_camera:
        cap.release()

    return verified


def start_class():
    professors = load_professors()  #Gives a dictionary of professor data with professor_id as key and name as value

    professor_id = input("Enter professor ID: ").strip()

    if professor_id not in professors:
        print("Professor not found.")
        return

    name = input("Enter professor name: ").strip()

    if name != professors[professor_id]["name"]:
        print("Professor name does not match.")
        return

    code = input("Enter professor code: ").strip()

    if code != PROFESSOR_CODE:
        print("Incorrect professor code.")
        return

    course = input("Enter course name: ").strip()

    if course == "":
        print("Course cannot be empty.")
        return

    class_date = str(date.today())

    print()
    print("Date:", class_date)

    cap = open_camera()

    if cap is None:
        return

    for _ in range(10):   #read 10 frames to warm up the camera
        cap.read()

    verified = verify_professor(professor_id, cap)

    if not verified:
        cap.release()
        cv2.destroyAllWindows()
        print("Professor verification failed.")
        return

    classes = load_classes()

    class_id = len(classes) + 1

    new_class = {
        "class_id": class_id,
        "professor_id": professor_id,
        "course": course,
        "date": class_date,
        "status": "active"
    }

    classes.append(new_class)

    save_classes(classes)

    print()
    print("==============================")
    print("Class started.")
    print("Professor:", name)
    print("Course:", course)
    print("Date:", class_date)
    print("==============================")
    print()

    try:
        recognize(class_id, course, professor_id, cap)

    finally:
        cap.release()
        cv2.destroyAllWindows()

        classes = load_classes()

        for current_class in classes:
            if current_class["class_id"] == class_id:
                current_class["status"] = "closed"

        save_classes(classes)

    print()
    print("Class closed.")