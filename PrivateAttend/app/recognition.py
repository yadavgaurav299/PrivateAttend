import cv2
import numpy as np
from datetime import datetime
from pathlib import Path

try:
    from .config import AMBIGUOUS_MARGIN, RECOGNITION_THRESHOLD, REQUIRED_FRAMES
    from .database import load_attendance, load_students, save_attendance
    from .detection import detect_faces
    from .liveness import check_liveness
except ImportError:
    from config import AMBIGUOUS_MARGIN, RECOGNITION_THRESHOLD, REQUIRED_FRAMES
    from database import load_attendance, load_students, save_attendance
    from detection import detect_faces
    from liveness import check_liveness


TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "data" / "templates"


def verify_score(query_embedding, stored_embeddings):
    scores = []

    for stored_embedding in stored_embeddings:
        scores.append(float(np.dot(stored_embedding, query_embedding)))

    if len(scores) == 0:
        return -1.0

    scores.sort(reverse=True)

    if len(scores) == 1:
        return scores[0]

    return (scores[0] + scores[1]) / 2


def identify_student(query_embedding, templates):
    best_id = None
    best_score = -1.0
    second_score = None

    for student_id in templates:
        if len(templates[student_id]) == 0:
            continue

        score = verify_score(query_embedding, templates[student_id])

        if best_id is None or score > best_score:
            if best_id is not None:
                second_score = best_score

            best_score = score
            best_id = student_id

        elif second_score is None or score > second_score:
            second_score = score

    if best_id is None:
        return "UNKNOWN", -1.0

    if best_score < RECOGNITION_THRESHOLD:
        return "UNKNOWN", best_score

    if second_score is not None:
        if best_score - second_score < AMBIGUOUS_MARGIN:
            return "UNKNOWN", best_score

    return best_id, best_score


def recognize(class_id, course, professor_id, cap):
    students = load_students()
    templates = {}

    for student_id in students:
        path = TEMPLATE_DIR / f"{student_id}.npy"

        if path.is_file():
            templates[student_id] = np.load(path)

    if len(templates) == 0:
        print("No enrolled student face templates found. Enroll students using the camera first.")
        return []

    pending_frames = {}
    marked = []
    attendance = []
    failed_reads = 0

    print("Camera attendance started. Press Q to close the class.")

    while True:
        ret, frame = cap.read()

        if not ret:
            failed_reads += 1

            if failed_reads >= 30:
                print("Camera stopped providing frames; ending attendance capture.")
                break

            continue

        failed_reads = 0

        visible_student_ids = []
        faces = detect_faces(frame)

        for face in faces:
            live, live_score = check_liveness(frame, face)

            if not live:
                cv2.rectangle(
                    frame,
                    (int(face.bbox[0]), int(face.bbox[1])),
                    (int(face.bbox[2]), int(face.bbox[3])),
                    (0, 0, 255),
                    2
                )
                cv2.putText(
                    frame,
                    f"SPOOF? {live_score:.2f}",
                    (int(face.bbox[0]), max(25, int(face.bbox[1]) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2
                )
                continue

            embedding = face.normed_embedding
            student_id, score = identify_student(embedding, templates)

            x1 = int(face.bbox[0])
            y1 = int(face.bbox[1])
            x2 = int(face.bbox[2])
            y2 = int(face.bbox[3])

            if student_id != "UNKNOWN":
                color = (0, 200, 0)
                label = f"{students[student_id]['name']} {score:.2f}"
            else:
                color = (0, 0, 255)
                label = f"UNKNOWN {score:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            if student_id == "UNKNOWN":
                continue

            if student_id in visible_student_ids:
                continue

            visible_student_ids.append(student_id)

            if student_id in marked:
                continue

            if student_id in pending_frames:
                pending_frames[student_id] += 1
            else:
                pending_frames[student_id] = 1

            if pending_frames[student_id] >= REQUIRED_FRAMES:
                student = students[student_id]

                record = {
                    "class_id": class_id,
                    "course": course,
                    "professor_id": professor_id,
                    "roll_no": student_id,
                    "name": student["name"],
                    "department": student["department"],
                    "score": score,
                    "timestamp": datetime.now().isoformat(timespec="seconds")
                }

                attendance.append(record)
                marked.append(student_id)

                print(f"Attendance marked: {student['name']} ({student_id})")

        for student_id in list(pending_frames):
            if student_id not in visible_student_ids and student_id not in marked:
                pending_frames[student_id] = 0

        cv2.putText(
            frame,
            "Q: close class",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow("Student Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if len(attendance) > 0:
        records = load_attendance()
        records.extend(attendance)
        save_attendance(records)

    print(f"Recorded attendance for {len(attendance)} student(s).")

    return attendance