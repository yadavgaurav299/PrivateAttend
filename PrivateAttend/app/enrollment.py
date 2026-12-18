import cv2
import numpy as np
from pathlib import Path

try:
    from .camera import open_camera
    from .config import CAPTURE_INSTRUCTIONS
    from .database import add_student, load_students, is_valid_id
    from .detection import detect_faces
    from .quality import check_quality
    from .liveness import check_liveness
except ImportError:
    from camera import open_camera
    from config import CAPTURE_INSTRUCTIONS
    from database import add_student, load_students, is_valid_id
    from detection import detect_faces
    from quality import check_quality
    from liveness import check_liveness


TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "data" / "templates"


def capture_face_templates(window_title):
    cap = open_camera()

    if cap is None:
        return None

    embeddings = []
    failed_reads = 0

    try:
        while len(embeddings) < len(CAPTURE_INSTRUCTIONS):
            ret, frame = cap.read()

            if not ret:
                failed_reads += 1

                if failed_reads >= 30:
                    print("Camera stopped providing frames; enrollment cancelled.")
                    return None

                continue

            failed_reads = 0

            faces = detect_faces(frame)
            valid_face = False

            if len(faces) == 0:
                status = "No face detected - improve lighting and face the camera"

            elif len(faces) > 1:
                status = "Only one face must be visible"

            else:
                live, live_score = check_liveness(frame, faces[0])

                if not live:
                    status = f"Live face not detected (liveness {live_score:.2f}) - no photos or screens"

                elif check_quality(frame, faces[0]):
                    valid_face = True
                    status = "Press SPACE to capture this pose"

                    x1 = int(faces[0].bbox[0])
                    y1 = int(faces[0].bbox[1])
                    x2 = int(faces[0].bbox[2])
                    y2 = int(faces[0].bbox[3])

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                else:
                    status = "Face quality is low - move closer, hold still, and improve lighting"

            prompt = CAPTURE_INSTRUCTIONS[len(embeddings)]

            cv2.putText(
                frame,
                prompt,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Captured {len(embeddings)}/{len(CAPTURE_INSTRUCTIONS)} - {status}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Q: cancel",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            cv2.imshow(window_title, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("Enrollment cancelled.")
                return None

            if key == ord(" ") and valid_face:
                embeddings.append(faces[0].normed_embedding)
                print(f"Captured {len(embeddings)}/{len(CAPTURE_INSTRUCTIONS)}: {prompt}")

        return np.asarray(embeddings, dtype=np.float32)

    finally:
        cap.release()
        cv2.destroyAllWindows()


def enroll_student():
    roll_no = input("Enter roll number: ").strip()
    name = input("Enter student name: ").strip()
    department = input("Enter department: ").strip()

    if not is_valid_id(roll_no):
        print("Roll number must contain only letters, numbers, underscores, or hyphens.")
        return

    if name == "":
        print("Student name cannot be empty.")
        return

    if department == "":
        print("Department cannot be empty.")
        return

    students = load_students()

    if roll_no in students:
        print("Student already exists.")
        return

    print("Follow each on-screen pose prompt. Press SPACE to capture; Q cancels.")

    embeddings = capture_face_templates("Student Enrollment")

    if embeddings is None:
        return

    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)

    template_path = TEMPLATE_DIR / f"{roll_no}.npy"

    np.save(template_path, embeddings)

    saved = add_student(roll_no, name, department)

    if not saved:
        template_path.unlink(missing_ok=True)
        print("Student already exists; biometric enrollment was not saved.")
        return

    print(f"Student enrolled successfully: {name} ({roll_no})")


if __name__ == "__main__":
    enroll_student()
