import numpy as np
from pathlib import Path

try:
    from .enrollment import capture_face_templates
    from .database import load_professors, save_professors, is_valid_id
    from .config import PROFESSOR_CODE
except ImportError:
    from enrollment import capture_face_templates
    from database import load_professors, save_professors, is_valid_id
    from config import PROFESSOR_CODE


BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = BASE_DIR / "data" / "professor_templates"

TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)


def enroll_professor():
    professors = load_professors()

    professor_id = input("Enter professor ID: ").strip()
    name = input("Enter professor name: ").strip()

    if not is_valid_id(professor_id):
        print("Professor ID must contain only letters, numbers, underscores, or hyphens.")
        return

    if name == "":
        print("Professor name cannot be empty.")
        return

    if professor_id in professors:
        print("Professor already exists.")
        return

    print()
    print("Professor biometric enrollment")
    print("Follow each on-screen pose prompt. Press SPACE to capture; Q cancels.")
    print()

    embeddings = capture_face_templates("Professor Enrollment")

    if embeddings is None:
        return

    file_path = TEMPLATE_DIR / f"{professor_id}.npy"

    np.save(file_path, embeddings)

    professors[professor_id] = {
        "name": name,
        "code": PROFESSOR_CODE,
        "subjects": []
    }

    save_professors(professors)

    print()
    print("Professor enrolled successfully.")
    print("Professor ID:", professor_id)
    print("Name:", name)