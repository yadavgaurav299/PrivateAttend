import json
import string
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

STUDENT_FILE = DATA_DIR / "students.json"
PROFESSOR_FILE = DATA_DIR / "professors.json"
SUBJECT_FILE = DATA_DIR / "subjects.json"
CLASS_FILE = DATA_DIR / "classes.json"
ATTENDANCE_FILE = DATA_DIR / "attendance.json"

try:
    from . import supabase_store as cloud
except ImportError:
    import supabase_store as cloud

USE_SUPABASE = cloud.ENABLED


def backend_name():
    return "supabase" if USE_SUPABASE else "local"


ALLOWED_ID_CHARACTERS = string.ascii_letters + string.digits + "_-"


def is_valid_id(text):
    if len(text) == 0:
        return False

    for character in text:
        if character not in ALLOWED_ID_CHARACTERS:
            return False

    return True


def create_files():
    DATA_DIR.mkdir(exist_ok=True)

    default_files = [
        (STUDENT_FILE, {}),
        (PROFESSOR_FILE, {}),
        (SUBJECT_FILE, {}),
        (CLASS_FILE, []),
        (ATTENDANCE_FILE, [])
    ]

    for file_path, default_value in default_files:
        if not file_path.exists():
            with open(file_path, "w") as file:
                json.dump(default_value, file, indent=4)


def load_json(file_path):
    create_files()

    with open(file_path, "r") as file:
        return json.load(file)


def save_json(file_path, data):
    create_files()

    with open(file_path, "w") as file:
        json.dump(data, file, indent=4)


def load_students():
    if USE_SUPABASE:
        return cloud.load_students()
    return load_json(STUDENT_FILE)


def save_students(students):
    save_json(STUDENT_FILE, students)


def add_student(roll_no, name, department):
    if USE_SUPABASE:
        return cloud.add_student(roll_no, name, department)

    students = load_students()

    if roll_no in students:
        return False

    students[roll_no] = {
        "name": name,
        "department": department
    }

    save_students(students)

    return True


def delete_student(roll_no):
    if USE_SUPABASE:
        return cloud.delete_student(roll_no)

    students = load_students()

    if roll_no not in students:
        return False

    del students[roll_no]

    save_students(students)

    return True


def load_professors():
    if USE_SUPABASE:
        return cloud.load_professors()
    return load_json(PROFESSOR_FILE)


def save_professors(professors):
    if USE_SUPABASE:
        return cloud.save_professors(professors)
    save_json(PROFESSOR_FILE, professors)


def load_subjects():
    return load_json(SUBJECT_FILE)


def save_subjects(subjects):
    save_json(SUBJECT_FILE, subjects)


def load_classes():
    if USE_SUPABASE:
        return cloud.load_classes()
    return load_json(CLASS_FILE)


def save_classes(classes):
    if USE_SUPABASE:
        return cloud.save_classes(classes)
    save_json(CLASS_FILE, classes)


def load_attendance():
    if USE_SUPABASE:
        return cloud.load_attendance()
    return load_json(ATTENDANCE_FILE)


def save_attendance(attendance, *args):
    if len(args) == 3:
        attendance = {
            "roll_no": attendance,
            "name": args[0],
            "department": args[1],
            "score": args[2]
        }

    if USE_SUPABASE:
        cloud.save_attendance([attendance] if isinstance(attendance, dict) else attendance)
        return

    if isinstance(attendance, dict):
        records = load_attendance()
        records.append(attendance)
        save_json(ATTENDANCE_FILE, records)
        return

    save_json(ATTENDANCE_FILE, attendance)