import base64
import hmac
import ipaddress
import os
import random
import secrets
import threading
import time
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

try:
    from . import database
    from .config import (
        CAPTURE_INSTRUCTIONS,
        FRONT_HITS_REQUIRED,
        PROFESSOR_CODE,
        RECOGNITION_THRESHOLD,
        REQUIRED_FRAMES,
        YAW_FRONT_RATIO,
        YAW_TURN_RATIO,
    )
    from .detection import detect_faces
    from .liveness import check_liveness, yaw_ratio
    from .quality import quality_problem
    from .recognition import identify_student
except ImportError:
    import database
    from config import (
        CAPTURE_INSTRUCTIONS,
        FRONT_HITS_REQUIRED,
        PROFESSOR_CODE,
        RECOGNITION_THRESHOLD,
        REQUIRED_FRAMES,
        YAW_FRONT_RATIO,
        YAW_TURN_RATIO,
    )
    from detection import detect_faces
    from liveness import check_liveness, yaw_ratio
    from quality import quality_problem
    from recognition import identify_student


PROJECT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
STUDENT_TEMPLATE_DIR = PROJECT_DIR / "data" / "templates"
PROFESSOR_TEMPLATE_DIR = PROJECT_DIR / "data" / "professor_templates"

ADMIN_TOKEN = os.environ.get("PRIVATEATTEND_ADMIN_TOKEN") or secrets.token_urlsafe(9)

web = Flask(__name__, static_folder=None)
web.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

state_lock = threading.RLock()
enrollment_sessions = {}
class_challenges = {}
scan_streaks = {}
template_cache = None


def error(message, status):
    return jsonify({"error": message}), status


def check_access():
    supplied = request.headers.get("X-PrivateAttend-Token", "")

    if not hmac.compare_digest(supplied.encode(), ADMIN_TOKEN.encode()):
        return error("Enter the access token displayed in the host laptop terminal.", 401)

    return None


def valid_person_id(text):
    if len(text) > 64:
        return False

    return database.is_valid_id(text)


def json_body():
    body = request.get_json(silent=True)

    if not isinstance(body, dict):
        raise ValueError("Expected a JSON request body.")

    return body


def read_frame(value):
    if not isinstance(value, str) or "," not in value:
        raise ValueError("A camera frame is required.")

    header, encoded = value.split(",", 1)

    if not header.startswith("data:image/"):
        raise ValueError("The camera frame must be an image.")

    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except ValueError:
        raise ValueError("The camera frame could not be decoded.")

    if len(image_bytes) == 0 or len(image_bytes) > 6 * 1024 * 1024:
        raise ValueError("The camera frame must be smaller than 6 MB.")

    frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    if frame is None:
        raise ValueError("The uploaded image is not a readable frame.")

    return frame


def turn_prompt(direction):
    return f"turn your head toward the {direction.upper()} edge of the screen"


def resolve_person(person_type):
    if person_type == "student":
        metadata = database.load_students()
        template_dir = STUDENT_TEMPLATE_DIR
    elif person_type == "professor":
        metadata = database.load_professors()
        template_dir = PROFESSOR_TEMPLATE_DIR
    else:
        raise ValueError("Person type must be student or professor.")

    return metadata, template_dir


def load_templates(person_type):
    metadata, template_dir = resolve_person(person_type)
    templates = {}

    for person_id in metadata:
        path = template_dir / f"{person_id}.npy"

        if path.is_file():
            arrays = np.asarray(np.load(path), dtype=np.float32)

            if arrays.ndim == 2 and arrays.shape[0] > 0 and arrays.shape[1] == 512:
                templates[person_id] = arrays

    return templates


def student_templates():
    global template_cache

    with state_lock:
        if template_cache is None:
            template_cache = load_templates("student")

        return template_cache


def clear_template_cache():
    global template_cache

    template_cache = None


def next_class_id(classes):
    highest = 0

    for item in classes:
        class_id = int(item.get("class_id", 0))

        if class_id > highest:
            highest = class_id

    return highest + 1


def has_active_class(classes):
    for item in classes:
        if item.get("status") == "active":
            return True

    return False


@web.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@web.get("/assets/<path:filename>")
def assets(filename):
    return send_from_directory(FRONTEND_DIR / "assets", filename)


@web.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@web.get("/api/dashboard")
def dashboard():
    denied = check_access()

    if denied is not None:
        return denied

    with state_lock:
        classes = database.load_classes()

        active_class = None

        for item in reversed(classes):
            if item.get("status") == "active":
                active_class = item
                break

        return jsonify({
            "students": database.load_students(),
            "professors": database.load_professors(),
            "classes": classes,
            "attendance": database.load_attendance(),
            "active_class": active_class,
            "storage": database.backend_name()
        })


@web.post("/api/enrollments")
def begin_enrollment():
    denied = check_access()

    if denied is not None:
        return denied

    try:
        body = json_body()

        person_type = body.get("type")
        person_id = str(body.get("id", "")).strip()
        name = str(body.get("name", "")).strip()
        department = str(body.get("department", "")).strip()

        if not valid_person_id(person_id):
            return error("ID must use only letters, numbers, underscores, or hyphens.", 400)

        if name == "":
            return error("Name is required.", 400)

        if person_type == "student" and department == "":
            return error("Department is required for students.", 400)

        if person_type == "professor" and body.get("code") != PROFESSOR_CODE:
            return error("Incorrect professor code.", 403)

        metadata, template_dir = resolve_person(person_type)

        if person_id in metadata:
            return error(f"A {person_type} with this ID already exists.", 409)

        session_id = uuid4().hex

        enrollment_sessions[session_id] = {
            "type": person_type,
            "id": person_id,
            "name": name,
            "department": department,
            "embeddings": [],
            "created": time.monotonic()
        }

        return jsonify({
            "session_id": session_id,
            "prompt": CAPTURE_INSTRUCTIONS[0],
            "total": len(CAPTURE_INSTRUCTIONS)
        }), 201

    except ValueError as exc:
        return error(str(exc), 400)


def pose_problem(prompt, ratio):
    """Return a hint if the head pose does not match the enrollment prompt, else None."""
    if prompt == "LOOK STRAIGHT" and abs(ratio) > YAW_FRONT_RATIO:
        return "Look straight at the camera."
    if prompt == "LOOK LEFT" and ratio > -0.15:
        return "Turn your head more toward the LEFT edge of the screen."
    if prompt == "LOOK RIGHT" and ratio < 0.15:
        return "Turn your head more toward the RIGHT edge of the screen."
    if prompt == "LOOK SLIGHTLY LEFT" and ratio > -0.05:
        return "Turn your head slightly toward the LEFT."
    if prompt == "LOOK SLIGHTLY RIGHT" and ratio < 0.05:
        return "Turn your head slightly toward the RIGHT."
    return None


@web.post("/api/enrollments/<session_id>/capture")
def capture_enrollment(session_id):
    denied = check_access()

    if denied is not None:
        return denied

    session = enrollment_sessions.get(session_id)

    if session is None:
        return error("Enrollment session expired or not found; start again.", 404)

    if time.monotonic() - session["created"] > 900:
        enrollment_sessions.pop(session_id, None)
        return error("Enrollment session expired; start again.", 410)

    try:
        frame = read_frame(json_body().get("image"))
    except ValueError as exc:
        return error(str(exc), 400)

    faces = detect_faces(frame)

    if len(faces) != 1:
        return error("Exactly one face must be visible to capture a sample.", 422)

    face = faces[0]

    problem = quality_problem(frame, face)

    if problem is not None:
        return error(problem, 422)

    live, live_score = check_liveness(frame, face)

    if not live:
        return error(
            f"Live face not detected (liveness {live_score:.2f}). Use your real face, not a photo or a screen.",
            422
        )

    hint = pose_problem(CAPTURE_INSTRUCTIONS[len(session["embeddings"])], yaw_ratio(face))

    if hint is not None:
        return error(hint, 422)

    try:
        embedding = face.normed_embedding
    except Exception as exc:
        web.logger.exception("Embedding extraction failed during enrollment")
        return error(f"Could not extract a face embedding: {exc}", 500)

    session["embeddings"].append(embedding)

    count = len(session["embeddings"])
    total = len(CAPTURE_INSTRUCTIONS)

    if count < total:
        return jsonify({
            "captured": count,
            "total": total,
            "prompt": CAPTURE_INSTRUCTIONS[count],
            "message": f"Captured {count} of {total}."
        })

    arrays = np.asarray(session["embeddings"], dtype=np.float32)

    try:
        with state_lock:
            metadata, template_dir = resolve_person(session["type"])
            template_dir.mkdir(parents=True, exist_ok=True)
            template_path = template_dir / f"{session['id']}.npy"

            if session["id"] in metadata:
                enrollment_sessions.pop(session_id, None)
                return error("That ID was enrolled by another device. Please start again.", 409)

            np.save(template_path, arrays)

            if session["type"] == "student":
                saved = database.add_student(session["id"], session["name"], session["department"])

                if not saved:
                    template_path.unlink(missing_ok=True)
                    return error("Student metadata already exists; enrollment was not saved.", 409)

            else:
                metadata[session["id"]] = {
                    "name": session["name"],
                    "code": PROFESSOR_CODE,
                    "subjects": []
                }
                database.save_professors(metadata)

            enrollment_sessions.pop(session_id, None)
            clear_template_cache()

    except OSError:
        web.logger.exception("Could not save enrollment data")
        return error("Could not save enrollment data to the host laptop.", 500)

    return jsonify({
        "captured": count,
        "total": total,
        "complete": True,
        "message": f"{session['type'].title()} enrolled successfully."
    })


@web.delete("/api/students/<person_id>")
def delete_student(person_id):
    denied = check_access()

    if denied is not None:
        return denied

    with state_lock:
        if not database.delete_student(person_id):
            return error("Student not found.", 404)

        template_path = STUDENT_TEMPLATE_DIR / f"{person_id}.npy"
        template_path.unlink(missing_ok=True)

        clear_template_cache()

    return jsonify({"message": "Student and face templates deleted."})


@web.post("/api/classes/start")
def begin_class():
    denied = check_access()

    if denied is not None:
        return denied

    try:
        body = json_body()

        professor_id = str(body.get("professor_id", "")).strip()
        course = str(body.get("course", "")).strip()

        if body.get("code") != PROFESSOR_CODE:
            return error("Incorrect professor code.", 403)

        professor = database.load_professors().get(professor_id)

        if professor is None:
            return error("Professor not found.", 404)

        if course == "":
            return error("Course name is required.", 400)

        template_path = PROFESSOR_TEMPLATE_DIR / f"{professor_id}.npy"

        if not template_path.is_file():
            return error("Professor biometric templates are missing; enroll the professor first.", 409)

        with state_lock:
            classes = database.load_classes()

            if has_active_class(classes):
                return error("A class is already active. Close it before starting another.", 409)

        challenge_id = uuid4().hex

        turns = ["left", "right"]
        random.SystemRandom().shuffle(turns)

        class_challenges[challenge_id] = {
            "professor_id": professor_id,
            "course": course,
            "turns": turns,
            "step": 0,
            "hits": 0,
            "created": time.monotonic()
        }

        return jsonify({
            "challenge_id": challenge_id,
            "professor_name": professor["name"],
            "message": f"Keep only the professor in view. First: {turn_prompt(turns[0])}. Verification runs automatically."
        }), 201

    except ValueError as exc:
        return error(str(exc), 400)


@web.post("/api/classes/verify")
def verify_class_start():
    denied = check_access()

    if denied is not None:
        return denied

    try:
        body = json_body()

        challenge_id = str(body.get("challenge_id", ""))
        challenge = class_challenges.get(challenge_id)

        if challenge is None:
            return error("Class verification expired or not found; start again.", 404)

        if time.monotonic() - challenge["created"] > 180:
            class_challenges.pop(challenge_id, None)
            return error("Class verification expired; start again.", 410)

        frame = read_frame(body.get("image"))

    except ValueError as exc:
        return error(str(exc), 400)

    required = FRONT_HITS_REQUIRED
    turns = challenge["turns"]

    def reply(message, score=None):
        body = {
            "verified": False,
            "hits": challenge["hits"],
            "required": required,
            "step": challenge["step"],
            "message": message
        }

        if score is not None:
            body["score"] = round(score, 3)

        return jsonify(body)

    faces = detect_faces(frame)

    if len(faces) != 1:
        challenge["hits"] = 0
        return reply("Show exactly one face.")

    face = faces[0]

    live, live_score = check_liveness(frame, face)

    if not live:
        challenge["step"] = 0
        challenge["hits"] = 0
        return reply(
            f"Live face not detected (liveness {live_score:.2f}); progress reset. "
            f"Use a real face, not a photo or a screen. First: {turn_prompt(turns[0])}."
        )

    ratio = yaw_ratio(face)

    if challenge["step"] < len(turns):
        wanted = turns[challenge["step"]]
        turned = ratio >= YAW_TURN_RATIO if wanted == "right" else ratio <= -YAW_TURN_RATIO

        if not turned:
            return reply(f"Please {turn_prompt(wanted)}.")

        challenge["step"] += 1

        if challenge["step"] < len(turns):
            return reply(f"Good. Now {turn_prompt(turns[challenge['step']])}.")

        return reply("Good. Now look straight at the camera .")

    if abs(ratio) > YAW_FRONT_RATIO:
        challenge["hits"] = 0
        return reply("Look straight at the camera .")

    path = PROFESSOR_TEMPLATE_DIR / f"{challenge['professor_id']}.npy"

    if not path.is_file():
        return error("Professor biometric templates are missing; enroll the professor first.", 409)

    stored = np.asarray(np.load(path), dtype=np.float32)
    embedding = face.normed_embedding

    best_score = -1.0

    for stored_embedding in stored:
        score = float(np.dot(stored_embedding, embedding))

        if score > best_score:
            best_score = score

    if best_score < RECOGNITION_THRESHOLD:
        challenge["hits"] = 0
        return reply("Professor face did not match; check lighting and try again.", best_score)

    challenge["hits"] += 1

    if challenge["hits"] < required:
        return reply("Face matched. Hold still...", best_score)

    with state_lock:
        classes = database.load_classes()

        if has_active_class(classes):
            class_challenges.pop(challenge_id, None)
            return error("Another device started a class already.", 409)

        class_id = next_class_id(classes)

        record = {
            "class_id": class_id,
            "professor_id": challenge["professor_id"],
            "course": challenge["course"],
            "date": str(date.today()),
            "status": "active",
            "started_at": datetime.now().isoformat(timespec="seconds")
        }

        classes.append(record)
        database.save_classes(classes)

    class_challenges.pop(challenge_id, None)

    return jsonify({
        "verified": True,
        "class": record,
        "score": round(best_score, 3)
    })


@web.post("/api/attendance/scan")
def scan_attendance():
    denied = check_access()

    if denied is not None:
        return denied

    try:
        body = json_body()

        class_id = int(body.get("class_id"))
        scanner_id = str(body.get("scanner_id", ""))

        if not valid_person_id(scanner_id):
            return error("Scanner session is invalid. Reload the page and try again.", 400)

        frame = read_frame(body.get("image"))

    except (ValueError, TypeError):
        return error("Class, scanner session, or camera image is invalid.", 400)

    class_record = None

    with state_lock:
        classes = database.load_classes()

        for item in classes:
            if item.get("class_id") == class_id and item.get("status") == "active":
                class_record = item
                break

    if class_record is None:
        return error("This class is no longer active.", 409)

    students = database.load_students()
    templates = student_templates()
    attendance = database.load_attendance()

    marked = []

    for item in attendance:
        marked.append((str(item.get("class_id")), item.get("roll_no")))

    visible_ids = []
    output_faces = []
    new_records = []

    for face in detect_faces(frame):
        x1 = int(face.bbox[0])
        y1 = int(face.bbox[1])
        x2 = int(face.bbox[2])
        y2 = int(face.bbox[3])

        live, live_score = check_liveness(frame, face)

        if not live:
            output_faces.append({
                "bbox": [x1, y1, x2, y2],
                "label": "SPOOF?",
                "score": round(live_score, 3),
                "recognized": False,
                "spoof": True
            })
            continue

        embedding = face.normed_embedding
        student_id, score = identify_student(embedding, templates)

        label = "UNKNOWN"
        recognized = False

        if student_id != "UNKNOWN":
            recognized = True
            label = students[student_id]["name"]

            if student_id not in visible_ids:
                visible_ids.append(student_id)

                key = (str(class_id), scanner_id, student_id)
                scan_streaks[key] = scan_streaks.get(key, 0) + 1

                already_marked = (str(class_id), student_id) in marked

                if scan_streaks[key] >= REQUIRED_FRAMES and not already_marked:
                    student = students[student_id]

                    new_records.append({
                        "class_id": class_id,
                        "course": class_record["course"],
                        "professor_id": class_record["professor_id"],
                        "roll_no": student_id,
                        "name": student["name"],
                        "department": student["department"],
                        "score": round(score, 4),
                        "timestamp": datetime.now().isoformat(timespec="seconds")
                    })

                    marked.append((str(class_id), student_id))
                    scan_streaks.pop(key, None)

        output_faces.append({
            "bbox": [x1, y1, x2, y2],
            "label": label,
            "score": round(score, 3),
            "recognized": recognized
        })

    for key in list(scan_streaks):
        if key[0] == str(class_id) and key[1] == scanner_id and key[2] not in visible_ids:
            scan_streaks.pop(key, None)

    if len(new_records) > 0:
        with state_lock:
            all_records = database.load_attendance()

            existing = []

            for item in all_records:
                existing.append((str(item.get("class_id")), item.get("roll_no")))

            to_save = []

            for item in new_records:
                if (str(item["class_id"]), item["roll_no"]) not in existing:
                    to_save.append(item)

            if len(to_save) > 0:
                all_records.extend(to_save)
                database.save_attendance(all_records)

            new_records = to_save

    return jsonify({
        "faces": output_faces,
        "marked": new_records
    })


@web.post("/api/classes/<int:class_id>/close")
def close_class(class_id):
    denied = check_access()

    if denied is not None:
        return denied

    with state_lock:
        classes = database.load_classes()

        record = None

        for item in classes:
            if item.get("class_id") == class_id:
                record = item
                break

        if record is None:
            return error("Class not found.", 404)

        if record.get("status") != "active":
            return error("Class is already closed.", 409)

        record["status"] = "closed"
        record["closed_at"] = datetime.now().isoformat(timespec="seconds")

        database.save_classes(classes)

    return jsonify({"message": "Class closed.", "class": record})


def main():
    host = os.environ.get("PRIVATEATTEND_HOST", "0.0.0.0")
    port = int(os.environ.get("PRIVATEATTEND_PORT", "8000"))
    cert = os.environ.get("PRIVATEATTEND_TLS_CERT")
    key = os.environ.get("PRIVATEATTEND_TLS_KEY")

    ssl_context = None

    if cert and key:
        ssl_context = (cert, key)

    try:
        loopback_host = host.lower() == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback_host = False

    if ssl_context is None and not loopback_host and os.environ.get("PRIVATEATTEND_ALLOW_INSECURE_LAN") != "1":
        raise SystemExit(
            "LAN access requires HTTPS because camera frames and the access token are sensitive. "
            "Configure PRIVATEATTEND_TLS_CERT and PRIVATEATTEND_TLS_KEY, or bind to 127.0.0.1 for local testing. "
            "PRIVATEATTEND_ALLOW_INSECURE_LAN=1 is available only for a trusted, isolated test network."
        )

    print(f"PrivateAttend server listening on {host}:{port}")
    print(f"Admin access token: {ADMIN_TOKEN}")

    if ssl_context is None:
        print("WARNING: HTTP is not encrypted. Do not use this mode on a shared or untrusted network.")

    web.run(host=host, port=port, debug=False, threaded=True, ssl_context=ssl_context)


if __name__ == "__main__":
    main()