"""Supabase (PostgREST) storage for PrivateAttend metadata.

Only names, departments, classes and attendance rows go to Supabase.
Face templates (.npy) always stay on the host laptop.
"""
import os
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_env_file():
    env_file = BASE_DIR / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()

URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
KEY = os.environ.get("SUPABASE_SERVICE_KEY", "").strip()
ENABLED = bool(URL and KEY)
TIMEOUT = 15


class SupabaseError(RuntimeError):
    pass


def _request(method, table, params=None, json=None, prefer=None, extra_headers=None):
    headers = {"apikey": KEY, "Content-Type": "application/json"}
    if not KEY.startswith("sb_"):  # legacy JWT keys also go in the Authorization header
        headers["Authorization"] = f"Bearer {KEY}"
    if prefer:
        headers["Prefer"] = prefer
    if extra_headers:
        headers.update(extra_headers)
    try:
        response = requests.request(method, f"{URL}/rest/v1/{table}", params=params, json=json,
                                    headers=headers, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise SupabaseError(f"Could not reach Supabase: {exc}") from exc
    if response.status_code >= 400:
        raise SupabaseError(f"Supabase {table} error {response.status_code}: {response.text[:200]}")
    return response


def _select_all(table, order):
    rows, start, page = [], 0, 1000
    while True:
        response = _request("GET", table, params={"select": "*", "order": order},
                            extra_headers={"Range": f"{start}-{start + page - 1}"})
        batch = response.json()
        rows.extend(batch)
        if len(batch) < page:
            return rows
        start += page


def _upsert(table, rows, conflict):
    if rows:
        _request("POST", table, params={"on_conflict": conflict}, json=rows,
                 prefer="resolution=merge-duplicates,return=minimal")


def _clean(row, drop=("created_at", "id")):
    return {k: v for k, v in row.items() if v is not None and k not in drop}


# ---- students -------------------------------------------------------------
def load_students():
    return {r["roll_no"]: {"name": r["name"], "department": r["department"]}
            for r in _select_all("students", "created_at.asc")}


def add_student(roll_no, name, department):
    if roll_no in load_students():
        return False
    _request("POST", "students", json=[{"roll_no": roll_no, "name": name, "department": department}],
             prefer="return=minimal")
    return True


def delete_student(roll_no):
    if roll_no not in load_students():
        return False
    _request("DELETE", "students", params={"roll_no": f"eq.{roll_no}"})
    return True


# ---- professors -----------------------------------------------------------
def load_professors():
    return {r["professor_id"]: {"name": r["name"], "code": r.get("code"), "subjects": r.get("subjects") or []}
            for r in _select_all("professors", "created_at.asc")}


def save_professors(professors):
    _upsert("professors", [{"professor_id": pid, "name": p.get("name", ""), "code": p.get("code"),
                            "subjects": p.get("subjects", [])} for pid, p in professors.items()],
            "professor_id")


# ---- classes --------------------------------------------------------------
def load_classes():
    return [_clean(r) for r in _select_all("classes", "class_id.asc")]


def save_classes(classes):
    cols = ("class_id", "professor_id", "course", "date", "status", "started_at", "closed_at")
    _upsert("classes", [{c: item.get(c) for c in cols} for item in classes], "class_id")


# ---- attendance -----------------------------------------------------------
def load_attendance():
    return [_clean(r) for r in _select_all("attendance", "id.asc")]


def save_attendance(records):
    """Insert only the records that are not stored yet (attendance is append-only)."""
    cols = ("class_id", "course", "professor_id", "roll_no", "name", "department", "score", "timestamp")
    key = lambda r: (str(r.get("class_id")), r.get("roll_no"), r.get("timestamp"))
    existing = {key(r) for r in load_attendance()}
    new_rows = [{c: r.get(c) for c in cols} for r in records if key(r) not in existing]
    if new_rows:
        _request("POST", "attendance", json=new_rows, prefer="return=minimal")
