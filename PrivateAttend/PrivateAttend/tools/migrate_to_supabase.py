"""One-time upload of existing data/*.json into Supabase.  Run from the project root:
    python tools/migrate_to_supabase.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import supabase_store as db  # noqa: E402

if not db.ENABLED:
    sys.exit("Set SUPABASE_URL and SUPABASE_SERVICE_KEY in .env first.")


def read(name, default):
    path = ROOT / "data" / name
    return json.loads(path.read_text()) if path.is_file() else default


students = read("students.json", {})
for roll_no, s in students.items():
    db._upsert("students", [{"roll_no": roll_no, "name": s["name"], "department": s["department"]}], "roll_no")
db.save_professors(read("professors.json", {}))
db.save_classes(read("classes.json", []))
db.save_attendance(read("attendance.json", []))
print(f"Uploaded {len(students)} students, plus professors, classes and attendance.")
