> **Note:** this walkthrough was written before anti-spoofing and calibration were added. The core pipeline below is unchanged. Newer pieces: `app/liveness.py` (MiniFASNet passive liveness and head-turn yaw), `models/`, `tools/calibrate_*.py`, and `calibration.json`. See the main README for those.

# PrivateAttend — Face Recognition Attendance System

PrivateAttend marks student attendance automatically using a camera.
A professor starts a class (after proving who they are with their face), students sit in front of the camera, and the system recognizes each student and saves their attendance in a JSON file.

You can use it in two ways:

- **Command-line app** — a text menu that uses the laptop's own webcam (`python -m app.main`).
- **Browser app** — a web page (laptop or phone) served by the laptop (`python -m app.web_server`).

Both use the same face-recognition code.

Everything runs **locally on your laptop** — no cloud, no internet needed after the model is downloaded once. Only numbers (face "embeddings") are stored, **not face photos**. That is why it is called *Private*Attend.

> **This is a prototype, not a production security system.** It has no liveness / anti-spoof detection (a photo of a student could fool it), the match thresholds have not been calibrated on a test dataset, and the saved face numbers are not encrypted. Use it only with informed participants on a trusted network.

---

## Table of Contents

1. [Big Picture](#1-big-picture)
2. [Folder Structure](#2-folder-structure)
3. [Installation and Running](#3-installation-and-running)
4. [Key Concepts in Simple Words](#4-key-concepts-in-simple-words)
5. [Code Walkthrough, File by File](#5-code-walkthrough-file-by-file)
   - [config.py](#51-configpy--all-settings-in-one-place)
   - [camera.py](#52-camerapy--open-the-camera-in-one-place)
   - [detection.py](#53-detectionpy--find-faces-and-get-embeddings)
   - [quality.py](#54-qualitypy--reject-bad-frames)
   - [database.py](#55-databasepy--storing-data-in-json-files)
   - [enrollment.py](#56-enrollmentpy--register-a-student)
   - [professor.py](#57-professorpy--register-a-professor)
   - [class_session.py](#58-class_sessionpy--start-class-and-verify-professor)
   - [recognition.py](#59-recognitionpy--recognize-unknown-and-stable-frames)
   - [main.py](#510-mainpy--the-command-line-menu)
   - [web_server.py](#511-web_serverpy--the-browser-version)
   - [frontend/](#512-frontend--the-web-page)
6. [Complete Workflow, End to End](#6-complete-workflow-end-to-end)
7. [Data Files Explained](#7-data-files-explained)
8. [Settings You Can Tune](#8-settings-you-can-tune)
9. [Things To Know About The Current Code](#9-things-to-know-about-the-current-code)
10. [Next Steps](#10-next-steps)

---

## 1. Big Picture

The whole project is one pipeline:

```
Camera
  ↓
Face Detection        → "Where is the face in this picture?"
  ↓                      (InsightFace also straightens the face and
  ↓                       computes its embedding inside the same call)
Face Embedding        → "512 numbers that describe this face"
  ↓
Compare Embeddings    → "Which stored student has the most similar numbers?"
  ↓
Student Recognized    → roll_no + name + department + score
  ↓
Stable for 5 scans?   → "Same person again and again, not a fluke?"
  ↓
Save Attendance       → data/attendance.json
```

And the decision made for every new face:

```
New face
  ↓
Embedding (512 numbers, length 1)
  ↓
Compare with every student's 10 saved embeddings
  ↓
Each student's score = average of their 2 best matches
  ↓
Find the best and the second-best student
  ↓
Is the best score high enough (>= 0.70)?
  ├── NO  → UNKNOWN
  └── YES → Is the best clearly ahead of the second best (gap >= 0.05)?
              ├── YES → RECOGNIZED (count one more scan for this student)
              └── NO  → UNKNOWN (too close to call)
```

---

## 2. Folder Structure

```
PrivateAttend/
│
├── app/                         ← all the Python code
│   ├── config.py                  every setting in one place
│   ├── camera.py                  open_camera(): the only place the webcam is opened
│   ├── detection.py               loads the face model; find faces + embeddings
│   ├── quality.py                 reject small / blurry / dark frames
│   ├── database.py                read/write the JSON "database"
│   ├── enrollment.py              register a student (10 samples)
│   ├── professor.py               register a professor
│   ├── class_session.py           start class + verify professor (command line)
│   ├── recognition.py             recognize students + mark attendance
│   ├── main.py                    command-line menu
│   └── web_server.py              Flask server: API for the browser version
│
├── frontend/                    ← the web page used by the browser version
│   ├── index.html                 page layout
│   ├── assets/                    app.js, style.css, banner image
│
├── data/
│   ├── students.json              student details
│   ├── professors.json            professor details
│   ├── subjects.json              (reserved for future use)
│   ├── classes.json               every class that was started
│   ├── attendance.json            every attendance record
│   ├── templates/                 student face embeddings  (<roll_no>.npy)
│   └── professor_templates/       professor face embeddings (<id>.npy)
│
├── requirements.txt
└── README.md
```

> There is **no `embedding.py`** and **no `alignment.py`**. InsightFace already straightens each face and computes its embedding inside `detect_faces()`, so the code reads `face.normed_embedding` directly.

---

## 3. Installation and Running

Install from the project folder (the one that contains `requirements.txt`):

```bash
pip install -r requirements.txt
```

| Library | Why we need it |
|---|---|
| **insightface** | Ready-made AI models for face detection **and** face recognition (embeddings) |
| **onnxruntime** | The engine that actually runs the InsightFace model files (use `onnxruntime-gpu` if you have a CUDA GPU) |
| **opencv-python** | Camera input, drawing boxes/text, image processing |
| **numpy** | Images and embeddings are arrays; all the maths uses it |
| **Flask** | The small web server used by the browser version |

Think of it like this:

- **InsightFace** = the AI model / toolkit
- **ONNX** = the file format the model is stored in
- **ONNX Runtime** = the software that runs that model file

The first run downloads the `buffalo_s` model automatically (needs internet only once).

### Option A: Command-line app (laptop webcam)

Run from the project folder:

```bash
python -m app.main
```

### Option B: Browser app on the laptop

```powershell
$env:PRIVATEATTEND_HOST = "127.0.0.1"
$env:PRIVATEATTEND_PORT = "8000"
python -m app.web_server
```

Open <http://127.0.0.1:8000>. The terminal prints an **access token**; type it into the page. This one command serves both the web page and the API.

### Option C: Browser app from a phone

Phone browsers allow the camera only on **HTTPS** pages, so the laptop needs a certificate the phone trusts.

1. Find the laptop's IPv4 address, for example `192.168.1.50`.
2. Install [mkcert](https://github.com/FiloSottile/mkcert), then from the project folder:
   ```powershell
   mkcert -install
   mkcert -cert-file ".\certs\phone-lan.pem" -key-file ".\certs\phone-lan-key.pem" <laptop-ip> localhost 127.0.0.1
   ```
3. Send **only** `rootCA.pem` (the folder is shown by `mkcert -CAROOT`) to the phone and install it as a trusted CA certificate. Never send `rootCA-key.pem`.
4. Start the server:
   ```powershell
   $env:PRIVATEATTEND_HOST = "0.0.0.0"
   $env:PRIVATEATTEND_PORT = "8000"
   $env:PRIVATEATTEND_TLS_CERT = ".\certs\phone-lan.pem"
   $env:PRIVATEATTEND_TLS_KEY = ".\certs\phone-lan-key.pem"
   python -m app.web_server
   ```
5. On the phone open `https://<laptop-ip>:8000`, enter the access token and allow the camera.

If it does not load: both devices must be on the same network, the IP must be current, the firewall must allow Python, and the network must not block device-to-device traffic (some campus Wi-Fi does). A certificate warning means the phone has not trusted `rootCA.pem`, or the certificate was made for a different IP.

Web server environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `PRIVATEATTEND_HOST` | `0.0.0.0` | Which network interface to listen on. `127.0.0.1` = this laptop only |
| `PRIVATEATTEND_PORT` | `8000` | Port |
| `PRIVATEATTEND_ADMIN_TOKEN` | random each start | Fixed access token, if you prefer |
| `PRIVATEATTEND_TLS_CERT` / `PRIVATEATTEND_TLS_KEY` | unset | HTTPS certificate and key |
| `PRIVATEATTEND_ALLOW_INSECURE_LAN` | unset | `1` allows plain HTTP on a LAN, for a short test on an isolated network only |

---

## 4. Key Concepts in Simple Words

**Frame** — one single picture from the camera. Video = many frames per second.

**Face detection** — finding *where* a face is. Output is a box (`bbox`) and 5 landmark points (both eyes, nose, both mouth corners).

**Landmarks** — the 5 key points on the face. They tell us how the face is rotated/tilted.

**Face alignment** — rotating, shifting and scaling the face so every face looks the same size and position (112×112). InsightFace does this by itself before computing the embedding.

**Embedding** — a list of **512 numbers** that describes one face image. Same person → very similar numbers. Different person → different numbers. This is what we store instead of photos.

**Normalization** — dividing the 512 numbers by their length so the total length becomes exactly 1. After this, comparing two faces is a simple multiplication (a dot product). InsightFace gives this version as `face.normed_embedding`.

**Cosine similarity** — a score telling how similar two embeddings are:

| Score | Meaning |
|---|---|
| close to **1.0** | almost certainly the same person |
| around **0.7** | borderline (our threshold) |
| close to **0** or below | different people |

**Template** — the saved embeddings of one person (10 × 512 numbers), stored as a `.npy` file (NumPy's file format for arrays).

**Threshold** — the minimum score needed to say "yes, this is that student". Here: `0.70`.

**Terms people mix up:** one *feature* is one number; one *embedding* is all 512 numbers of one face image; one *template* is a person's 10 embeddings.

---

## 5. Code Walkthrough, File by File

---

### 5.1 `config.py` — All settings in one place

Instead of writing numbers like `0.70` or `5` inside many files, they live here. To change behaviour, change it **once** here and restart the program.

| Setting | Value | What it does |
|---|---|---|
| `CAMERA_ID` | `0` | Which camera to use. `0` = laptop webcam, `1` = second camera |
| `DETECTION_SIZE` | `(640, 640)` | Size the face detector works at. Bigger = finds smaller faces but slower |
| `RECOGNITION_THRESHOLD` | `0.70` | Minimum similarity to accept a match. Higher = stricter |
| `AMBIGUOUS_MARGIN` | `0.05` | If best and second-best student are closer than this, we refuse to decide |
| `REQUIRED_FRAMES` | `5` | A student must be recognized in 5 scans in a row before attendance is saved |
| `MIN_FACE_SIZE`, `MIN_BLUR_SCORE`, `MIN_BRIGHTNESS`, `MAX_BRIGHTNESS` | `80`, `50`, `40`, `220` | Intended quality limits (but see [section 9](#9-things-to-know-about-the-current-code): `quality.py` does not read them yet) |
| `CAPTURE_INSTRUCTIONS` | list of 10 | The pose shown for each enrollment sample ("LOOK LEFT", etc.) |
| `NUMBER_OF_SAMPLES` | `len(CAPTURE_INSTRUCTIONS)` = 10 | Embeddings saved per person |
| `PROFESSOR_CODE` | `"12345"` | Secret code to start a class. **Change this.** |
| `DEPARTMENTS` | DSE, EECS, Chemical | A list of departments (not enforced by the code) |

**Example of why `AMBIGUOUS_MARGIN` exists:** best score = 0.82, second best = 0.80. The difference is 0.02, smaller than 0.05, so the system is not sure whom it is looking at. Instead of guessing and marking the wrong person, it treats the face as **UNKNOWN**.

---

### 5.2 `camera.py` — Open the camera in one place

**Goal:** be the **only** place in the project that opens the webcam. Other files call `open_camera()` instead of repeating the camera code.

```python
import cv2
from config import CAMERA_ID
```
`cv2` is OpenCV. `CAMERA_ID` comes from `config.py`. (The file also has a `try/except` so it works both as `python -m app...` and when run directly.)

```python
def open_camera():
    cap = cv2.VideoCapture(CAMERA_ID)

    if not cap.isOpened():
        print(f"Could not open camera {CAMERA_ID}.")
        cap.release()
        return None

    return cap
```
- `cv2.VideoCapture(CAMERA_ID)` creates the **camera object**. The number is the hardware camera index: `0` = first camera, `1` = second.
- `cap.isOpened()` is a safety check. If the camera is busy or not connected, we print a message, release it and return `None` instead of crashing.
- Otherwise it returns the opened camera `cap`.

How other files use it:

```python
cap = open_camera()
if cap is None:
    return          # could not open the camera
```

`enrollment.py` and `class_session.py` both do this.

```python
def start_camera():
    cap = open_camera()
    ...
    while True:
        ret, frame = cap.read()
        ...
        cv2.imshow("Camera", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
```
`start_camera()` is a small test: it shows live video until you press `q`. Run `python -m app.camera` to check that your webcam works before anything else.

What `cap.read()` returns (used everywhere in the project):
- `ret` → `True/False`: was the frame captured?
- `frame` → a 3D numpy array (height × width × 3 colours: Blue, Green, Red) = the picture.

`cv2.waitKey(1) & 0xFF` waits 1 millisecond for a key press (it also lets the window refresh); `ord("q")` is the code of the letter `q`.

---

### 5.3 `detection.py` — Find faces and get embeddings

**Goal:** given a frame, return every face with its box, landmarks and embedding.

```python
from insightface.app import FaceAnalysis
```
`FaceAnalysis` is InsightFace's all-in-one tool: detector + landmark finder + recognition model.

```python
face_app = FaceAnalysis(
    name="buffalo_s",
    allowed_modules=["detection", "recognition"]
)

face_app.prepare(ctx_id=0, det_size=DETECTION_SIZE)
```
- `buffalo_s` → the small pretrained model pack (a face detector and an ArcFace-style recognition model).
- `allowed_modules=[...]` → load **only** the detector and the recognizer, skipping age/gender/3D models. Saves memory and time.
- `prepare()` loads the models into memory **once**, when the file is first imported (not on every frame, which would be extremely slow). `ctx_id=0` means "first GPU if there is one"; with the CPU-only `onnxruntime` it simply runs on the CPU. `det_size=(640, 640)` is the detection size.

```python
def detect_faces(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    if np.mean(l_channel) < 85:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        frame = cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR)

    faces = face_app.get(frame)

    for face in faces:
        face.bbox = face.bbox.astype(int)

    return faces
```

Step by step:

1. **Convert to LAB colour.** In LAB, **L** is lightness and **A, B** are colour. This lets us change brightness without changing colours.
2. **Is the frame dark?** If the average lightness is below 85 (out of 255), apply **CLAHE**.
3. **CLAHE** (Contrast Limited Adaptive Histogram Equalization) boosts contrast in dark pictures. *Adaptive* = it works on each tile of an 8×8 grid separately, so a dark corner and a bright window are each fixed for themselves. *Contrast limited* (`clipLimit=2.0`) = it does not over-stretch, so camera noise is not blown up. It is applied only to the L channel, so colours stay the same.
4. **`face_app.get(frame)`** does the real work in one call: finds every face, predicts 5 landmarks, aligns each face to 112×112, and runs the recognition network. For each face you get:

| Attribute | Meaning |
|---|---|
| `face.bbox` | `[x1, y1, x2, y2]` — corners of the box around the face |
| `face.kps` | 5 landmark points |
| `face.det_score` | how confident the detector is |
| `face.normed_embedding` | the **512 numbers**, already scaled to length 1 |

5. **`bbox.astype(int)`** turns the box coordinates into whole numbers so they can be used directly to crop and draw rectangles.

0 faces → empty list. 3 faces → list of 3. That is how the project supports **one or many faces** in a frame.

> **Detection size:** the frame is resized to fit inside 640×640 before searching. Bigger = finds small/far faces but slower. The recognition model always receives a 112×112 aligned face, so detection size does not change the embedding.

---

### 5.4 `quality.py` — Reject bad frames

**Goal:** never save a face that is too small, too blurry or badly lit. One bad enrollment sample would hurt recognition for that student.

#### `check_face_size(face)`
```python
x1, y1, x2, y2 = face.bbox
width = x2 - x1
height = y2 - y1
if width < 80 or height < 80:
    return False
```
A face smaller than 80×80 pixels means the person is too far from the camera → reject.

#### `check_blur(frame, face)`
```python
x1 = max(0, int(x1))
y2 = min(frame.shape[0], int(y2))
...
face_image = frame[y1:y2, x1:x2]
```
Crops the face. `max(0, …)` and `min(frame.shape…)` stop the box from going outside the picture.

```python
gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
if blur_score < 50:
    return False
```
- Convert to grayscale (colour is not needed to measure sharpness).
- The **Laplacian** finds edges. A sharp image has strong edges → high variance. A blurry image has weak edges → low variance.
- Below 50 = too blurry.

#### `check_brightness(frame, face)`
```python
brightness = gray.mean()
if brightness < 40:  return False   # too dark
if brightness > 220: return False   # too bright
```
Average pixel value of the face (0 = black, 255 = white).

#### `check_quality(frame, face)`
Runs all three checks. If **any one fails → `False`**. All three pass → `True`.

This is used only at **enrollment**, when saving the permanent templates.

---

### 5.5 `database.py` — Storing data in JSON files

**Goal:** one place that handles reading and writing of all data. Other files call these functions and never touch JSON directly. (Later, this is the file you would change to connect a real database.)

```python
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
```
`__file__` = this file. `.parent.parent` goes up two levels to the project root, so paths work **no matter where you run the program from**.

```python
STUDENT_FILE, PROFESSOR_FILE, SUBJECT_FILE, CLASS_FILE, ATTENDANCE_FILE
```
Full paths to the five data files.

#### `is_valid_id(text)`
Accepts only letters, digits, `_` and `-` (and not empty). Used for roll numbers and professor IDs, so strange characters cannot end up in file names.

#### `create_files()`
Creates the `data/` folder and any missing JSON file with an empty start:
- `students.json`, `professors.json`, `subjects.json` start as `{}` (a dictionary keyed by ID)
- `classes.json`, `attendance.json` start as `[]` (a list of records)

So the app works on a fresh install.

#### `load_json(file_path)` / `save_json(file_path, data)`
Generic read/write helpers (`indent=4` makes the JSON readable). Both call `create_files()` first, so a missing file never crashes the program.

#### Students
- `load_students()` / `save_students()`
- `add_student(roll_no, name, department)` → returns `False` if the roll number already exists, otherwise saves it and returns `True`
- `delete_student(roll_no)` → removes the entry, returns `True`/`False` (it does **not** delete the `.npy` file; see [section 9](#9-things-to-know-about-the-current-code))

#### Professors, Subjects, Classes, Attendance
Simple `load_...()` / `save_...()` pairs.

`save_attendance()` is flexible: you can give it the full list, or one record (a dict), and it appends or overwrites accordingly.

---

### 5.6 `enrollment.py` — Register a student

**Goal:** collect 10 good face embeddings of a student from different angles and save them.

**Why 10 samples instead of 1?** People look different from different angles and in different lighting. With 10 samples, recognition is far more reliable.

#### `capture_face_templates(window_title)` — the camera part
This function is **shared**: students use it here, and professors use it from `professor.py`.

```python
cap = open_camera()
if cap is None:
    return None
```
Uses `camera.py`. If the camera cannot open, stop.

```python
while len(embeddings) < len(CAPTURE_INSTRUCTIONS):
    ret, frame = cap.read()
    ...
    faces = detect_faces(frame)
```
Loop until all 10 poses are captured. If frames fail to arrive 30 times in a row, it gives up with a message (a camera can drop a frame now and then; one failure is tolerated).

For each frame, three cases:

| Case | What happens |
|---|---|
| **0 faces** | Shows "No face detected - improve lighting and face the camera" |
| **more than 1 face** | Shows "Only one face must be visible". Nothing can be captured, so another person cannot sneak into someone's template |
| **exactly 1 face** | Runs `check_quality`. Good → green box and "Press SPACE to capture this pose". Bad → "Face quality is low - move closer, hold still, and improve lighting" |

```python
if key == ord(" ") and valid_face:
    embeddings.append(faces[0].normed_embedding)
```
The person presses **SPACE** to capture, only when the face is valid. The embedding is read straight from the face and added to the list. Press **Q** to cancel (nothing is saved).

The screen shows the current pose from `CAPTURE_INSTRUCTIONS` ("LOOK LEFT", …) and `Captured 3/10`.

```python
return np.asarray(embeddings, dtype=np.float32)
```
Returns a `(10, 512)` float32 array. The `finally:` block always releases the camera and closes the windows, even if something goes wrong.

#### `enroll_student()` — student information and saving
```python
roll_no = input("Enter roll number: ").strip()
name = input("Enter student name: ").strip()
department = input("Enter department: ").strip()
```
`.strip()` removes accidental spaces. Then the checks: valid ID characters, name not empty, department not empty, roll number not already enrolled.

After the capture:
```python
np.save(template_path, embeddings)          # data/templates/<roll_no>.npy
saved = add_student(roll_no, name, department)

if not saved:
    template_path.unlink(missing_ok=True)   # undo the file if the JSON save failed
```
The `.npy` file is written, then the student is added to `students.json`. If adding fails, the `.npy` is removed, so you never get a half-finished enrollment.

---

### 5.7 `professor.py` — Register a professor

**Goal:** register the professor's face. Later it is used to start a class, so a student cannot do it.

```python
professor_id = input("Enter professor ID: ").strip()
name = input("Enter professor name: ").strip()
```
Checks: valid ID characters, name not empty, ID not already registered.

```python
embeddings = capture_face_templates("Professor Enrollment")
```
Reuses the same 10-pose capture as students (from `enrollment.py`), so there is only one copy of that code.

```python
np.save(file_path, embeddings)               # data/professor_templates/<id>.npy
professors[professor_id] = {"name": name, "code": PROFESSOR_CODE, "subjects": []}
save_professors(professors)
```
- face numbers → `data/professor_templates/<id>.npy`
- details → `professors.json`

Note that the `code` saved is just the shared `PROFESSOR_CODE` from `config.py`.

---

### 5.8 `class_session.py` — Start class and verify professor

**Goal (command-line version):** control the life of a class: check the professor → take attendance → close the class.

#### `cosine_similarity(a, b)`
```python
a = a / np.linalg.norm(a)
b = b / np.linalg.norm(b)
return np.dot(a, b)
```
Normalize both, then `np.dot` (multiply and add). Result between -1 and 1; higher = more similar.

#### `verify_professor(professor_id, cap=None)`
Checks the professor's **live face** against the saved template.

```python
templates = np.load(file_path)       # the professor's 10 saved embeddings
```
If the file is missing → "Professor biometric data not found." and fail.

```python
own_camera = cap is None
if own_camera:
    cap = open_camera()
```
The function can **reuse a camera that is already open** (`cap` passed in) or open its own. `own_camera` remembers who must close it. This avoids opening the camera twice, which often breaks on Windows.

Inside the loop:
```python
if len(faces) == 1:
    embedding = faces[0].normed_embedding
    best_score = highest cosine similarity against the 10 stored embeddings
    if best_score >= RECOGNITION_THRESHOLD:     # 0.70
        "PROFESSOR VERIFIED"  → verified = True → stop
```
- Exactly **one** face is required. 0 or many faces → "SHOW ONE FACE".
- The score is the **best single** match out of the 10 templates.
- In the command-line version, **one** frame at or above 0.70 is enough. (The browser version asks for 3 good frames in a row.)
- `Q` cancels.

Failed frames are tolerated up to 30 times in a row.

#### `start_class()` — the professor's login flow

| Step | Code | Purpose |
|---|---|---|
| 1 | Ask professor ID, check it exists in `professors.json` | Is this a real professor? |
| 2 | Ask name, compare with stored name | Second identity check |
| 3 | Ask code, compare with `PROFESSOR_CODE` | Something-you-know check |
| 4 | Ask course name (cannot be empty) | Which subject is this class for? |
| 5 | `date.today()` | Automatic class date |
| 6 | `open_camera()`, then `for _ in range(10): cap.read()` | Throw away the first 10 frames; webcams give dark/blurry frames right after starting |
| 7 | `verify_professor(...)` | Face check — the strongest check |
| 8 | Create the class record, `class_id = len(classes) + 1` | A number for this class |
| 9 | Save into `classes.json` with `"status": "active"` | Record that the class started |
| 10 | Call `recognize(...)` | Start taking attendance |

**Three layers of security:** ID/name → secret code → face.

```python
try:
    recognize(class_id, course, professor_id, cap)
finally:
    cap.release()
    cv2.destroyAllWindows()
    ... set status = "closed" ...
```
`try / finally` guarantees that **even if the program crashes**, the camera is released and the class is marked `"closed"`. Otherwise classes could stay "active" forever.

---

### 5.9 `recognition.py` — Recognize, Unknown and Stable frames

This is the **heart of the project**. Both the command-line app and the web server use `identify_student()`.

#### `verify_score(query_embedding, stored_embeddings)` — one student's score
```python
for stored_embedding in stored_embeddings:
    scores.append(float(np.dot(stored_embedding, query_embedding)))

scores.sort(reverse=True)
return (scores[0] + scores[1]) / 2
```
Compare the live face with each of the student's 10 saved embeddings. Because both are normalized, `np.dot` **is** the cosine similarity. Then take the **average of the two best scores**.

*Why the top-2 average and not the single best?* One lucky match could give a high score by chance. Two good matches agreeing is more trustworthy. (If a student has only one template, that one score is used.)

#### `identify_student(query_embedding, templates)` — "Who is this face?"
`templates` is a dictionary:
```
templates = {
    "24117": array of shape (10, 512),
    "24116": array of shape (10, 512),
    ...
}
```

```python
for student_id in templates:
    score = verify_score(query_embedding, templates[student_id])

    if best_id is None or score > best_score:
        second_score = best_score      # old best becomes second best
        best_score = score
        best_id = student_id
    elif second_score is None or score > second_score:
        second_score = score
```
Goes through every student and keeps track of the **best and second-best**.

Then the decision rules, in this order:

| Condition | Result |
|---|---|
| No students with templates | `("UNKNOWN", -1.0)` |
| `best_score < 0.70` | `("UNKNOWN", best_score)` |
| `best_score − second_score < 0.05` | `("UNKNOWN", best_score)` — too close to call |
| otherwise | `(best_id, best_score)` — recognized |

So there are only two kinds of result: a student ID, or the word `"UNKNOWN"`. Returning UNKNOWN for a close call, instead of guessing, prevents **marking the wrong student**, which is much worse than not marking anyone.

#### `recognize(class_id, course, professor_id, cap)` — the live attendance loop (command line)

**Preparation**
```python
students = load_students()
templates = {}     # for each student, load data/templates/<id>.npy
pending_frames = {}   # student → how many scans in a row they were recognized
marked = []           # students already marked in this class
attendance = []       # new records for this class
```
If nobody has a template, it prints a message and returns.

**Inside the loop, for every frame:**
```python
faces = detect_faces(frame)
for face in faces:
    embedding = face.normed_embedding
    student_id, score = identify_student(embedding, templates)
```
Handles **multiple faces**: every face in the picture is processed.

- **Recognized** → green box with the name and score.
- **UNKNOWN** → red box, "UNKNOWN 0.42". No attendance.

**Temporal stability (5 scans in a row):**
```python
pending_frames[student_id] += 1
if pending_frames[student_id] >= REQUIRED_FRAMES:
    ... create the attendance record, add to `marked` ...
```
Each scan where the student is recognized adds 1 to their counter. At **5** the record is created, and the student is added to `marked` so they are never recorded twice in the same class.

```python
for student_id in list(pending_frames):
    if student_id not in visible_student_ids and student_id not in marked:
        pending_frames[student_id] = 0
```
If a student **disappears from the frame**, their counter goes back to 0. So it really means 5 in a row, which filters out one-frame mistakes and people just walking past.

Each record contains: `class_id`, `course`, `professor_id`, `roll_no`, `name`, `department`, `score` and an ISO `timestamp`.

**Ending the class:** press `Q`. Then all new records are added to `attendance.json` in one go:
```python
records = load_attendance()
records.extend(attendance)
save_attendance(records)
```

---

### 5.10 `main.py` — The command-line menu

**Goal:** one simple menu that connects everything.

```python
from class_session import start_class
from enrollment import enroll_student
from database import load_students, delete_student
from professor import enroll_professor
```

| Choice | Calls | What happens |
|---|---|---|
| 1 | `enroll_student()` | Register a student's face |
| 2 | `start_class()` | Professor login → attendance → close class |
| 3 | `show_students()` | List all students |
| 4 | `delete_student_menu()` | Remove a student |
| 5 | `enroll_professor()` | Register a professor's face |
| 6 | `break` | Exit |

---

### 5.11 `web_server.py` — The browser version

**Goal:** let a phone or laptop browser do the same job. The browser **only** shows the camera and the screen; all face recognition happens on the laptop. The browser sends one JPEG frame at a time to the laptop, and the laptop answers with boxes and names.

It uses a small **Flask** server. It reuses `detect_faces`, `check_quality` and `identify_student`, so the recognition rules are identical to the command-line version.

#### Safety features
| Feature | How |
|---|---|
| **Access token** | Every API call must send `X-PrivateAttend-Token`. The server prints the token at startup. It is compared with `hmac.compare_digest` |
| **HTTPS rule** | If the server listens on the network (not `127.0.0.1`) without a certificate, it refuses to start, unless `PRIVATEATTEND_ALLOW_INSECURE_LAN=1` |
| **Frame limits** | Request body up to 8 MB; one image up to 6 MB; must be a real image |
| **No saved images** | Frames are decoded in memory (`cv2.imdecode`) and discarded |
| **Thread lock** | `state_lock` stops two requests from writing the JSON files at the same moment |
| **Template cache** | Student templates are loaded once and reused until a student is enrolled or deleted |

#### The API (what the frontend calls)

| Endpoint | What it does |
|---|---|
| `GET /` and `/assets/...` | Serves the web page files from `frontend/` |
| `GET /api/health` | Simple "is it running" check |
| `GET /api/dashboard` | Returns students, professors, classes, attendance and the active class |
| `POST /api/enrollments` | Starts an enrollment: checks ID, name, department (and the code for professors); returns a `session_id` and the first pose prompt |
| `POST /api/enrollments/<id>/capture` | Receives one frame. Needs exactly one face and good quality; stores the embedding. After 10, saves the `.npy` and the JSON record. Sessions expire after 15 minutes |
| `DELETE /api/students/<id>` | Deletes the student **and** their `.npy` file |
| `POST /api/classes/start` | Checks the code, professor and course, and that no other class is active; returns a `challenge_id` |
| `POST /api/classes/verify` | Receives a frame of the professor's face. Needs score ≥ 0.70 on **3 frames in a row** within 3 minutes; then creates the class |
| `POST /api/attendance/scan` | Receives a frame during a class; recognizes every face and counts scans; returns face boxes and any newly marked students |
| `POST /api/classes/<id>/close` | Marks the class closed |

#### How a scan works (`/api/attendance/scan`)
```python
for face in detect_faces(frame):
    embedding = face.normed_embedding
    student_id, score = identify_student(embedding, templates)
    ...
    scan_streaks[(class_id, scanner_id, student_id)] += 1
    if streak >= REQUIRED_FRAMES and not already marked:
        → create the attendance record
```
- `scanner_id` is a random ID made by each browser, so two phones scanning the same class keep **separate** counters.
- A student not seen in this scan has their counter removed → **5 in a row** again.
- Before saving, it checks again that this student is not already recorded for this class (two devices could mark the same student at the same time).
- The record is saved **immediately** (unlike the command-line version, which saves at the end).
- The reply contains each face's box, label and score, which the page draws over the video.

---

### 5.12 `frontend/` — The web page

Plain HTML, CSS and JavaScript. No build step. It is **not changed** by the code cleanup.

| File | Role |
|---|---|
| `index.html` | Layout: welcome screen, access-token box, tabs (Overview, Students, Professors, Classes & attendance), camera pop-up |
| `assets/app.js` | All the behaviour (below) |
| `assets/style.css` | Styling |

What `app.js` does:
- Saves the access token in the browser (`localStorage`) and adds it to every request.
- Asks for the camera with `getUserMedia({ video: { facingMode: "user" } })`.
- Draws the current frame on a canvas and turns it into a JPEG (`toDataURL("image/jpeg", 0.78)`) to send.
- **Enrollment:** shows the pose prompt, sends a frame on each capture button press, and shows a progress bar.
- **Class start:** sends frames to `/api/classes/verify` until the professor is verified.
- **Attendance:** `setInterval(scanFrame, 800)` sends a frame **every 0.8 seconds** to `/api/attendance/scan`, then draws the returned boxes and names on an overlay. 5 scans ≈ 4 seconds.
- Loads the dashboard, lets you delete a student, close a class, and **export attendance as CSV**.

---

## 6. Complete Workflow, End to End

### A. One-time setup
```
Enroll Professor (menu 5, or Professors tab)
   ↓
Camera captures 10 good embeddings
   ↓
data/professor_templates/<id>.npy   +   professors.json
```

### B. Registering each student
```
Enroll Student (menu 1, or Students tab)
   ↓
Roll no, name, department   →   validated
   ↓
For each of the 10 poses:
    Camera → detect face → exactly one face? → quality OK? → SPACE → embedding kept
   ↓
All 10 collected?
   ↓
data/templates/<roll_no>.npy   +   students.json
```

### C. Taking attendance
```
Start Class (menu 2, or Classes tab)
   ↓
ID → name → secret code → course name
   ↓
Face verification of the professor (score >= 0.70)
   ↓
classes.json: new class, status = "active"
   ↓
┌──────────────── live loop ────────────────────┐
│ Frame → detect all faces                      │
│   ↓                                           │
│ face.normed_embedding                         │
│   ↓                                           │
│ identify_student(): top-2 score per student   │
│   ↓                                           │
│ >= 0.70 and ahead by >= 0.05?                 │
│   ↓                                           │
│ recognized 5 scans in a row?                  │
│   ↓                                           │
│ save record in attendance.json                │
└───────────────────────────────────────────────┘
   ↓
Close the class (Q in command line, button in browser)
   ↓
classes.json: status = "closed"
```

### D. Which file does what in each stage

| Stage | Files involved |
|---|---|
| Camera | `camera.py`, `config.py` |
| Detection + embedding | `detection.py` |
| Quality | `quality.py` |
| Enrollment | `enrollment.py`, `professor.py`, `database.py` |
| Recognition | `recognition.py` |
| Class control (command line) | `class_session.py` |
| Menu | `main.py` |
| Browser version | `web_server.py`, `frontend/` |
| Storage | `database.py` |

---

## 7. Data Files Explained

**`data/students.json`**
```json
{
    "24117": { "name": "Asha Rao", "department": "DSE" }
}
```
Keyed by roll number.

**`data/professors.json`**
```json
{
    "8306": { "name": "ABC", "code": "12345", "subjects": [] }
}
```

**`data/classes.json`**
```json
[
    { "class_id": 1, "professor_id": "8306", "course": "CV",
      "date": "2026-10-01", "status": "closed" }
]
```
`status` is `"active"` while the class is running and `"closed"` after. Classes started from the browser also have `started_at` and `closed_at`.

**`data/attendance.json`**
```json
[
    { "class_id": 7, "course": "CV", "professor_id": "8306",
      "roll_no": "24116", "name": "Amit", "department": "DSE",
      "score": 0.8583, "timestamp": "2026-10-03T16:44:59" }
]
```
Older records may have separate `date` and `time` fields instead of `timestamp`.

**`data/templates/<roll_no>.npy`** — a NumPy array of shape `(10, 512)`: 10 samples × 512 numbers, about 20 KB. **No photos are stored anywhere.** Load it with `np.load("data/templates/24117.npy")`.

---

## 8. Settings You Can Tune

| Problem you see | Setting to change (in `config.py`) |
|---|---|
| A wrong person gets marked | Increase `RECOGNITION_THRESHOLD` (e.g. 0.75) |
| Real students show as UNKNOWN | Decrease `RECOGNITION_THRESHOLD` (e.g. 0.65), or re-enroll them in better light |
| Too many "close call" rejections | Decrease `AMBIGUOUS_MARGIN` |
| Attendance marked too fast / by mistake | Increase `REQUIRED_FRAMES` |
| Attendance takes too long | Decrease `REQUIRED_FRAMES` |
| Wrong camera opens | Change `CAMERA_ID` to `1` |
| Small / distant faces are missed | Increase `DETECTION_SIZE` (slower) |
| Anyone can start a class | Change `PROFESSOR_CODE` |

Restart the program after changing `config.py`.

---

## 9. Things To Know About The Current Code

These are not bugs that stop the app. They are good to know, and good topics for a viva or report.

1. **Quality limits are hard-coded.** `quality.py` uses `80`, `50`, `40`, `220` directly. The matching values in `config.py` (`MIN_FACE_SIZE`, …) are not read yet, so changing them there has no effect. `DEPARTMENTS` in `config.py` is not used either.
2. **No liveness detection.** A printed photo or a photo on a phone could pass as a student, or even as the professor.
3. **Thresholds are not calibrated.** `0.70` and `0.05` were chosen by judgement. In our six-student data, different people's templates never exceeded a similarity of 0.285, but some genuine live matches score only 0.71 to 0.76, close to the threshold. A proper test with false-accept and false-reject rates is still to be done.
4. **The professor code is shared.** `PROFESSOR_CODE` is one common code in `config.py`, not a separate code per professor.
5. **Closing a class is weakly protected.** Command line: anyone can press `Q`. Browser: the access token is enough. Neither asks for the professor's face again.
6. **The professor face check differs.** Command line: one frame at or above 0.70 passes. Browser: 3 frames in a row.
7. **The command-line version saves at the end.** Attendance records are written to `attendance.json` only when you press `Q`. If the program crashes before that, that class's records are lost. The browser version saves immediately.
8. **Deleting a student from the command line** removes the entry from `students.json` but leaves the `.npy` file on disk. The browser's delete removes both.
9. **Templates are not encrypted.** Embeddings are not photos, but research has shown that faces can be partly reconstructed from them. Protect the laptop account, backups, and the `data/` folder. Do not share or commit `data/` or any `.pem` files.
10. **Private keys.** The `.pem` files (kept in `certs/`) are the HTTPS certificate and key for phone access. They are git-ignored; keep them private.
11. **Small test group.** Accuracy on a larger, more varied group is unmeasured. The `buffalo_s` model is the small one; `buffalo_l` is more accurate but slower.
12. **Attendance records from different versions** can have slightly different fields (`date` + `time` vs `timestamp`).

---

## 10. Next Steps

Suggested order:

1. **Add liveness detection** (an anti-spoof model, or a blink / head-turn challenge).
2. **Measure accuracy:** collect genuine and impostor test attempts, draw an ROC curve, report false-accept and false-reject rates, and pick the threshold from data.
3. **Read quality limits from `config.py`** so one file controls all settings.
4. **Protect the data:** encrypt the `.npy` files, and use per-professor codes stored as hashes instead of one shared code.
5. **Strengthen closing a class** with a professor face check.
6. **Try `buffalo_l`** (change the `name` in `detection.py`) on a larger group.
7. **Central database:** because every file reads and writes through `database.py`, moving from JSON to SQLite or PostgreSQL only needs changes in that file.
