# Calibrating on Google Colab

The quickest route: open `notebooks/PrivateAttend_calibration.ipynb` in Colab (File > Upload notebook) and run it top to bottom. It installs everything, runs the calibration on LFW, and displays all graphs and statistics inline. The steps below are the same thing done by hand.

Each run writes `reports/recognition/` (report.md, report.json and 7 PNG graphs) in addition to `calibration.json`. Commit `reports/` to your repository to showcase the results.

Run these once, then bring `calibration.json` back into the repo. A CPU runtime is fine (a GPU does not speed this up). LFW takes roughly 10-20 minutes.

## 1. Install and load the project

New Colab notebook. **Cell 1:**

```python
!pip install -q insightface onnxruntime opencv-python-headless scikit-learn matplotlib
```

If this fails while building `insightface`, run this instead and retry:

```python
!pip install -q cython numpy
!pip install -q insightface --no-build-isolation
!pip install -q onnxruntime opencv-python-headless scikit-learn matplotlib
```

**Cell 2:** get the code, either by uploading `PrivateAttend_github_ready.zip`

```python
from google.colab import files
files.upload()          # pick the zip
!unzip -q -o PrivateAttend_github_ready.zip
%cd PrivateAttend
```

or by cloning once it is on GitHub:

```python
!git clone https://github.com/<your-username>/PrivateAttend.git
%cd PrivateAttend
```

## 2. Recognition threshold (public data, LFW)

Quick smoke test first (about 2 minutes):

```python
!python tools/calibrate_recognition.py --lfw --max-people 40 --no-write
```

Then the real run:

```python
!python tools/calibrate_recognition.py --lfw --template-size 5 --target-far 0.001 --repeats 10
```

It prints a table like:

```
target FAR | threshold | margin |     FRR | stranger FAR | wrong-person
      0.01 |     0.xxx |   0.xx |  0.xxxx |       0.xxxx |       0.xxxx
     0.001 |     0.xxx |   0.xx |  ...
RECOMMENDED: recognition_threshold = ..., ambiguous_margin = ...
```

and writes `calibration.json` and `calibration_recognition.png`.

**Send me the whole printed table and the contents of `calibration.json`:**

```python
!cat calibration.json
```

## 3. Optional but recommended: your own data

LFW is easier than a classroom. If you can, build a folder of photos of consenting classmates taken with your classroom camera, 10+ per person, varied pose and lighting:

```
people/
  roll_24100/  1.jpg 2.jpg ...
  roll_24117/  ...
```

Zip it, upload it to Colab, and run:

```python
files.upload()          # people.zip
!unzip -q people.zip
!python tools/calibrate_recognition.py --dir people --template-size 5
```

You need at least 10 people for the stranger test to mean anything. Only upload photos of people who agreed, and delete the Colab files afterwards (Runtime > Disconnect and delete runtime).

## 4. Liveness threshold

Take photos with the camera you will really use:

- `real/`: 50+ photos of live faces (different people, lighting, distances)
- `spoof/`: 50+ photos of attacks: a printed photo, a face on a phone screen, a face on a laptop/tablet screen

```python
files.upload()          # real.zip and spoof.zip
!unzip -q real.zip
!unzip -q spoof.zip
!python tools/calibrate_liveness.py --real real --spoof spoof
```

Send me the output as well.

## 5. Download the result

```python
files.download("calibration.json")
```

Put `calibration.json` in the repository root (next to `requirements.txt`) and commit it. The app reads it automatically on start.
