# PrivateAttend: IISER Bhopal Attendance Portal

A local-first, face-recognition attendance prototype. A Python app on a laptop serves a browser interface for student/professor enrollment, class management and live attendance. Camera frames are processed in memory on the laptop; only 512-number face embeddings (not photos) are stored, in `data/` on the laptop. Names, classes and attendance records can optionally be kept in [Supabase](#optional-supabase-cloud-database).

> **Prototype, not a security system.** Anti-spoofing (passive liveness + head-turn challenge) reduces photo and screen attacks but does not stop 3D masks, deepfakes or injected video streams. Thresholds are only as good as the calibration run behind them (see [Fine-tuning and threshold calibration](#fine-tuning-and-threshold-calibration)), and saved face templates are unencrypted. Use only with informed participants on a trusted network. Never expose it to the public internet.

## Features

- Friendly college-portal interface with the IISER Bhopal logo, responsive for phones and laptops
- Browser enrollment for students and professors (10 guided captures, with face-size, blur and brightness checks that report the exact problem and number)
- **Hands-free capture:** enrollment and professor verification send frames automatically (about every 0.7 s). Quality, liveness and a head-pose check per prompt run on each frame, so nobody has to keep clicking
- Optional Supabase cloud database for students, professors, classes and attendance (face templates always stay on the laptop)
- Professor code + face-verified class start, with a random head-turn challenge
- Anti-spoofing: passive liveness (MiniFASNet ONNX) on enrollment, class start and every attendance scan
- Threshold calibration tools (`tools/`) that write `calibration.json`
- Live attendance scanning, including multiple faces per frame
- Attendance history, class status, student/professor lists, dashboard counts
- Command-line menu for the laptop's attached webcam
- Works from a phone browser over local-network HTTPS

## How it works

```text
Phone or laptop browser
    │  HTTPS on local network
    ▼
Laptop: Flask server + InsightFace (buffalo_s)
    │
    ▼
Laptop: data/  (.npy face templates; JSON records unless Supabase is enabled)
    │
    ▼  optional
Supabase: students, professors, classes, attendance
```

Anti-spoofing: every face must pass a passive liveness check (two MiniFASNet models from [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing), run on the laptop with ONNX Runtime) before it is enrolled, used to verify the professor, or counted for attendance. At class start the professor must also turn their head toward a randomly ordered left and right edge of the screen, then look straight at the camera and match their enrolled face.

Recognition: each face gives a 512-d embedding. A student's score is the mean of their top-2 cosine similarities against stored templates; a match needs score ≥ 0.55 and a ≥ 0.10 lead over the runner-up (values found by calibrating a fine-tuned model, see [Fine-tuning and threshold calibration](#fine-tuning-and-threshold-calibration)), and must be stable across 5 consecutive scans before attendance is saved. See [`docs/FlowChart.pdf`](PrivateAttend/docs/FlowChart.pdf) and [`docs/CODE_WALKTHROUGH.md`](PrivateAttend/docs/CODE_WALKTHROUGH.md) for details.

## Quick start

Requires Python 3.10+ and a webcam.

```bash
git clone https://github.com/yadavgaurav299/PrivateAttend.git
cd PrivateAttend/PrivateAttend   # the app lives in the inner PrivateAttend folder
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

> **Windows:** keep the project in a short path outside OneDrive (for example `C:\PrivateAttend`). Deep OneDrive paths make `pip install` fail with `WinError 206: filename too long`, and OneDrive tries to sync the whole `.venv`. If PowerShell refuses to activate the environment, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

The first run downloads the InsightFace `buffalo_s` detector and recognition model (internet needed once). The repository also ships a fine-tuned recognition model, `models/w600k_mbf_indian.onnx`, which `app/detection.py` loads automatically when `calibration.json` points to it.

**Browser app (laptop only):**

```bash
# Windows PowerShell:  $env:PRIVATEATTEND_HOST="127.0.0.1"
export PRIVATEATTEND_HOST=127.0.0.1
python -m app.web_server
```

Open <http://localhost:8000> and enter the access token printed in the terminal.

**Command-line app:**

```bash
python -m app.main
```

## Optional: Supabase cloud database

By default records are saved in local JSON files. If you add Supabase keys, the app stores **names, departments, classes and attendance** in Supabase instead. **Face templates (`.npy`) are never uploaded**; they stay in `data/` on the host laptop.

1. Create a project at [supabase.com](https://supabase.com).
2. Open **SQL Editor → New query**, paste the contents of [`supabase/schema.sql`](PrivateAttend/supabase/schema.sql) and click **Run**. This creates the four tables and turns on Row Level Security, so the public key has no access.
3. In **Project Settings → API Keys**, copy the **Project URL** and the **secret key** (`sb_secret_...`, or the legacy `service_role` key). Do **not** use the publishable/`anon` key; it cannot reach the tables.
4. Copy `.env.example` to `.env` and fill it in (the file is git-ignored):
   ```dotenv
   SUPABASE_URL=https://your-project-id.supabase.co
   SUPABASE_SERVICE_KEY=sb_secret_xxxxxxxx
   ```
5. Optional, once: upload existing local data with `python tools/migrate_to_supabase.py`.
6. Start the server. A green **Supabase** pill in the top bar means it is active; **Local files** means the keys were not found.

The secret key bypasses Row Level Security, so keep it on the host laptop only, never in the browser or on GitHub. With Supabase on, the laptop needs internet access to save and load records.

## Using it from a phone (HTTPS)

Phone browsers only allow camera access on HTTPS pages.

1. Connect phone and laptop to the same trusted network; find the laptop's IPv4 address.
2. Install [mkcert](https://github.com/FiloSottile/mkcert), then from the project folder:
   ```bash
   mkdir certs
   mkcert -install
   mkcert -cert-file certs/phone-lan.pem -key-file certs/phone-lan-key.pem <laptop-ip> localhost 127.0.0.1
   ```
3. Copy **only** `rootCA.pem` (see `mkcert -CAROOT`) to the phone and install it as a trusted CA. Never share `rootCA-key.pem`.
4. Start the server:
   ```bash
   export PRIVATEATTEND_HOST=0.0.0.0
   export PRIVATEATTEND_TLS_CERT=certs/phone-lan.pem
   export PRIVATEATTEND_TLS_KEY=certs/phone-lan-key.pem
   python -m app.web_server
   ```
5. On the phone open `https://<laptop-ip>:8000`, enter the token, allow the camera.

If it won't load: check both devices are on the same network, the IP is current, the firewall allows Python, and the network doesn't isolate clients (common on campus Wi-Fi).

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `PRIVATEATTEND_HOST` | `0.0.0.0` | Interface to bind. `127.0.0.1` = this machine only |
| `PRIVATEATTEND_PORT` | `8000` | Port |
| `PRIVATEATTEND_ADMIN_TOKEN` | random per start | Fixed access token (keep secret) |
| `PRIVATEATTEND_PROFESSOR_CODE` | `12345` | Code professors enter to start a class. **Change it.** |
| `PRIVATEATTEND_TLS_CERT` / `PRIVATEATTEND_TLS_KEY` | unset | HTTPS certificate and key paths |
| `PRIVATEATTEND_ALLOW_INSECURE_LAN` | unset | `1` allows plain HTTP on a LAN, for short tests on an isolated network only |
| `PRIVATEATTEND_LIVENESS` | `1` | `0` disables anti-spoofing (not recommended) |
| `SUPABASE_URL` | unset | Supabase project URL (can be set in `.env`) |
| `SUPABASE_SERVICE_KEY` | unset | Supabase secret / `service_role` key. Keep private |

Camera ID, capture prompts, head-turn sensitivity and the image-quality limits (`MIN_FACE_SIZE`, `MIN_BLUR_SCORE`, `MIN_BRIGHTNESS`, `MAX_BRIGHTNESS`) live in `app/config.py`. If enrollment keeps saying the image is too soft or too dark, add light first, then lower `MIN_BLUR_SCORE`. Recognition and liveness thresholds are read from `calibration.json` when it exists, otherwise they fall back to the defaults in `app/config.py` (0.70 / 0.05 / 0.70). `calibration.json` also stores the path of the fine-tuned recognition model (`recognition_model`).

## Anti-spoofing

| Where | What is checked |
| --- | --- |
| Enrollment (student and professor) | Each of the 10 captures must pass liveness |
| Class start | Every verification frame must pass liveness; failing resets progress. Then: head turn (random order), look straight, match professor face on 2 frames |
| Attendance scan | Spoofed faces are drawn as `SPOOF?` and never counted toward the 5-frame streak |
| Command-line app | Same passive liveness check |

Tested here: the two Silent-Face sample spoofs (a printed photo and a tablet screen) are rejected. Real-face acceptance and your own camera's behaviour must be measured with `tools/calibrate_liveness.py`. Passive liveness models are known to degrade on cameras, lighting and attack types unlike their training data.

## Fine-tuning and threshold calibration

The pretrained InsightFace recognition model (`buffalo_s`, MobileFaceNet `w600k_mbf`) was **fine-tuned on the Indian face dataset** (Kaggle: `aryankashyapnaveen/indian-face-dataset`), and the recognition threshold and ambiguity margin were then **derived from the experiment, not guessed**. Everything runs on Google Colab with [`notebooks/PrivateAttend_finetune.ipynb`](PrivateAttend/notebooks/PrivateAttend_finetune.ipynb) and [`tools/finetune_recognition.py`](PrivateAttend/tools/finetune_recognition.py).

### Pipeline

1. **Data.** 12,196 images, one folder per person. Faces are detected and aligned to 112×112 with the SCRFD detector from `buffalo_s`. Many images are tight face crops, so a padded, upscaled retry is used when the first detection fails. Detection rate: **94.7%** (11,544 faces).
2. **Identity-disjoint split.** People, not images, are split into **150 train / 38 validation / 62 calibration** identities. No calibration or validation person is ever seen in training, so the threshold is measured on genuinely unseen people.
3. **Fine-tuning.** The pretrained ONNX model is converted to PyTorch (`onnx2torch`) and trained for 15 epochs with:
   - ArcFace loss (margin 0.3, scale 32), with class weights initialised from the pretrained embeddings
   - A feature-distillation term (weight 5.0) that keeps the new embeddings close to the pretrained ones, to avoid forgetting on a small dataset
   - AdamW, one-cycle learning rate (backbone 5e-5, head 1e-3), batch norm statistics frozen
   - Augmentation: flip, small rotation/scale/shift, brightness/contrast, blur, JPEG compression
4. **Checkpoint selection.** After each epoch the model is scored on the validation identities (TAR at FAR 0.1%, and EER). The best epoch is kept (epoch 1; see the curves below), and the exported ONNX is checked against the PyTorch model before it is written.
5. **Threshold calibration.** On the 62 calibration identities the script replays the app's exact decision rule (mean of the top-2 cosine similarities, score threshold, lead over the runner-up) in an open-set test: 50 people are enrolled with 5 templates each, 12 are held out as strangers. It searches thresholds 0.20–0.95 and margins 0–0.10, averaged over 10 random splits, and picks the lowest false-reject setting whose stranger-accept and wrong-person rates are both ≤ 0.1%.

### Result

| Setting | Value |
| --- | --- |
| `recognition_threshold` | **0.55** |
| `ambiguous_margin` | **0.10** |
| Recognition model | `models/w600k_mbf_indian.onnx` |
| Target (stranger-accept and wrong-person) | ≤ 0.1% |

Pretrained vs fine-tuned (identity-disjoint data):

| Measure | Pretrained | Fine-tuned |
| --- | --- | --- |
| Validation EER (38 identities) | 11.4% | 10.7% (best epoch); 9.9–10.6% over later epochs |
| Validation TAR at FAR 1% | 72.8% | 73.6% |
| Validation TAR at FAR 0.1% | 58.5% | 58.7% |
| Mean same-person score (validation) | 0.351 | 0.369 |
| Calibration-set EER (62 identities) | 12.18% | 12.15% |
| Chosen threshold / margin | 0.545 / 0.10 | 0.55 / 0.10 |
| True accept at chosen setting (mean of 10 splits) | 28.6% | 31.7% |
| False reject at chosen setting | 71.4% | 68.2% |
| Stranger false accept (mean of 10 splits) | 0.093% | 0.093% |
| Wrong person accepted (mean of 10 splits) | 0.072% | 0.077% |
| Closed-set rank-1 accuracy (fine-tuned) | | 90.1% |
| AUC, open set (fine-tuned) | | 0.872 |

True accept rate at a fixed false-accept rate (fine-tuned, margin 0, single image): **67.8% at FAR 1%** (threshold 0.386) and **56.5% at FAR 0.1%** (threshold 0.447).

The calibration report (`reports/finetuned/report.md`) lists an equal error rate of 11.93% for the final model, while the 12.15% above comes from the pretrained-vs-fine-tuned comparison during training. They come from separate computations in the pipeline, so quote them with their source.

Threshold stability over the 10 random splits: median 0.53, mean 0.54, std 0.050, range 0.46–0.63. All 10 splits met the 0.1% target.

### Honest reading of the results

- Fine-tuning gave a **small** improvement: about one point of EER and of TAR at FAR 1% on the validation identities, and no measurable change at the strict 0.1% operating point or in the calibration-set EER. With 38 validation identities the differences are close to noise, so this should not be presented as a large gain.
- The strict target (≤ 0.1% stranger-accept and wrong-person, plus a 0.10 margin) is conservative. At the chosen setting only about a third of genuine single-image attempts are accepted. The app needs 5 consecutive accepted frames, so live behaviour must be checked before trusting this setting. If it rejects too many real students, re-run calibration with a looser `--target-far` (for example 0.01) and compare.
- The Kaggle images are small, partly cropped, varied-quality photos of public figures. Enrolment in the app uses 10 guided frontal captures from the classroom camera, which should score higher than this data. Treat the numbers as a conservative estimate and re-calibrate with your own classroom images when you can (`python tools/calibrate_recognition.py --dir people/ --template-size 5`).
- With 607 stranger queries per split, a measured false-accept of zero only bounds the true rate to about 0.5% (95%).
- Demographic fairness and different cameras and lighting were not measured.

### Graphs

All graphs are in [`reports/finetuned/`](PrivateAttend/reports/finetuned/); the same set for the pretrained model is in [`reports/pretrained_baseline/`](PrivateAttend/reports/pretrained_baseline/). The full tables are in [`reports/finetuned/report.md`](PrivateAttend/reports/finetuned/report.md).

**Training curves.** Loss, and validation TAR/EER per epoch against the pretrained baseline (dashed).

![Training curves](PrivateAttend/reports/finetuned/8_training_curves.png)

**Pretrained vs fine-tuned.** Score distributions with the chosen threshold, and ROC on held-out identities.

![Pretrained vs fine-tuned](PrivateAttend/reports/finetuned/9_pretrained_vs_finetuned.png)

**Score distributions** (same person vs different people, calibration identities).

![Score distributions](PrivateAttend/reports/finetuned/1_score_distributions.png)

**ROC and DET curves.**

![ROC](PrivateAttend/reports/finetuned/2_roc.png)

![DET](PrivateAttend/reports/finetuned/3_det.png)

**Error rates vs threshold,** and the **threshold-margin heatmap** used to choose 0.55 / 0.10.

![Error rates vs threshold](PrivateAttend/reports/finetuned/4_error_rates_vs_threshold.png)

![Threshold margin heatmap](PrivateAttend/reports/finetuned/5_threshold_margin_heatmap.png)

**Stability across random splits.**

![Split stability](PrivateAttend/reports/finetuned/6_split_stability.png)

**Dataset** (images per person).

![Dataset](PrivateAttend/reports/finetuned/7_dataset_images_per_person.png)

### Pretrained baseline vs fine-tuned, side by side

The same graphs for the original pretrained model (left, threshold 0.545) and the fine-tuned model (right, threshold 0.55). The curves are close, which matches the small gain in the table above.

| Pretrained baseline | Fine-tuned |
| :---: | :---: |
| <img src="PrivateAttend/reports/pretrained_baseline/1_score_distributions.png" width="420" alt="Baseline score distributions"> | <img src="PrivateAttend/reports/finetuned/1_score_distributions.png" width="420" alt="Fine-tuned score distributions"> |
| <img src="PrivateAttend/reports/pretrained_baseline/2_roc.png" width="420" alt="Baseline ROC"> | <img src="PrivateAttend/reports/finetuned/2_roc.png" width="420" alt="Fine-tuned ROC"> |
| <img src="PrivateAttend/reports/pretrained_baseline/3_det.png" width="420" alt="Baseline DET"> | <img src="PrivateAttend/reports/finetuned/3_det.png" width="420" alt="Fine-tuned DET"> |
| <img src="PrivateAttend/reports/pretrained_baseline/4_error_rates_vs_threshold.png" width="420" alt="Baseline error rates"> | <img src="PrivateAttend/reports/finetuned/4_error_rates_vs_threshold.png" width="420" alt="Fine-tuned error rates"> |
| <img src="PrivateAttend/reports/pretrained_baseline/5_threshold_margin_heatmap.png" width="420" alt="Baseline heatmap"> | <img src="PrivateAttend/reports/finetuned/5_threshold_margin_heatmap.png" width="420" alt="Fine-tuned heatmap"> |
| <img src="PrivateAttend/reports/pretrained_baseline/6_split_stability.png" width="420" alt="Baseline split stability"> | <img src="PrivateAttend/reports/finetuned/6_split_stability.png" width="420" alt="Fine-tuned split stability"> |

Full baseline tables: [`reports/pretrained_baseline/report.md`](PrivateAttend/reports/pretrained_baseline/report.md).

### Reproduce

Open `notebooks/PrivateAttend_finetune.ipynb` in Google Colab (GPU runtime) and run it top to bottom, or run:

```bash
pip install insightface onnxruntime onnx onnx2torch kagglehub opencv-python-headless scikit-learn matplotlib torch
python tools/finetune_recognition.py --data <dataset folder> --epochs 15 --template-size 5 --target-far 0.001 --repeats 10
```

This writes `calibration.json`, `models/w600k_mbf_indian.onnx`, and `reports/finetuned/` plus `reports/pretrained_baseline/`.

## Calibration

The tools in `tools/` can also calibrate against public or your own data, and the liveness threshold separately:

```bash
pip install -r tools/requirements.txt
python tools/calibrate_recognition.py --lfw                      # public data (LFW)
python tools/calibrate_recognition.py --dir path/to/people       # your own: people/<id>/*.jpg
python tools/calibrate_liveness.py --real real_faces/ --spoof spoof_photos/
```

Each run writes a full report with graphs and statistics to `reports/recognition/` (`report.md`, `report.json` and PNGs, with 95% confidence intervals). The liveness script writes `reports/liveness/`. The original LFW notebook is [`notebooks/PrivateAttend_calibration.ipynb`](PrivateAttend/notebooks/PrivateAttend_calibration.ipynb); step-by-step Colab instructions are in [`docs/COLAB_CALIBRATION.md`](PrivateAttend/docs/COLAB_CALIBRATION.md).

Note: `tools/calibrate_recognition.py` evaluates the default pretrained model unless you pass embeddings from the fine-tuned one; the fine-tuning script calibrates the fine-tuned model directly. Calibration on aligned, good-quality photos tends to be optimistic for a real classroom, so re-run it with your own images when you can.

## Data and privacy

`data/` is created on first run and is **git-ignored**. If Supabase is enabled, names, departments, classes, attendance rows and professor codes are stored in your Supabase project (face templates are not); protect that project and its keys accordingly. It holds student/professor records, class and attendance logs, and face templates (`templates/`, `professor_templates/`). This is sensitive biometric data: never commit it, protect the laptop account and backups, and delete it when no longer needed. Likewise never commit `.pem` keys.

## Project layout

```text
PrivateAttend/
├── app/            # CLI, Flask server, detection/recognition code
├── frontend/       # index.html + assets (served by the Flask app)
├── models/         # MiniFASNet anti-spoofing ONNX models (+ license) and the fine-tuned recognition model
├── tools/          # fine-tuning, threshold calibration scripts, report generator, migrate_to_supabase.py
├── notebooks/      # Colab notebooks: fine-tuning + calibration, and LFW calibration
├── reports/        # finetuned/, pretrained_baseline/ : graphs and statistics
├── supabase/       # schema.sql for the optional cloud database
├── .env.example    # template for Supabase keys (copy to .env, never commit)
├── docs/           # flowchart, code walkthrough, Colab calibration guide
├── calibration.json  # thresholds + fine-tuned model path, written by tools/
├── data/           # created at runtime, git-ignored
├── requirements.txt
└── README.md
```

## Limitations

- Passive liveness + head turn do not stop 3D masks, deepfakes or virtual-camera/injected video; unencrypted templates
- Head-turn thresholds (`YAW_*` in `app/config.py`) are heuristics from 5 facial landmarks
- Single shared access token and no per-user login; records are in local JSON files unless Supabase is enabled (not for large-scale use)
- Professor codes are stored in plain text, locally and in Supabase when enabled
- With Supabase on, saving records needs internet access and the secret key must stay on the host laptop
- Automatic capture assumes a steady camera and decent light; poses LOOK UP, LOOK DOWN and NATURAL FACE are paced by a short pause rather than checked
- Not tested for fairness across demographics or lighting conditions
- The fine-tuned model improves on the pretrained one only slightly, and the calibrated setting is strict (see the results section)
- Anti-spoofing models are third-party (Apache-2.0) and were trained on data unlike your camera

## License

The project's own code is released under the [MIT License](PrivateAttend/LICENSE).

Third-party components keep their own terms and are **not** covered by the MIT license:

- **InsightFace `buffalo_s` models** (face detector and the recognition model this project fine-tunes): the InsightFace pretrained models are provided for non-commercial research use only. The fine-tuned model `models/w600k_mbf_indian.onnx` is derived from one of them, so treat it as non-commercial too. Check the [InsightFace licence terms](https://github.com/deepinsight/insightface) before any commercial use.
- **MiniFASNet anti-spoofing models** in `models/`: Apache-2.0, from [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) (see `models/LICENSE-Silent-Face-Anti-Spoofing`).
- **Indian face dataset** (Kaggle): used for fine-tuning and calibration only. Its images are not redistributed here; follow the dataset's own terms.
