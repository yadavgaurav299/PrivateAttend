# PrivateAttend

A local-first, face-recognition attendance prototype. A Python app on a laptop serves a browser interface for student/professor enrollment, class management and live attendance. Camera frames are processed in memory on the laptop; only 512-number face embeddings (not photos) are stored, in `data/`.

> **Prototype, not a security system.** There is no liveness / anti-spoof detection (a photo can fool it), match thresholds are not calibrated on a validation set, and saved face templates are unencrypted. Use only with informed participants on a trusted network. Never expose it to the public internet.

## Features

- Browser enrollment for students and professors (10 guided captures, with face-size, blur and brightness checks)
- Professor code + face-verified class start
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
Laptop: data/  (JSON records + .npy face templates)
```

Recognition: each face gives a 512-d embedding. A student's score is the mean of their top-2 cosine similarities against stored templates; a match needs score ≥ 0.70 and a ≥ 0.05 lead over the runner-up, and must be stable across 5 consecutive scans before attendance is saved. See [`docs/FlowChart.pdf`](docs/FlowChart.pdf) and [`docs/CODE_WALKTHROUGH.md`](docs/CODE_WALKTHROUGH.md) for details.

## Quick start

Requires Python 3.10+ and a webcam.

```bash
git clone https://github.com/<your-username>/PrivateAttend.git
cd PrivateAttend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the InsightFace `buffalo_s` model (internet needed once).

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

Thresholds, camera ID and capture prompts live in `app/config.py`.

## Data and privacy

`data/` is created on first run and is **git-ignored**. It holds student/professor records, class and attendance logs, and face templates (`templates/`, `professor_templates/`). This is sensitive biometric data: never commit it, protect the laptop account and backups, and delete it when no longer needed. Likewise never commit `.pem` keys.

## Project layout

```text
PrivateAttend/
├── app/            # CLI, Flask server, detection/recognition code
├── frontend/       # index.html + assets (served by the Flask app)
├── docs/           # flowchart and full code walkthrough
├── data/           # created at runtime, git-ignored
├── requirements.txt
└── README.md
```

## Limitations

- No liveness detection; unencrypted templates; uncalibrated thresholds
- Single shared access token; JSON-file storage (not for concurrent or large-scale use)
- Not tested for fairness across demographics or lighting conditions

## License

No license has been chosen yet; add a `LICENSE` file before others reuse the code.
