"""Calibrate LIVENESS_THRESHOLD from real-face and spoof-attack images.

Usage (from the repository root):
    python tools/calibrate_liveness.py --real folder_of_live_faces --spoof folder_of_attack_photos

`--real`: photos of real people taken with the camera you will actually use.
`--spoof`: photos taken with that same camera of (a) a printed photo, (b) a phone screen
showing a face, (c) a laptop/tablet screen, ideally also a screen replaying a video.
Each image should contain one main face.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CALIBRATION_FILE = ROOT / "calibration.json"
THRESHOLDS = np.round(np.arange(0.05, 0.996, 0.005), 3)


def scores_for_folder(folder):
    import cv2

    from app.detection import detect_faces
    from app.liveness import liveness_score

    scores = []
    skipped = 0

    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue

        image = cv2.imread(str(path))

        if image is None:
            skipped += 1
            continue

        faces = detect_faces(image)

        if not faces:
            skipped += 1
            continue

        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        scores.append(liveness_score(image, face))

    print(f"{folder}: {len(scores)} usable images, {skipped} skipped (no readable face)")

    return np.asarray(scores)


def calibrate(real, spoof, target_apcer):
    rows = []

    for threshold in THRESHOLDS:
        rows.append({
            "threshold": float(threshold),
            "bpcer": float(np.mean(real < threshold)),
            "apcer": float(np.mean(spoof >= threshold)),
        })

    ok = [r for r in rows if r["apcer"] <= target_apcer]
    chosen = None

    if ok:
        best = min(r["bpcer"] for r in ok)
        tied = sorted((r for r in ok if r["bpcer"] == best), key=lambda r: r["threshold"])
        chosen = tied[len(tied) // 2]
    eer = min(rows, key=lambda r: abs(r["apcer"] - r["bpcer"]))

    return rows, chosen, eer


def write_report(real, spoof, rows, chosen, eer, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / args.report_dir
    out.mkdir(parents=True, exist_ok=True)
    thr = np.asarray([r["threshold"] for r in rows])
    apcer = np.asarray([r["apcer"] for r in rows])
    bpcer = np.asarray([r["bpcer"] for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    bins = np.linspace(0, 1, 41)
    axes[0].hist(real, bins=bins, alpha=0.65, color="#1f9d6b", label=f"real (n={len(real)})")
    axes[0].hist(spoof, bins=bins, alpha=0.65, color="#d64550", label=f"spoof (n={len(spoof)})")
    axes[0].axvline(chosen["threshold"], color="k", linestyle="--", label=f"threshold {chosen['threshold']}")
    axes[0].set_xlabel("liveness score (probability real)")
    axes[0].set_title("Score distributions")
    axes[0].legend()
    axes[1].plot(thr, apcer, color="#d64550", label="APCER (spoof accepted)")
    axes[1].plot(thr, bpcer, color="#4a6fe3", label="BPCER (real rejected)")
    axes[1].axvline(chosen["threshold"], color="k", linestyle="--")
    axes[1].set_xlabel("threshold")
    axes[1].set_ylabel("rate")
    axes[1].set_title(f"Error rates (EER ~ {(eer['apcer'] + eer['bpcer']) / 2:.3f})")
    axes[1].legend()
    axes[2].plot(apcer, 1 - bpcer, color="#1f9d6b")
    axes[2].scatter([chosen["apcer"]], [1 - chosen["bpcer"]], color="#d64550", zorder=5, label="chosen")
    axes[2].set_xlabel("APCER (spoof accepted)")
    axes[2].set_ylabel("1 - BPCER (real accepted)")
    axes[2].set_title("ROC")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "liveness_report.png", dpi=130)
    plt.close(fig)

    (out / "report.json").write_text(json.dumps({
        "n_real": int(len(real)), "n_spoof": int(len(spoof)),
        "threshold": chosen["threshold"], "bpcer": chosen["bpcer"], "apcer": chosen["apcer"],
        "eer": (eer["apcer"] + eer["bpcer"]) / 2,
        "real_percentiles": {str(p): float(np.percentile(real, p)) for p in (1, 5, 50)},
        "spoof_percentiles": {str(p): float(np.percentile(spoof, p)) for p in (50, 95, 99, 100)},
    }, indent=2))
    print(f"Liveness graphs and stats written to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", required=True)
    parser.add_argument("--spoof", required=True)
    parser.add_argument("--target-apcer", type=float, default=0.02,
                        help="max fraction of spoof images allowed to pass (default 0.02)")
    parser.add_argument("--report-dir", default="reports/liveness")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    real = scores_for_folder(args.real)
    spoof = scores_for_folder(args.spoof)

    if len(real) < 30 or len(spoof) < 30:
        print("Warning: fewer than 30 usable images in a class; the threshold will be unreliable.")

    if len(real) == 0 or len(spoof) == 0:
        sys.exit("Need usable images in both folders.")

    rows, chosen, eer = calibrate(real, spoof, args.target_apcer)

    print()
    print(f"Real  liveness score percentiles (1/5/50): {[round(float(np.percentile(real, p)), 3) for p in (1, 5, 50)]}")
    print(f"Spoof liveness score percentiles (50/95/99/max): "
          f"{[round(float(np.percentile(spoof, p)), 3) for p in (50, 95, 99, 100)]}")
    print(f"EER ~ {(eer['apcer'] + eer['bpcer']) / 2:.4f} at threshold {eer['threshold']}")

    if chosen is None:
        print("No threshold reaches the target APCER; calibration.json was NOT changed.")
        sys.exit(1)

    print(f"\nRECOMMENDED: liveness_threshold = {chosen['threshold']} "
          f"(real faces rejected: {chosen['bpcer']:.3f}, spoofs accepted: {chosen['apcer']:.3f})")

    write_report(real, spoof, rows, chosen, eer, args)

    if args.no_write:
        return

    existing = json.loads(CALIBRATION_FILE.read_text()) if CALIBRATION_FILE.is_file() else {}
    existing["liveness_threshold"] = chosen["threshold"]
    existing["liveness_calibration"] = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "n_real": int(len(real)),
        "n_spoof": int(len(spoof)),
        "bpcer": chosen["bpcer"],
        "apcer": chosen["apcer"],
        "target_apcer": args.target_apcer,
        "eer": (eer["apcer"] + eer["bpcer"]) / 2,
    }
    CALIBRATION_FILE.write_text(json.dumps(existing, indent=2))
    print(f"Wrote {CALIBRATION_FILE}")


if __name__ == "__main__":
    main()
