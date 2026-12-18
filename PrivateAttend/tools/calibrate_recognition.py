"""Calibrate RECOGNITION_THRESHOLD and AMBIGUOUS_MARGIN from labelled face images.

Simulates the exact decision rule used by the app (mean of the top-2 cosine
similarities per person, best score >= threshold, lead over runner-up >= margin)
in an open-set setting: some people are "enrolled", others are held out as
"unenrolled strangers" that must be rejected.

Usage (from the repository root):
    python tools/calibrate_recognition.py --lfw
    python tools/calibrate_recognition.py --dir path/to/people   # people/<id>/*.jpg
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

CALIBRATION_FILE = ROOT / "calibration.json"
THRESHOLDS = np.round(np.arange(0.20, 0.951, 0.005), 3)
MARGINS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10]


# --------------------------------------------------------------------------- scoring

def person_scores(queries, gallery):
    """queries (Q,512), gallery (P,T,512) -> (Q,P) top-2-mean cosine scores (app's verify_score)."""
    out = np.empty((len(queries), gallery.shape[0]), dtype=np.float32)

    for start in range(0, len(queries), 256):
        chunk = queries[start:start + 256]
        sims = np.einsum("qd,ptd->qpt", chunk, gallery)
        sims.sort(axis=2)
        top = sims[:, :, -2:] if gallery.shape[1] >= 2 else sims[:, :, -1:]
        out[start:start + 256] = top.mean(axis=2)

    return out


def best_and_margin(scores):
    order = np.argsort(-scores, axis=1)
    rows = np.arange(len(scores))
    best_idx = order[:, 0]
    best = scores[rows, best_idx]

    if scores.shape[1] > 1:
        second = scores[rows, order[:, 1]]
    else:
        second = np.full(len(scores), -np.inf)

    return best_idx, best, best - second


def evaluate(gen, unk, threshold, margin):
    """gen/unk are (best_idx, best, lead[, true_idx]) tuples."""
    g_idx, g_best, g_lead, g_true = gen
    u_best, u_lead = unk

    g_accept = (g_best >= threshold) & (g_lead >= margin)
    u_accept = (u_best >= threshold) & (u_lead >= margin)

    n_gen = len(g_best)
    n_unk = max(len(u_best), 1)

    return {
        "threshold": float(threshold),
        "margin": float(margin),
        "tar": float(np.sum(g_accept & (g_idx == g_true)) / n_gen),
        "frr": float(np.sum(~g_accept) / n_gen),
        "misid": float(np.sum(g_accept & (g_idx != g_true)) / n_gen),
        "far_open": float(np.sum(u_accept) / n_unk),
    }


def calibrate_from_embeddings(people, template_size=5, unenrolled_fraction=0.2,
                              target_far=0.001, seed=0, min_queries=3):
    """people: dict person -> (n_i,512) L2-normalised embeddings."""
    rng = np.random.default_rng(seed)

    names = [n for n in sorted(people) if len(people[n]) >= template_size + min_queries]

    if len(names) < 10:
        raise SystemExit(
            f"Only {len(names)} people have >= {template_size + min_queries} usable images; need at least 10."
        )

    rng.shuffle(names)

    n_unenrolled = max(2, int(round(len(names) * unenrolled_fraction)))
    unenrolled = names[:n_unenrolled]
    enrolled = names[n_unenrolled:]

    gallery = []
    gen_queries = []
    gen_true = []

    for index, name in enumerate(enrolled):
        embeddings = np.asarray(people[name], dtype=np.float32)
        embeddings = embeddings[rng.permutation(len(embeddings))]
        gallery.append(embeddings[:template_size])
        rest = embeddings[template_size:]
        gen_queries.append(rest)
        gen_true.extend([index] * len(rest))

    gallery = np.stack(gallery)
    gen_queries = np.concatenate(gen_queries)
    gen_true = np.asarray(gen_true)
    unk_queries = np.concatenate([np.asarray(people[n], dtype=np.float32) for n in unenrolled])

    g_idx, g_best, g_lead = best_and_margin(person_scores(gen_queries, gallery))
    _, u_best, u_lead = best_and_margin(person_scores(unk_queries, gallery))

    gen = (g_idx, g_best, g_lead, gen_true)
    unk = (u_best, u_lead)

    # Same-person vs different-person score separation (margin disabled).
    all_gen_scores = person_scores(gen_queries, gallery)
    genuine_scores = all_gen_scores[np.arange(len(gen_queries)), gen_true]
    masked = all_gen_scores.copy()
    masked[np.arange(len(gen_queries)), gen_true] = -np.inf
    other_enrolled_best = masked.max(axis=1)
    rank1 = float(np.mean(g_idx == gen_true))

    grid = []

    for margin in MARGINS:
        for threshold in THRESHOLDS:
            grid.append(evaluate(gen, unk, threshold, margin))

    def pick(far):
        ok = [r for r in grid if r["far_open"] <= far and r["misid"] <= far]

        if not ok:
            return None

        best_frr = min(r["frr"] for r in ok)
        tied = [r for r in ok if r["frr"] == best_frr]
        margin = min(r["margin"] for r in tied)
        same = sorted((r for r in tied if r["margin"] == margin), key=lambda r: r["threshold"])

        # Many thresholds can tie on this data; take the middle of the tied range
        # rather than an edge, so the choice is not hostage to one outlier image.
        return same[len(same) // 2]

    options = {}

    for far in sorted({0.01, 0.005, 0.001, target_far}, reverse=True):
        options[far] = pick(far)

    chosen = options[target_far]

    zero_margin = [r for r in grid if r["margin"] == 0.0]
    eer_row = min(zero_margin, key=lambda r: abs(r["far_open"] - r["frr"]))

    arrays = {
        "genuine_scores": genuine_scores,
        "stranger_best": u_best,
        "stranger_lead": u_lead,
        "gen_best": g_best,
        "gen_lead": g_lead,
        "gen_idx": g_idx,
        "gen_true": gen_true,
        "other_enrolled_best": other_enrolled_best,
        "grid": grid,
        "images_per_person": np.asarray([len(people[n]) for n in names]),
    }

    return {
        "n_people_total": len(names),
        "n_enrolled": len(enrolled),
        "n_unenrolled": len(unenrolled),
        "template_size": template_size,
        "n_genuine_queries": int(len(gen_queries)),
        "n_unenrolled_queries": int(len(unk_queries)),
        "genuine_score_percentiles": {str(p): float(np.percentile(genuine_scores, p)) for p in (1, 5, 50)},
        "unenrolled_best_score_percentiles": {str(p): float(np.percentile(u_best, p)) for p in (50, 95, 99, 100)},
        "eer_threshold_no_margin": eer_row["threshold"],
        "eer_no_margin": (eer_row["far_open"] + eer_row["frr"]) / 2,
        "options": {str(far): row for far, row in options.items()},
        "chosen": chosen,
        "target_far": target_far,
        "rank1_accuracy_closed_set": rank1,
    }, arrays


# --------------------------------------------------------------------------- data loading

def largest_face_embedding(image):
    from app.detection import detect_faces

    faces = detect_faces(image)

    if not faces:
        return None

    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    return np.asarray(face.normed_embedding, dtype=np.float32)


def embed_lfw(min_images, max_people):
    import cv2
    from sklearn.datasets import fetch_lfw_people

    print("Downloading LFW (first run only)...")
    data = fetch_lfw_people(min_faces_per_person=min_images, color=True, slice_=None, resize=1.0)

    images = data.images
    if images.max() <= 1.5:
        images = images * 255.0
    images = np.clip(images, 0, 255).astype(np.uint8)

    people = {}
    attempted = 0
    names = list(data.target_names)
    wanted = list(range(len(names)))

    if max_people:
        wanted = wanted[:max_people]

    wanted = set(wanted)
    total = int(np.sum([t in wanted for t in data.target]))
    done = 0
    started = time.time()

    for image, target in zip(images, data.target):
        if target not in wanted:
            continue

        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        embedding = largest_face_embedding(bgr)
        done += 1
        attempted += 1

        if embedding is not None:
            people.setdefault(names[target], []).append(embedding)

        if done % 200 == 0:
            print(f"  embedded {done}/{total} images ({time.time() - started:.0f}s)")

    stats = {"images_attempted": attempted, "faces_detected": sum(len(v) for v in people.values())}

    return {k: np.stack(v) for k, v in people.items()}, stats


def embed_directory(folder, max_people):
    import cv2

    people = {}
    attempted = 0
    folders = sorted(p for p in Path(folder).iterdir() if p.is_dir())

    if max_people:
        folders = folders[:max_people]

    for person_dir in folders:
        for path in sorted(person_dir.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue

            image = cv2.imread(str(path))

            if image is None:
                continue

            attempted += 1
            embedding = largest_face_embedding(image)

            if embedding is not None:
                people.setdefault(person_dir.name, []).append(embedding)

        print(f"  {person_dir.name}: {len(people.get(person_dir.name, []))} usable images")

    stats = {"images_attempted": attempted, "faces_detected": sum(len(v) for v in people.values())}

    return {k: np.stack(v) for k, v in people.items()}, stats


# --------------------------------------------------------------------------- main

def print_report(result):
    print()
    print("=" * 66)
    print(f"People used: {result['n_people_total']} "
          f"({result['n_enrolled']} enrolled / {result['n_unenrolled']} held out as strangers)")
    print(f"Template size: {result['template_size']} images per enrolled person")
    print(f"Genuine queries: {result['n_genuine_queries']}   Stranger queries: {result['n_unenrolled_queries']}")
    print(f"Genuine-match score percentiles (1/5/50): "
          f"{[round(v, 3) for v in result['genuine_score_percentiles'].values()]}")
    print(f"Stranger best-score percentiles (50/95/99/max): "
          f"{[round(v, 3) for v in result['unenrolled_best_score_percentiles'].values()]}")
    print(f"EER (margin 0): {result['eer_no_margin']:.4f} at threshold {result['eer_threshold_no_margin']}")
    print()
    print(f"{'target FAR':>10} | {'threshold':>9} | {'margin':>6} | {'FRR':>7} | {'stranger FAR':>12} | {'wrong-person':>12}")

    for far, row in result["options"].items():
        if row is None:
            print(f"{far:>10} | no setting met this target on this data")
        else:
            print(f"{far:>10} | {row['threshold']:>9.3f} | {row['margin']:>6.2f} | "
                  f"{row['frr']:>7.4f} | {row['far_open']:>12.4f} | {row['misid']:>12.4f}")

    print("=" * 66)

    if result["n_unenrolled_queries"] < 1000:
        print(f"Note: with {result['n_unenrolled_queries']} stranger images, a FAR below "
              f"~{1 / result['n_unenrolled_queries']:.4f} cannot be measured; 'zero observed' "
              f"only bounds it by about {3 / result['n_unenrolled_queries']:.4f} (95%).")


def pooled_choice(all_arrays, target_far):
    """Pick (threshold, margin) from the error grid averaged over every random split."""
    keys = [(row["margin"], row["threshold"]) for row in all_arrays[0]["grid"]]
    mean = {k: {"frr": 0.0, "far_open": 0.0, "misid": 0.0} for k in keys}

    for arrays in all_arrays:
        for row in arrays["grid"]:
            for name in ("frr", "far_open", "misid"):
                mean[(row["margin"], row["threshold"])][name] += row[name] / len(all_arrays)

    ok = [(k, v) for k, v in mean.items() if v["far_open"] <= target_far and v["misid"] <= target_far]

    if not ok:
        return None

    best_frr = min(v["frr"] for _, v in ok)
    tied = [(k, v) for k, v in ok if v["frr"] == best_frr]
    margin = min(k[0] for k, _ in tied)
    same = sorted((k[1] for k, _ in tied if k[0] == margin))

    return {"margin": margin, "threshold": same[len(same) // 2], "mean_rates": mean}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--lfw", action="store_true", help="download and use Labeled Faces in the Wild")
    source.add_argument("--dir", help="folder with one sub-folder of images per person")
    parser.add_argument("--min-images", type=int, default=10, help="LFW: keep people with at least this many images")
    parser.add_argument("--max-people", type=int, default=0, help="limit people (quick test)")
    parser.add_argument("--template-size", type=int, default=5, help="images per enrolled person (app uses 10)")
    parser.add_argument("--target-far", type=float, default=0.001, help="max stranger-accept and wrong-person rate")
    parser.add_argument("--repeats", type=int, default=10, help="random enrolled/stranger splits to average over")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report-dir", default="reports/recognition", help="where graphs, report.md and report.json go")
    parser.add_argument("--no-write", action="store_true", help="do not update calibration.json")
    args = parser.parse_args()

    if args.lfw:
        people, dataset_stats = embed_lfw(args.min_images, args.max_people)
    else:
        people, dataset_stats = embed_directory(args.dir, args.max_people)

    runs = []
    all_arrays = []
    first_arrays = None

    for repeat in range(max(1, args.repeats)):
        result, arrays = calibrate_from_embeddings(
            people, template_size=args.template_size, target_far=args.target_far, seed=args.seed + repeat
        )
        runs.append(result)
        all_arrays.append(arrays)

        if first_arrays is None:
            first_arrays = arrays

    result = runs[0]
    result["dataset"] = "LFW" if args.lfw else str(args.dir)
    result["date"] = datetime.now().isoformat(timespec="seconds")
    result["dataset_stats"] = dataset_stats

    print_report(result)

    usable = [r["chosen"] for r in runs if r["chosen"] is not None]
    pooled = pooled_choice(all_arrays, args.target_far)

    if pooled is None:
        print("\nNo setting met the target FAR on average over the random splits; calibration.json was NOT changed. "
              "Try a larger --target-far or use more/better data.")
        sys.exit(1)

    final_threshold = float(pooled["threshold"])
    final_margin = float(pooled["margin"])

    if usable:
        thresholds = np.asarray([c["threshold"] for c in usable])
        print(f"\nPer-split best thresholds ({len(usable)}/{len(runs)} splits met the target on their own): "
              f"median {np.median(thresholds):.3f}, mean {thresholds.mean():.3f}, std {thresholds.std():.3f}, "
              f"range {thresholds.min():.3f}-{thresholds.max():.3f}")

    print(f"RECOMMENDED (best setting averaged over {len(runs)} random splits): "
          f"recognition_threshold = {final_threshold:.3f}, ambiguous_margin = {final_margin}")

    from make_report import build_report

    report = build_report(runs, all_arrays, final_threshold, final_margin, args, ROOT / args.report_dir)
    print(f"Report written to {ROOT / args.report_dir} (open report.md; PNG graphs are alongside)")

    if args.no_write:
        return

    existing = {}

    if CALIBRATION_FILE.is_file():
        existing = json.loads(CALIBRATION_FILE.read_text())

    existing["recognition_threshold"] = final_threshold
    existing["ambiguous_margin"] = final_margin
    existing["recognition_calibration"] = report["summary"]

    CALIBRATION_FILE.write_text(json.dumps(existing, indent=2))
    print(f"Wrote {CALIBRATION_FILE}")


if __name__ == "__main__":
    main()
