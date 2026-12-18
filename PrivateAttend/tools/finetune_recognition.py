import argparse
import copy
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BASE_MODEL_NAME = "w600k_mbf.onnx"
OUTPUT_MODEL_NAME = "w600k_mbf_indian.onnx"


def discover_dataset(root, min_images, max_per_identity=0):
    paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)

    if not paths:
        raise SystemExit(f"No images found under {root}")

    by_folder = {}
    for path in paths:
        by_folder.setdefault(path.parent.name, []).append(path)

    usable_folders = [k for k, v in by_folder.items() if len(v) >= 2]

    if len(usable_folders) >= 10:
        grouped = by_folder
        print(f"Identity source: sub-folder names ({len(by_folder)} folders)")
    else:
        grouped = {}
        for path in paths:
            label = re.sub(r"[\s_\-\.]*\d+$", "", path.stem).strip().lower()
            grouped.setdefault(label or path.stem, []).append(path)
        print(f"Identity source: file names ({len(grouped)} identities)")

    grouped = {k: v for k, v in grouped.items() if len(v) >= min_images}

    if max_per_identity:
        rng = random.Random(0)
        grouped = {k: (rng.sample(v, max_per_identity) if len(v) > max_per_identity else v) for k, v in grouped.items()}
    print(f"{len(grouped)} identities with >= {min_images} images, "
          f"{sum(len(v) for v in grouped.values())} images")

    if len(grouped) < 20:
        raise SystemExit("Fewer than 20 usable identities; cannot make disjoint train/val/calibration splits.")

    return grouped


def padded_variants(image):
    height, width = image.shape[:2]
    pad = int(0.6 * max(height, width))
    mean_color = [int(v) for v in image.reshape(-1, 3).mean(axis=0)]

    for mode in (cv2.BORDER_CONSTANT, cv2.BORDER_REFLECT, cv2.BORDER_REPLICATE):
        bordered = cv2.copyMakeBorder(image, pad, pad, pad, pad, mode, value=mean_color)
        scale = max(1.0, 320.0 / max(bordered.shape[:2]))

        if scale > 1.0:
            bordered = cv2.resize(bordered, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        yield bordered


def detect_and_align(grouped, cache_file, max_side, keep_undetected):
    if cache_file.is_file():
        data = np.load(cache_file, allow_pickle=True)
        print(f"Loaded aligned-face cache: {cache_file}")
        return {k: data[k] for k in data.files}

    import onnxruntime
    from insightface.app import FaceAnalysis
    from insightface.utils import face_align

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
        if "CUDAExecutionProvider" in onnxruntime.get_available_providers() else ["CPUExecutionProvider"]
    detector = FaceAnalysis(name="buffalo_s", allowed_modules=["detection"], providers=providers)
    detector.prepare(ctx_id=0 if providers[0].startswith("CUDA") else -1, det_size=(640, 640))

    def largest(faces):
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    total = sum(len(v) for v in grouped.values())
    crops = {}
    attempted = 0
    kept = 0
    kept_padded = 0
    sizes = []
    started = time.time()
    warned = False

    for label, paths in grouped.items():
        items = []

        for path in paths:
            image = cv2.imread(str(path))
            attempted += 1

            if image is None:
                continue

            if len(sizes) < 200:
                sizes.append(image.shape[:2])

            height, width = image.shape[:2]
            if max(height, width) > max_side:
                scale = max_side / max(height, width)
                image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)

            faces = detector.get(image)
            source = image

            if not faces:
                for variant in padded_variants(image):
                    faces = detector.get(variant)

                    if faces:
                        source = variant
                        kept_padded += 1
                        break

            if not faces:
                if keep_undetected:
                    items.append(cv2.resize(image, (112, 112), interpolation=cv2.INTER_AREA))
                    kept += 1

                continue

            face = largest(faces)
            items.append(face_align.norm_crop(source, face.kps, 112))
            kept += 1

        if items:
            crops[label] = np.stack(items).astype(np.uint8)

        if attempted % 1000 < len(paths):
            elapsed = time.time() - started
            remaining = elapsed / max(attempted, 1) * (total - attempted)
            print(f"  {attempted}/{total} images, {kept} faces ({kept / max(attempted, 1):.0%}), "
                  f"{elapsed:.0f}s elapsed, ~{remaining / 60:.0f} min left")

        if not warned and attempted >= 300 and kept / attempted < 0.3:
            warned = True
            mean_h = np.mean([s[0] for s in sizes])
            mean_w = np.mean([s[1] for s in sizes])
            print(f"WARNING: only {kept}/{attempted} faces detected so far. Average image size "
                  f"{mean_w:.0f}x{mean_h:.0f}. Check that the dataset really contains face photos.")

    print(f"Face detection rate: {kept}/{attempted} = {kept / max(attempted, 1):.1%} "
          f"({kept_padded} needed padding)")

    if kept < 0.2 * attempted:
        print("Detection rate is very low; fine-tuning on so few faces is not meaningful.")

    np.savez_compressed(cache_file, **crops)

    return crops


def split_identities(crops, seed, val_fraction, calib_fraction, min_images):
    names = sorted(n for n in crops if len(crops[n]) >= min_images)
    rng = random.Random(seed)
    rng.shuffle(names)

    n_calib = max(10, int(round(len(names) * calib_fraction)))
    n_val = max(5, int(round(len(names) * val_fraction)))
    calib = names[:n_calib]
    val = names[n_calib:n_calib + n_val]
    train = names[n_calib + n_val:]

    if len(train) < 10:
        raise SystemExit("Too few identities left for training after splitting.")

    print(f"Identity split (disjoint): train {len(train)} / val {len(val)} / calibration {len(calib)}")

    return train, val, calib


def to_tensor_batch(torch, crops_bgr, device):
    rgb = crops_bgr[..., ::-1].astype(np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2)

    return ((tensor - 127.5) / 127.5).to(device)


def embed_crops(torch, model, crops, device, batch_size=128):
    model.eval()
    outputs = []

    with torch.no_grad():
        for start in range(0, len(crops), batch_size):
            batch = to_tensor_batch(torch, crops[start:start + batch_size], device)
            features = model(batch)
            features = torch.nn.functional.normalize(features, dim=1)
            outputs.append(features.cpu().numpy())

    return np.concatenate(outputs).astype(np.float32)


def embed_groups(torch, model, crops, names, device):
    return {n: embed_crops(torch, model, crops[n], device) for n in names}


def pair_scores(embeddings_by_name, max_images=6000, seed=0):
    rng = np.random.default_rng(seed)
    vectors = []
    labels = []

    for index, name in enumerate(sorted(embeddings_by_name)):
        vectors.append(embeddings_by_name[name])
        labels.extend([index] * len(embeddings_by_name[name]))

    vectors = np.concatenate(vectors)
    labels = np.asarray(labels)

    if len(vectors) > max_images:
        pick = rng.choice(len(vectors), max_images, replace=False)
        vectors = vectors[pick]
        labels = labels[pick]

    similarity = vectors @ vectors.T
    upper = np.triu_indices(len(vectors), k=1)
    scores = similarity[upper]
    same = (labels[:, None] == labels[None, :])[upper]

    return scores[same], scores[~same]


def verification_metrics(embeddings_by_name, max_images=6000, seed=0):
    genuine, impostor = pair_scores(embeddings_by_name, max_images, seed)
    result = {}

    for far in (1e-2, 1e-3):
        threshold = float(np.quantile(impostor, 1 - far))
        result[f"tar_at_far_{far:g}"] = float(np.mean(genuine >= threshold))

    grid = np.linspace(-0.2, 1.0, 1201)
    frr = np.array([(genuine < t).mean() for t in grid])
    far_curve = np.array([(impostor >= t).mean() for t in grid])
    index = int(np.argmin(np.abs(frr - far_curve)))
    result["eer"] = float((frr[index] + far_curve[index]) / 2)
    result["genuine_mean"] = float(genuine.mean())
    result["impostor_mean"] = float(impostor.mean())

    return result


def plot_training(history, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    axes[0].plot(epochs, [h["loss"] for h in history], marker="o")
    axes[0].set_title("Training loss (ArcFace + distillation)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["tar_at_far_0.001"] for h in history], marker="o", label="TAR @ FAR 0.1%")
    axes[1].plot(epochs, [h["tar_at_far_0.01"] for h in history], marker="o", label="TAR @ FAR 1%")
    axes[1].axhline(history[0]["base_tar_at_far_0.001"], color="gray", linestyle="--", label="pretrained @ 0.1%")
    axes[1].axhline(history[0]["base_tar_at_far_0.01"], color="silver", linestyle="--", label="pretrained @ 1%")
    axes[1].set_title("Validation TAR (unseen identities)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("TAR")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [h["eer"] for h in history], marker="o", label="fine-tuned")
    axes[2].axhline(history[0]["base_eer"], color="gray", linestyle="--", label="pretrained")
    axes[2].set_title("Validation EER (lower is better)")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("EER")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(out_dir / "8_training_curves.png", dpi=130)
    plt.close(figure)


def plot_comparison(base_embeddings, new_embeddings, base_threshold, new_threshold, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base_genuine, base_impostor = pair_scores(base_embeddings)
    new_genuine, new_impostor = pair_scores(new_embeddings)

    figure, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    bins = np.linspace(-0.3, 1.0, 80)

    for axis, genuine, impostor, threshold, title in (
        (axes[0], base_genuine, base_impostor, base_threshold, "Pretrained model"),
        (axes[1], new_genuine, new_impostor, new_threshold, "Fine-tuned model"),
    ):
        axis.hist(impostor, bins=bins, alpha=0.6, density=True, label="different people")
        axis.hist(genuine, bins=bins, alpha=0.6, density=True, label="same person")

        if threshold is not None:
            axis.axvline(threshold, color="red", linestyle="--", label=f"threshold {threshold:.3f}")

        axis.set_title(f"{title}: score distributions")
        axis.set_xlabel("cosine similarity")
        axis.set_ylabel("density")
        axis.legend()
        axis.grid(alpha=0.3)

    for genuine, impostor, label in (
        (base_genuine, base_impostor, "pretrained"),
        (new_genuine, new_impostor, "fine-tuned"),
    ):
        thresholds = np.linspace(-0.3, 1.0, 1301)
        far = np.array([(impostor >= t).mean() for t in thresholds])
        tar = np.array([(genuine >= t).mean() for t in thresholds])
        axes[2].plot(np.maximum(far, 1e-6), tar, label=label)

    axes[2].set_xscale("log")
    axes[2].set_title("ROC on held-out identities")
    axes[2].set_xlabel("false accept rate (log)")
    axes[2].set_ylabel("true accept rate")
    axes[2].legend()
    axes[2].grid(alpha=0.3, which="both")

    figure.tight_layout()
    figure.savefig(out_dir / "9_pretrained_vs_finetuned.png", dpi=130)
    plt.close(figure)


def build_training_classes(crops, train_names):
    images = []
    labels = []

    for index, name in enumerate(train_names):
        images.append(crops[name])
        labels.extend([index] * len(crops[name]))

    return np.concatenate(images), np.asarray(labels, dtype=np.int64)


def augment(image, rng):
    if rng.random() < 0.5:
        image = image[:, ::-1]

    angle = rng.uniform(-8, 8)
    scale = rng.uniform(0.94, 1.06)
    shift_x = rng.uniform(-5, 5)
    shift_y = rng.uniform(-5, 5)
    matrix = cv2.getRotationMatrix2D((56, 56), angle, scale)
    matrix[:, 2] += (shift_x, shift_y)
    image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (112, 112),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    alpha = rng.uniform(0.7, 1.3)
    beta = rng.uniform(-25, 25)
    image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255)

    if rng.random() < 0.3:
        kernel = int(rng.choice([3, 5]))
        image = cv2.GaussianBlur(image, (kernel, kernel), 0)

    if rng.random() < 0.3:
        quality = int(rng.integers(35, 90))
        ok, encoded = cv2.imencode(".jpg", image.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    return np.asarray(image, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="dataset root folder")
    parser.add_argument("--work-dir", default="work")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--margin-loss", type=float, default=0.3)
    parser.add_argument("--scale", type=float, default=32.0)
    parser.add_argument("--distill", type=float, default=5.0)
    parser.add_argument("--min-images", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--calib-fraction", type=float, default=0.25)
    parser.add_argument("--template-size", type=int, default=5)
    parser.add_argument("--target-far", type=float, default=0.001)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--max-per-identity", type=int, default=60)
    parser.add_argument("--keep-undetected", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--base-model", default=str(Path.home() / ".insightface/models/buffalo_s" / BASE_MODEL_NAME))
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from onnx2torch import convert

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    work_dir = ROOT / args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    if not Path(args.base_model).is_file():
        from insightface.app import FaceAnalysis
        FaceAnalysis(name="buffalo_s", allowed_modules=["detection", "recognition"],
                     providers=["CPUExecutionProvider"])

    grouped = discover_dataset(args.data, args.min_images, args.max_per_identity)
    crops = detect_and_align(grouped, work_dir / "aligned_faces.npz", args.max_side, args.keep_undetected)
    train_names, val_names, calib_names = split_identities(
        crops, args.seed, args.val_fraction, args.calib_fraction, args.min_images
    )
    (work_dir / "split.json").write_text(json.dumps(
        {"train": train_names, "val": val_names, "calibration": calib_names}, indent=2))

    teacher = convert(args.base_model).to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    student = copy.deepcopy(teacher)
    for parameter in student.parameters():
        parameter.requires_grad_(True)

    train_images, train_labels = build_training_classes(crops, train_names)
    train_embeddings = embed_crops(torch, teacher, train_images, device)

    head_weight = np.stack([
        train_embeddings[train_labels == i].mean(axis=0) for i in range(len(train_names))
    ])
    head_weight = head_weight / np.linalg.norm(head_weight, axis=1, keepdims=True)
    head = nn.Parameter(torch.from_numpy(head_weight.astype(np.float32)).to(device))
    teacher_targets = torch.from_numpy(train_embeddings)

    cos_m = np.cos(args.margin_loss)
    sin_m = np.sin(args.margin_loss)
    threshold_cos = np.cos(np.pi - args.margin_loss)
    margin_floor = np.sin(np.pi - args.margin_loss) * args.margin_loss

    def arcface_loss(features, labels):
        cosine = F.linear(F.normalize(features), F.normalize(head)).clamp(-1 + 1e-7, 1 - 1e-7)
        sine = torch.sqrt(1.0 - cosine * cosine)
        phi = cosine * cos_m - sine * sin_m
        phi = torch.where(cosine > threshold_cos, phi, cosine - margin_floor)
        one_hot = F.one_hot(labels, num_classes=cosine.shape[1]).float()
        logits = args.scale * (one_hot * phi + (1.0 - one_hot) * cosine)

        return F.cross_entropy(logits, labels)

    class TrainSet(torch.utils.data.Dataset):
        def __len__(self):
            return len(train_images)

        def __getitem__(self, index):
            rng = np.random.default_rng((args.seed * 1000003 + index * 7919 + int(time.time() * 1000)) % (2 ** 32))
            image = augment(train_images[index], rng)

            return (
                torch.from_numpy(np.ascontiguousarray(image)),
                int(train_labels[index]),
                index,
            )

    loader = torch.utils.data.DataLoader(
        TrainSet(), batch_size=args.batch_size, shuffle=True, drop_last=len(train_images) > args.batch_size,
        num_workers=args.workers, persistent_workers=args.workers > 0
    )

    optimizer = torch.optim.AdamW(
        [{"params": student.parameters(), "lr": args.lr, "weight_decay": 1e-4},
         {"params": [head], "lr": args.head_lr, "weight_decay": 0.0}]
    )
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr, args.head_lr], total_steps=total_steps, pct_start=0.15
    )

    def set_train_mode():
        student.train()
        for module in student.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.eval()

    baseline_val = verification_metrics(embed_groups(torch, teacher, crops, val_names, device))
    print(f"Baseline (pretrained) on held-out val identities: {baseline_val}")

    best_score = baseline_val["tar_at_far_0.001"] - 0.5 * baseline_val["eer"]
    best_state = None
    best_epoch = 0
    best_metrics = baseline_val
    history = []

    for epoch in range(1, args.epochs + 1):
        set_train_mode()
        running = 0.0
        batches = 0

        for batch_images, batch_labels, batch_index in loader:
            rgb = batch_images.numpy()[..., ::-1].astype(np.float32)
            tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2)
            tensor = ((tensor - 127.5) / 127.5).to(device)
            labels = batch_labels.to(device)
            targets = teacher_targets[batch_index].to(device)

            features = student(tensor)
            loss = arcface_loss(features, labels)
            loss = loss + args.distill * (1.0 - F.cosine_similarity(features, targets, dim=1)).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            running += float(loss.item())
            batches += 1

        metrics = verification_metrics(embed_groups(torch, student, crops, val_names, device))
        score = metrics["tar_at_far_0.001"] - 0.5 * metrics["eer"]
        print(f"epoch {epoch:02d} loss {running / max(batches, 1):.4f} | val TAR@FAR1e-3 "
              f"{metrics['tar_at_far_0.001']:.4f} TAR@FAR1e-2 {metrics['tar_at_far_0.01']:.4f} "
              f"EER {metrics['eer']:.4f}")

        history.append({
            "epoch": epoch, "loss": running / max(batches, 1),
            "tar_at_far_0.001": metrics["tar_at_far_0.001"], "tar_at_far_0.01": metrics["tar_at_far_0.01"],
            "eer": metrics["eer"], "base_tar_at_far_0.001": baseline_val["tar_at_far_0.001"],
            "base_tar_at_far_0.01": baseline_val["tar_at_far_0.01"], "base_eer": baseline_val["eer"],
        })

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(student.state_dict())
            best_epoch = epoch
            best_metrics = metrics

    finetuned = best_state is not None

    if finetuned:
        student.load_state_dict(best_state)
        print(f"Best epoch: {best_epoch}")
        final_model = student
    else:
        print("Fine-tuning did not beat the pretrained model on held-out identities; keeping pretrained weights.")
        final_model = teacher

    final_model.eval()
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    output_path = models_dir / OUTPUT_MODEL_NAME
    dummy = torch.randn(1, 3, 112, 112, device=device)

    export_kwargs = dict(
        input_names=["input.1"], output_names=["feature"],
        dynamic_axes={"input.1": {0: "batch"}, "feature": {0: "batch"}},
        opset_version=13,
    )

    try:
        torch.onnx.export(final_model, dummy, str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(final_model, dummy, str(output_path), **export_kwargs)

    from insightface.model_zoo import get_model

    exported = get_model(str(output_path), providers=["CPUExecutionProvider"])
    exported.prepare(ctx_id=-1)

    sample = crops[calib_names[0]][:4]
    onnx_features = np.stack([exported.get_feat(image).flatten() for image in sample])
    onnx_features = onnx_features / np.linalg.norm(onnx_features, axis=1, keepdims=True)
    torch_features = embed_crops(torch, final_model, sample, device)
    parity = float(np.max(np.abs(onnx_features - torch_features)))
    print(f"ONNX export check (max abs diff vs PyTorch): {parity:.2e}")

    if parity > 1e-3:
        raise SystemExit("Exported ONNX model does not match the PyTorch model; not writing calibration.json.")

    from calibrate_recognition import calibrate_from_embeddings, pooled_choice
    from make_report import build_report

    base_embeddings = embed_groups(torch, teacher, crops, calib_names, device)
    new_embeddings = embed_groups(torch, final_model, crops, calib_names, device)

    smallest = sorted(len(v) for v in new_embeddings.values())
    template_size = args.template_size

    while template_size > 1 and sum(1 for n in smallest if n >= template_size + 3) < 10:
        template_size -= 1

    print(f"Calibration identities: {len(calib_names)} (held out from training); template size: {template_size}")

    def run_calibration(embeddings, label):
        runs = []
        arrays = []

        for repeat in range(max(1, args.repeats)):
            result, data = calibrate_from_embeddings(
                embeddings, template_size=template_size, target_far=args.target_far, seed=args.seed + repeat
            )
            runs.append(result)
            arrays.append(data)

        pooled = pooled_choice(arrays, args.target_far)
        print(f"[{label}] EER {runs[0]['eer_no_margin']:.4f} | rank-1 {runs[0]['rank1_accuracy_closed_set']:.4f} | "
              f"pooled choice: {None if pooled is None else (pooled['threshold'], pooled['margin'])}")

        return runs, arrays, pooled

    base_runs, base_arrays, base_pooled = run_calibration(base_embeddings, "pretrained")
    new_runs, new_arrays, new_pooled = run_calibration(new_embeddings, "fine-tuned" if finetuned else "pretrained (kept)")

    if new_pooled is None:
        print("No setting met the target FAR; raise --target-far or add data. calibration.json NOT written.")
        sys.exit(1)

    threshold = float(new_pooled["threshold"])
    margin = float(new_pooled["margin"])
    print(f"RECOMMENDED: recognition_threshold = {threshold:.3f}, ambiguous_margin = {margin}")

    report_args = SimpleNamespace(
        template_size=template_size, target_far=args.target_far, repeats=args.repeats,
        lfw=False, dir=args.data, seed=args.seed
    )
    new_runs[0]["dataset"] = "Indian face dataset (held-out identities)"
    new_runs[0]["date"] = datetime.now().isoformat(timespec="seconds")
    new_runs[0]["dataset_stats"] = {"images_attempted": int(sum(len(v) for v in grouped.values())),
                                    "faces_detected": int(sum(len(crops[n]) for n in crops))}
    report = build_report(new_runs, new_arrays, threshold, margin, report_args, ROOT / "reports" / "finetuned")

    if base_pooled is not None:
        base_runs[0]["dataset"] = "Indian face dataset (held-out identities, pretrained model)"
        base_runs[0]["date"] = new_runs[0]["date"]
        base_runs[0]["dataset_stats"] = new_runs[0]["dataset_stats"]
        build_report(base_runs, base_arrays, float(base_pooled["threshold"]), float(base_pooled["margin"]),
                     report_args, ROOT / "reports" / "pretrained_baseline")

    report_dir = ROOT / "reports" / "finetuned"
    plot_training(history, report_dir) if history else None
    plot_comparison(base_embeddings, new_embeddings,
                    None if base_pooled is None else float(base_pooled["threshold"]), threshold, report_dir)
    (report_dir / "training_history.json").write_text(json.dumps(history, indent=2))

    summary = {
        "finetuned": finetuned,
        "best_epoch": best_epoch,
        "val_pretrained": baseline_val,
        "val_selected": best_metrics,
        "pretrained_threshold": None if base_pooled is None else float(base_pooled["threshold"]),
        "pretrained_margin": None if base_pooled is None else float(base_pooled["margin"]),
        "pretrained_eer": base_runs[0]["eer_no_margin"],
        "selected_eer": new_runs[0]["eer_no_margin"],
        "train_identities": len(train_names),
        "val_identities": len(val_names),
        "calibration_identities": len(calib_names),
    }
    (ROOT / "reports" / "finetuned" / "finetune_summary.json").write_text(json.dumps(summary, indent=2))

    if args.no_write:
        return

    calibration_file = ROOT / "calibration.json"
    existing = json.loads(calibration_file.read_text()) if calibration_file.is_file() else {}
    existing["recognition_threshold"] = threshold
    existing["ambiguous_margin"] = margin
    existing["recognition_model"] = f"models/{OUTPUT_MODEL_NAME}"
    existing["recognition_calibration"] = report["summary"]
    existing["finetune"] = summary
    calibration_file.write_text(json.dumps(existing, indent=2))
    print(f"Wrote {calibration_file} and {output_path}")


if __name__ == "__main__":
    main()
