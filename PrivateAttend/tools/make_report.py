"""Graphs, statistics tables and report.md/report.json for tools/calibrate_recognition.py."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

FINE = np.round(np.arange(0.0, 1.0001, 0.001), 3)


def wilson(successes, total, z=1.96):
    """95% Wilson confidence interval for a proportion."""
    if total == 0:
        return (0.0, 1.0)

    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator

    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def rates(arrays, threshold, margin):
    g_accept = (arrays["gen_best"] >= threshold) & (arrays["gen_lead"] >= margin)
    u_accept = (arrays["stranger_best"] >= threshold) & (arrays["stranger_lead"] >= margin)
    correct = g_accept & (arrays["gen_idx"] == arrays["gen_true"])
    wrong = g_accept & (arrays["gen_idx"] != arrays["gen_true"])

    n_gen = len(g_accept)
    n_unk = len(u_accept)

    return {
        "n_genuine": int(n_gen),
        "n_strangers": int(n_unk),
        "tar": float(correct.sum() / n_gen),
        "tar_ci": wilson(int(correct.sum()), n_gen),
        "frr": float((~g_accept).sum() / n_gen),
        "frr_ci": wilson(int((~g_accept).sum()), n_gen),
        "far": float(u_accept.sum() / n_unk),
        "far_ci": wilson(int(u_accept.sum()), n_unk),
        "far_events": int(u_accept.sum()),
        "misid": float(wrong.sum() / n_gen),
        "misid_ci": wilson(int(wrong.sum()), n_gen),
        "misid_events": int(wrong.sum()),
    }


def curve(arrays, margin):
    rows = [rates(arrays, t, margin) for t in FINE]

    return {
        "far": np.asarray([r["far"] for r in rows]),
        "frr": np.asarray([r["frr"] for r in rows]),
        "tar": np.asarray([r["tar"] for r in rows]),
        "misid": np.asarray([r["misid"] for r in rows]),
    }


def fmt_ci(value, ci):
    return f"{value * 100:.2f}% ({ci[0] * 100:.2f}-{ci[1] * 100:.2f})"


def build_report(runs, all_arrays, final_threshold, final_margin, args, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays = all_arrays[0]
    result = runs[0]
    target = result["target_far"]
    chosen_all = [r["chosen"] for r in runs if r["chosen"] is not None]

    c0 = curve(arrays, 0.0)
    cm = curve(arrays, final_margin)
    op = rates(arrays, final_threshold, final_margin)
    per_split = [rates(a, final_threshold, final_margin) for a in all_arrays]
    split_stats = {
        name: (float(np.mean([r[name] for r in per_split])), float(np.std([r[name] for r in per_split])))
        for name in ("tar", "frr", "far", "misid")
    }
    split_max = {name: float(np.max([r[name] for r in per_split])) for name in ("far", "misid")}

    # ---- EER and AUC (open-set TAR vs FAR, margin 0)
    eer_index = int(np.argmin(np.abs(c0["far"] - c0["frr"])))
    eer = float((c0["far"][eer_index] + c0["frr"][eer_index]) / 2)
    eer_threshold = float(FINE[eer_index])
    order = np.argsort(c0["far"], kind="stable")
    auc = float(np.trapezoid(c0["tar"][order], c0["far"][order])) if hasattr(np, "trapezoid") \
        else float(np.trapz(c0["tar"][order], c0["far"][order]))

    # ---- TAR at fixed FAR
    tar_at_far = []

    for far_target in (0.1, 0.01, 0.001):
        ok = np.where(cm["far"] <= far_target)[0]

        if len(ok) == 0:
            tar_at_far.append({"far_target": far_target, "threshold": None, "tar": None})
        else:
            index = int(ok[0])
            tar_at_far.append({"far_target": far_target, "threshold": float(FINE[index]), "tar": float(cm["tar"][index])})

    colors = {"genuine": "#1f9d6b", "other": "#e0a030", "stranger": "#d64550", "line": "#222222"}

    # ---- 1 score distributions
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(-0.1, 1.0, 80)
    ax.hist(arrays["genuine_scores"], bins=bins, alpha=0.65, density=True, color=colors["genuine"],
            label=f"same person (n={len(arrays['genuine_scores'])})")
    ax.hist(arrays["other_enrolled_best"], bins=bins, alpha=0.55, density=True, color=colors["other"],
            label="best OTHER enrolled person")
    ax.hist(arrays["stranger_best"], bins=bins, alpha=0.55, density=True, color=colors["stranger"],
            label=f"unenrolled stranger, best score (n={len(arrays['stranger_best'])})")
    ax.axvline(final_threshold, color=colors["line"], linestyle="--", label=f"chosen threshold {final_threshold:.3f}")
    ax.set_xlabel("match score (mean of top-2 cosine similarities)")
    ax.set_ylabel("density")
    ax.set_title("Score distributions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "1_score_distributions.png", dpi=130)
    plt.close(fig)

    # ---- 2 ROC
    fig, ax = plt.subplots(figsize=(6, 5))
    floor = 1.0 / max(len(arrays["stranger_best"]), 1)
    show = c0["tar"] > 0
    ax.plot(np.maximum(c0["far"][show], floor / 2), c0["tar"][show], label="margin 0", color="#4a6fe3")

    if final_margin != 0:
        showm = cm["tar"] > 0
        ax.plot(np.maximum(cm["far"][showm], floor / 2), cm["tar"][showm], label=f"margin {final_margin}", color="#1f9d6b")

    ax.scatter([max(op["far"], floor / 2)], [op["tar"]], color=colors["stranger"], zorder=5,
               label=f"chosen (thr {final_threshold:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("false accept rate on strangers (log scale)")
    ax.set_ylabel("true accept rate (correct person)")
    ax.set_title(f"ROC (open set)   AUC={auc:.4f}")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "2_roc.png", dpi=130)
    plt.close(fig)

    # ---- 3 DET
    fig, ax = plt.subplots(figsize=(6, 5))
    show = c0["frr"] < 1
    ax.plot(np.maximum(c0["far"][show], floor / 2), np.maximum(c0["frr"][show], 1e-4), label="margin 0", color="#4a6fe3")

    if final_margin != 0:
        showm = cm["frr"] < 1
        ax.plot(np.maximum(cm["far"][showm], floor / 2), np.maximum(cm["frr"][showm], 1e-4), label=f"margin {final_margin}", color="#1f9d6b")

    ax.scatter([max(op["far"], floor / 2)], [max(op["frr"], 1e-4)], color=colors["stranger"], zorder=5, label="chosen")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("false accept rate (strangers)")
    ax.set_ylabel("false reject rate (enrolled people)")
    ax.set_title(f"DET curve   EER={eer * 100:.2f}% (thr {eer_threshold:.3f})")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "3_det.png", dpi=130)
    plt.close(fig)

    # ---- 4 error rates vs threshold
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(FINE, cm["frr"], label="false reject (enrolled)", color="#4a6fe3")
    ax.plot(FINE, cm["far"], label="false accept (stranger)", color=colors["stranger"])
    ax.plot(FINE, cm["misid"], label="wrong person accepted", color=colors["other"])
    ax.axvline(final_threshold, color=colors["line"], linestyle="--", label=f"chosen {final_threshold:.3f}")
    ax.axhline(target, color="grey", linestyle=":", label=f"target {target}")
    ax.set_xlim(0.2, 0.95)
    ax.set_xlabel("threshold")
    ax.set_ylabel("rate")
    ax.set_title(f"Error rates vs threshold (margin {final_margin})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "4_error_rates_vs_threshold.png", dpi=130)
    plt.close(fig)

    # ---- 5 threshold x margin heatmap
    margins = sorted({row["margin"] for row in arrays["grid"]})
    thresholds = sorted({row["threshold"] for row in arrays["grid"]})
    frr_matrix = np.full((len(margins), len(thresholds)), np.nan)

    for row in arrays["grid"]:
        ok = row["far_open"] <= target and row["misid"] <= target
        frr_matrix[margins.index(row["margin"]), thresholds.index(row["threshold"])] = row["frr"] if ok else np.nan

    fig, ax = plt.subplots(figsize=(9, 3.8))
    image = ax.imshow(np.ma.masked_invalid(frr_matrix), aspect="auto", origin="lower", cmap="viridis_r",
                      extent=[thresholds[0], thresholds[-1], -0.5, len(margins) - 0.5])
    ax.set_yticks(range(len(margins)))
    ax.set_yticklabels([str(m) for m in margins])
    ax.set_xlabel("threshold")
    ax.set_ylabel("ambiguity margin")
    ax.set_title(f"False-reject rate where stranger-FAR and wrong-person rate <= {target} (grey = target not met)")
    fig.colorbar(image, ax=ax, label="FRR")
    fig.tight_layout()
    fig.savefig(out_dir / "5_threshold_margin_heatmap.png", dpi=130)
    plt.close(fig)

    # ---- 6 stability across random splits
    if len(chosen_all) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        thr = [c["threshold"] for c in chosen_all]
        frr = [c["frr"] * 100 for c in chosen_all]
        axes[0].plot(range(len(thr)), thr, "o-", color="#4a6fe3")
        axes[0].axhline(final_threshold, color=colors["line"], linestyle="--", label="recommended (pooled)")
        axes[0].set_xlabel("random split")
        axes[0].set_ylabel("chosen threshold")
        axes[0].set_title("Threshold across random splits")
        axes[0].legend()
        axes[1].bar(range(len(frr)), frr, color="#1f9d6b")
        axes[1].set_xlabel("random split")
        axes[1].set_ylabel("false reject rate (%)")
        axes[1].set_title("FRR at each split's chosen setting")
        fig.tight_layout()
        fig.savefig(out_dir / "6_split_stability.png", dpi=130)
        plt.close(fig)

    # ---- 7 dataset
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.hist(arrays["images_per_person"], bins=30, color="#6a7b8c")
    ax.set_xlabel("usable images per person")
    ax.set_ylabel("people")
    ax.set_title("Dataset: images per person")
    fig.tight_layout()
    fig.savefig(out_dir / "7_dataset_images_per_person.png", dpi=130)
    plt.close(fig)

    # ---- numbers
    ds = result.get("dataset_stats", {})
    detect_rate = ds.get("faces_detected", 0) / max(ds.get("images_attempted", 1), 1)
    thr_arr = np.asarray([c["threshold"] for c in chosen_all])

    summary = {
        "dataset": result["dataset"],
        "date": result["date"],
        "recognition_threshold": final_threshold,
        "ambiguous_margin": final_margin,
        "target_far": target,
        "template_size": result["template_size"],
        "n_people_used": result["n_people_total"],
        "n_enrolled": result["n_enrolled"],
        "n_strangers": result["n_unenrolled"],
        "images_attempted": ds.get("images_attempted"),
        "faces_detected": ds.get("faces_detected"),
        "face_detection_rate": detect_rate,
        "repeats": len(runs),
        "repeats_meeting_target": len(chosen_all),
        "threshold_median": float(np.median(thr_arr)),
        "threshold_mean": float(thr_arr.mean()),
        "threshold_std": float(thr_arr.std()),
        "threshold_min": float(thr_arr.min()),
        "threshold_max": float(thr_arr.max()),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "auc_open_set": auc,
        "rank1_accuracy_closed_set": result["rank1_accuracy_closed_set"],
        "operating_point_split0": op,
        "operating_point_mean_over_splits": {k: {"mean": v[0], "std": v[1]} for k, v in split_stats.items()},
        "worst_split_far": split_max["far"],
        "worst_split_misid": split_max["misid"],
        "tar_at_far": tar_at_far,
    }

    json_ready = json.loads(json.dumps({"summary": summary, "runs": [
        {k: v for k, v in r.items() if k != "options"} | {"options": r["options"]} for r in runs
    ]}, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out_dir / "report.json").write_text(json.dumps(json_ready, indent=2))

    # ---- markdown
    lines = []
    add = lines.append
    add("# Recognition threshold calibration report\n")
    add(f"*Dataset:* **{summary['dataset']}**  |  *Generated:* {summary['date']}  |  *Model:* InsightFace buffalo_s\n")
    add("## Result\n")
    add("| Setting | Value |\n|---|---|")
    add(f"| `recognition_threshold` | **{final_threshold:.3f}** |")
    add(f"| `ambiguous_margin` | **{final_margin}** |")
    add(f"| Target (stranger-accept and wrong-person rate) | <= {target} |")
    add("")
    add("## Dataset\n")
    add("| | |\n|---|---|")
    add(f"| Images attempted | {summary['images_attempted']} |")
    add(f"| Faces detected | {summary['faces_detected']} ({detect_rate * 100:.1f}%) |")
    add(f"| People used (>= {summary['template_size']} + 3 usable images) | {summary['n_people_used']} |")
    add(f"| Enrolled / held-out strangers | {summary['n_enrolled']} / {summary['n_strangers']} |")
    add(f"| Template size | {summary['template_size']} images per enrolled person |")
    add(f"| Genuine queries / stranger queries | {op['n_genuine']} / {op['n_strangers']} |")
    add("")
    add("![dataset](7_dataset_images_per_person.png)\n")
    add(f"## Operating point (threshold {final_threshold:.3f}, margin {final_margin})\n")
    add(f"Averaged over {len(all_arrays)} random enrolled/stranger splits (mean +/- std; splits reuse the same images, so treat as a stability check, not independent trials):\n")
    add("| Metric | Mean +/- std over splits | Worst split |\n|---|---|---|")
    add(f"| True accept (right person) | {split_stats['tar'][0] * 100:.2f}% +/- {split_stats['tar'][1] * 100:.2f} | |")
    add(f"| False reject | {split_stats['frr'][0] * 100:.2f}% +/- {split_stats['frr'][1] * 100:.2f} | |")
    add(f"| False accept (stranger) | {split_stats['far'][0] * 100:.3f}% +/- {split_stats['far'][1] * 100:.3f} | {split_max['far'] * 100:.3f}% |")
    add(f"| Wrong person accepted | {split_stats['misid'][0] * 100:.3f}% +/- {split_stats['misid'][1] * 100:.3f} | {split_max['misid'] * 100:.3f}% |")
    add("")
    add("Split 0 in detail, with 95% Wilson confidence intervals:\n")
    add("| Metric | Value (95% CI) | Events |\n|---|---|---|")
    add(f"| True accept (right person) | {fmt_ci(op['tar'], op['tar_ci'])} | |")
    add(f"| False reject (enrolled person not recognised) | {fmt_ci(op['frr'], op['frr_ci'])} | |")
    add(f"| False accept (stranger let in) | {fmt_ci(op['far'], op['far_ci'])} | {op['far_events']} of {op['n_strangers']} |")
    add(f"| Wrong person accepted | {fmt_ci(op['misid'], op['misid_ci'])} | {op['misid_events']} of {op['n_genuine']} |")
    add("")
    add("## Summary statistics\n")
    add("| Statistic | Value |\n|---|---|")
    add(f"| Equal error rate (margin 0) | {eer * 100:.2f}% at threshold {eer_threshold:.3f} |")
    add(f"| AUC (open-set TAR vs FAR) | {auc:.4f} |")
    add(f"| Closed-set rank-1 accuracy (no threshold) | {summary['rank1_accuracy_closed_set'] * 100:.2f}% |")
    add(f"| Same-person score percentiles 1 / 5 / 50 | {' / '.join(f'{v:.3f}' for v in result['genuine_score_percentiles'].values())} |")
    add(f"| Stranger best-score percentiles 50 / 95 / 99 / max | {' / '.join(f'{v:.3f}' for v in result['unenrolled_best_score_percentiles'].values())} |")
    add("")
    add("### True accept rate at fixed false-accept rate\n")
    add("| Target FAR | Threshold | TAR |\n|---|---|---|")

    for row in tar_at_far:
        if row["threshold"] is None:
            add(f"| {row['far_target']} | not reachable | n/a |")
        else:
            add(f"| {row['far_target']} | {row['threshold']:.3f} | {row['tar'] * 100:.2f}% |")

    add("")
    add("## Graphs\n")
    add("![scores](1_score_distributions.png)\n")
    add("![roc](2_roc.png)\n")
    add("![det](3_det.png)\n")
    add("![rates](4_error_rates_vs_threshold.png)\n")
    add("![heatmap](5_threshold_margin_heatmap.png)\n")
    add("## Stability across random splits\n")
    add(f"{summary['repeats_meeting_target']} of {summary['repeats']} random enrolled/stranger splits met the target. "
        f"Each split's own best threshold: median {summary['threshold_median']:.3f}, mean {summary['threshold_mean']:.3f}, "
        f"std {summary['threshold_std']:.3f}, range {summary['threshold_min']:.3f}-{summary['threshold_max']:.3f}. "
        "The recommended setting is the one with the lowest mean false-reject rate whose mean stranger-FAR and wrong-person rate stay within the target when averaged over all splits.\n")

    if len(chosen_all) > 1:
        add("![stability](6_split_stability.png)\n")

    add("| Split | Threshold | Margin | FRR | Stranger FAR | Wrong person |\n|---|---|---|---|---|---|")

    for index, run in enumerate(runs):
        c = run["chosen"]

        if c is None:
            add(f"| {index} | target not met | | | | |")
        else:
            add(f"| {index} | {c['threshold']:.3f} | {c['margin']} | {c['frr'] * 100:.2f}% | "
                f"{c['far_open'] * 100:.2f}% | {c['misid'] * 100:.2f}% |")

    add("")
    add("## Method and caveats\n")
    add("- Same decision rule as the app: a person's score is the mean of their top-2 cosine similarities to their enrolled "
        "templates; accept if the best score >= threshold and it leads the runner-up by >= margin.")
    add("- Open-set test: a fraction of people are never enrolled and must be rejected (stranger FAR); enrolled people's "
        "held-out images measure false reject and wrong-person errors.")
    add("- The setting is the lowest mean-FRR (threshold, margin) pair meeting the target when error rates are averaged over random splits; ties take the middle threshold.")
    add(f"- With {op['n_strangers']} stranger images, a rate of zero only bounds the true rate to about "
        f"{3 / max(op['n_strangers'], 1) * 100:.2f}% (95%).")
    add("- LFW photos are aligned, good quality and frontal; classroom video is harder, so real error rates will be higher. "
        "Re-run with your own images before relying on the numbers.")
    add("- Calibration is per model and per camera; it does not measure fairness across demographic groups.")

    (out_dir / "report.md").write_text("\n".join(lines) + "\n")

    return {"summary": summary}
