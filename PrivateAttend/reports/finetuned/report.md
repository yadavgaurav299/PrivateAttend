# Recognition threshold calibration report

*Dataset:* **Indian face dataset (held-out identities)**  |  *Generated:* 2026-12-18T08:12:25  |  *Model:* InsightFace buffalo_s

## Result

| Setting | Value |
|---|---|
| `recognition_threshold` | **0.550** |
| `ambiguous_margin` | **0.1** |
| Target (stranger-accept and wrong-person rate) | <= 0.001 |

## Dataset

| | |
|---|---|
| Images attempted | 12196 |
| Faces detected | 11544 (94.7%) |
| People used (>= 5 + 3 usable images) | 62 |
| Enrolled / held-out strangers | 50 / 12 |
| Template size | 5 images per enrolled person |
| Genuine queries / stranger queries | 2038 / 607 |

![dataset](7_dataset_images_per_person.png)

## Operating point (threshold 0.550, margin 0.1)

Averaged over 10 random enrolled/stranger splits (mean +/- std; splits reuse the same images, so treat as a stability check, not independent trials):

| Metric | Mean +/- std over splits | Worst split |
|---|---|---|
| True accept (right person) | 31.74% +/- 2.57 | |
| False reject | 68.19% +/- 2.54 | |
| False accept (stranger) | 0.093% +/- 0.278 | 0.928% |
| Wrong person accepted | 0.077% +/- 0.065 | 0.189% |

Split 0 in detail, with 95% Wilson confidence intervals:

| Metric | Value (95% CI) | Events |
|---|---|---|
| True accept (right person) | 33.37% (31.35-35.44) | |
| False reject (enrolled person not recognised) | 66.54% (64.46-68.55) | |
| False accept (stranger let in) | 0.00% (0.00-0.63) | 0 of 607 |
| Wrong person accepted | 0.10% (0.03-0.36) | 2 of 2038 |

## Summary statistics

| Statistic | Value |
|---|---|
| Equal error rate (margin 0) | 11.93% at threshold 0.296 |
| AUC (open-set TAR vs FAR) | 0.8718 |
| Closed-set rank-1 accuracy (no threshold) | 90.14% |
| Same-person score percentiles 1 / 5 / 50 | 0.103 / 0.198 / 0.474 |
| Stranger best-score percentiles 50 / 95 / 99 / max | 0.238 / 0.331 / 0.390 / 0.446 |

### True accept rate at fixed false-accept rate

| Target FAR | Threshold | TAR |
|---|---|---|
| 0.1 | 0.000 | 74.83% |
| 0.01 | 0.386 | 67.81% |
| 0.001 | 0.447 | 56.53% |

## Graphs

![scores](1_score_distributions.png)

![roc](2_roc.png)

![det](3_det.png)

![rates](4_error_rates_vs_threshold.png)

![heatmap](5_threshold_margin_heatmap.png)

## Stability across random splits

10 of 10 random enrolled/stranger splits met the target. Each split's own best threshold: median 0.530, mean 0.540, std 0.050, range 0.460-0.630. The recommended setting is the one with the lowest mean false-reject rate whose mean stranger-FAR and wrong-person rate stay within the target when averaged over all splits.

![stability](6_split_stability.png)

| Split | Threshold | Margin | FRR | Stranger FAR | Wrong person |
|---|---|---|---|---|---|
| 0 | 0.515 | 0.1 | 59.91% | 0.00% | 0.10% |
| 1 | 0.530 | 0.0 | 57.44% | 0.00% | 0.10% |
| 2 | 0.600 | 0.0 | 80.86% | 0.00% | 0.05% |
| 3 | 0.630 | 0.0 | 85.42% | 0.00% | 0.00% |
| 4 | 0.460 | 0.1 | 48.93% | 0.00% | 0.10% |
| 5 | 0.505 | 0.1 | 59.34% | 0.00% | 0.09% |
| 6 | 0.530 | 0.1 | 63.09% | 0.00% | 0.10% |
| 7 | 0.490 | 0.1 | 54.91% | 0.00% | 0.10% |
| 8 | 0.590 | 0.0 | 75.72% | 0.00% | 0.09% |
| 9 | 0.550 | 0.1 | 71.15% | 0.00% | 0.10% |

## Method and caveats

- Same decision rule as the app: a person's score is the mean of their top-2 cosine similarities to their enrolled templates; accept if the best score >= threshold and it leads the runner-up by >= margin.
- Open-set test: a fraction of people are never enrolled and must be rejected (stranger FAR); enrolled people's held-out images measure false reject and wrong-person errors.
- The setting is the lowest mean-FRR (threshold, margin) pair meeting the target when error rates are averaged over random splits; ties take the middle threshold.
- With 607 stranger images, a rate of zero only bounds the true rate to about 0.49% (95%).
- LFW photos are aligned, good quality and frontal; classroom video is harder, so real error rates will be higher. Re-run with your own images before relying on the numbers.
- Calibration is per model and per camera; it does not measure fairness across demographic groups.
