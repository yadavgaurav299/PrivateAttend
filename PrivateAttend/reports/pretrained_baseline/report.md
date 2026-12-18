# Recognition threshold calibration report

*Dataset:* **Indian face dataset (held-out identities, pretrained model)**  |  *Generated:* 2026-12-18T08:12:25  |  *Model:* InsightFace buffalo_s

## Result

| Setting | Value |
|---|---|
| `recognition_threshold` | **0.545** |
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

## Operating point (threshold 0.545, margin 0.1)

Averaged over 10 random enrolled/stranger splits (mean +/- std; splits reuse the same images, so treat as a stability check, not independent trials):

| Metric | Mean +/- std over splits | Worst split |
|---|---|---|
| True accept (right person) | 28.56% +/- 2.63 | |
| False reject | 71.37% +/- 2.60 | |
| False accept (stranger) | 0.093% +/- 0.278 | 0.928% |
| Wrong person accepted | 0.072% +/- 0.071 | 0.190% |

Split 0 in detail, with 95% Wilson confidence intervals:

| Metric | Value (95% CI) | Events |
|---|---|---|
| True accept (right person) | 30.42% (28.46-32.45) | |
| False reject (enrolled person not recognised) | 69.48% (67.45-71.44) | |
| False accept (stranger let in) | 0.00% (0.00-0.63) | 0 of 607 |
| Wrong person accepted | 0.10% (0.03-0.36) | 2 of 2038 |

## Summary statistics

| Statistic | Value |
|---|---|
| Equal error rate (margin 0) | 12.18% at threshold 0.280 |
| AUC (open-set TAR vs FAR) | 0.8686 |
| Closed-set rank-1 accuracy (no threshold) | 89.50% |
| Same-person score percentiles 1 / 5 / 50 | 0.093 / 0.182 / 0.456 |
| Stranger best-score percentiles 50 / 95 / 99 / max | 0.219 / 0.306 / 0.356 / 0.416 |

### True accept rate at fixed false-accept rate

| Target FAR | Threshold | TAR |
|---|---|---|
| 0.1 | 0.000 | 73.80% |
| 0.01 | 0.352 | 69.63% |
| 0.001 | 0.416 | 59.37% |

## Graphs

![scores](1_score_distributions.png)

![roc](2_roc.png)

![det](3_det.png)

![rates](4_error_rates_vs_threshold.png)

![heatmap](5_threshold_margin_heatmap.png)

## Stability across random splits

10 of 10 random enrolled/stranger splits met the target. Each split's own best threshold: median 0.510, mean 0.516, std 0.057, range 0.410-0.625. The recommended setting is the one with the lowest mean false-reject rate whose mean stranger-FAR and wrong-person rate stay within the target when averaged over all splits.

![stability](6_split_stability.png)

| Split | Threshold | Margin | FRR | Stranger FAR | Wrong person |
|---|---|---|---|---|---|
| 0 | 0.505 | 0.1 | 61.92% | 0.00% | 0.10% |
| 1 | 0.515 | 0.0 | 59.20% | 0.00% | 0.10% |
| 2 | 0.520 | 0.1 | 68.76% | 0.00% | 0.10% |
| 3 | 0.625 | 0.0 | 87.70% | 0.00% | 0.00% |
| 4 | 0.410 | 0.1 | 43.18% | 0.00% | 0.10% |
| 5 | 0.525 | 0.1 | 67.54% | 0.00% | 0.09% |
| 6 | 0.500 | 0.1 | 60.50% | 0.00% | 0.10% |
| 7 | 0.465 | 0.1 | 53.34% | 0.00% | 0.10% |
| 8 | 0.595 | 0.0 | 80.44% | 0.00% | 0.05% |
| 9 | 0.500 | 0.1 | 63.44% | 0.00% | 0.10% |

## Method and caveats

- Same decision rule as the app: a person's score is the mean of their top-2 cosine similarities to their enrolled templates; accept if the best score >= threshold and it leads the runner-up by >= margin.
- Open-set test: a fraction of people are never enrolled and must be rejected (stranger FAR); enrolled people's held-out images measure false reject and wrong-person errors.
- The setting is the lowest mean-FRR (threshold, margin) pair meeting the target when error rates are averaged over random splits; ties take the middle threshold.
- With 607 stranger images, a rate of zero only bounds the true rate to about 0.49% (95%).
- LFW photos are aligned, good quality and frontal; classroom video is harder, so real error rates will be higher. Re-run with your own images before relying on the numbers.
- Calibration is per model and per camera; it does not measure fairness across demographic groups.
