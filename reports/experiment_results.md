# Signed pairwise depth differences and local ordinal loss across three seeds

## Findings

At the strongest blur level, the model with the local ordinal loss (B) achieved slightly lower absolute relative error (AbsRel) than the model without it (C) on all three datasets and all three seeds. On clean images, C generally performed better. The differences were small. We did not specify an equivalence margin in advance, so the results establish neither equivalence nor a general advantage for B.

For applications that prioritize heavy blur, the evidence tentatively favors keeping the ordinal loss. Omitting it simplifies training, though the results do not establish that it can be removed without a performance cost.

On the historical set of 2,455 samples, both variants had higher AbsRel than the local AC baseline at the strongest blur level for every seed. On the development set at the strongest blur level, both variants improved AbsRel and a1 while increasing RMSE relative to the baseline.

## Experimental design

| Variant | Training objective |
|---|---|
| A | Our locally trained implementation of the original AC baseline, separate from the official AC model |
| B | The full method (components 1 and 2 plus the revised component 3), including signed pairwise differences and the local ordinal loss |
| C | The same method as B with only `0.30 × motion blur indicator × local ordinal loss` removed from the objective |

Both B and C introduce several changes relative to A. **Compare C directly with B** to isolate the effect of removing the ordinal loss.

We froze the encoder and trained only the depth prediction head. All three seeds started from the same V2 initialization and ran for 10,240 steps each. For each seed, we checked that sample order, augmentation records, motion blur flags and levels, and learning rates matched across variants at every step. We retained model weights, optimizer states, logs, cache manifests, per-image predictions, and P0/P4 scores. The per-image predictions passed strict replay checks for P0 and P4.

### Evaluation

P0 retains the project's per-image scale and shift alignment in relative inverse depth and its existing masks. Ground-truth depths above 80 m remain eligible for scoring. Predictions are capped at 80 m. The original crop had no effect. P4 serves as a sensitivity check.

We had used all three datasets in earlier experiments, so none provided a fresh blind test. Samples from the same sequence and different blur levels of the same image are correlated.

Lower AbsRel and RMSE are better. Higher a1 is better. The tables report relative changes in error as percentages. A negative value indicates an improvement over the comparison model.

## Full training on the development set

Relative change in P0 AbsRel after 10,240 steps. Image counts appear beside each subset.

| Seed | Subset and image count | B vs. A | C vs. A | C vs. B |
|---:|---|---:|---:|---:|
| 123 | Clean 161 | +1.6871% | +1.6582% | -0.0284% |
| 123 | All blur levels 805 | -0.4384% | -0.4127% | +0.0258% |
| 123 | Strongest blur 161 | -0.3618% | -0.3231% | +0.0388% |
| 124 | Clean 161 | +0.5944% | +0.5646% | -0.0296% |
| 124 | All blur levels 805 | -0.7450% | -0.7211% | +0.0241% |
| 124 | Strongest blur 161 | -0.5436% | -0.5073% | +0.0365% |
| 125 | Clean 161 | +0.1098% | +0.0793% | -0.0304% |
| 125 | All blur levels 805 | -0.9223% | -0.8968% | +0.0257% |
| 125 | Strongest blur 161 | -0.6967% | -0.6593% | +0.0377% |

## Full training on additional datasets

The `other160` set contains 160 clean images and three versions of each image at the strongest blur level (480 blurred samples). The historical set contains 491 source images at five blur levels each (2,455 samples), with no clean images. The table reports relative changes in P0 AbsRel.

| Seed | Dataset and subset | B vs. A | C vs. A | C vs. B |
|---:|---|---:|---:|---:|
| 123 | other160, Clean | +0.8081% | +0.7896% | -0.0184% |
| 123 | other160, Strongest blur | -0.5465% | -0.5161% | +0.0306% |
| 123 | Historical, All blur levels | +0.2623% | +0.2805% | +0.0181% |
| 123 | Historical, Strongest blur | +0.5475% | +0.5721% | +0.0245% |
| 124 | other160, Clean | -0.0320% | -0.0347% | -0.0027% |
| 124 | other160, Strongest blur | -0.4410% | -0.4102% | +0.0309% |
| 124 | Historical, All blur levels | -0.0693% | -0.0492% | +0.0201% |
| 124 | Historical, Strongest blur | +0.4055% | +0.4294% | +0.0238% |
| 125 | other160, Clean | -0.0864% | -0.0916% | -0.0053% |
| 125 | other160, Strongest blur | -0.5837% | -0.5564% | +0.0274% |
| 125 | Historical, All blur levels | -0.2103% | -0.1913% | +0.0190% |
| 125 | Historical, Strongest blur | +0.2577% | +0.2806% | +0.0228% |

## Continued training

We started from the main model trained for 10,240 steps with the ordinal loss. We then trained for another 2,048 steps with the loss either enabled or disabled. The comparison baseline was the original local AC model trained for 10,240 + 2,048 steps with the same seed. Both branches used the ordinal loss during the first 10,240 steps, so this experiment evaluates only the effect of removing it during continued training.

Relative to the baseline with the same training budget, continued training reduced AbsRel on clean images, across all blur levels, and at the strongest blur level. Removing the ordinal loss slightly improved clean-image results but slightly worsened results across all blur levels and at the strongest level. The original `continuation_summary.json` and interim report record the per-seed results.

## How the losses differ

The signed pairwise term compares differences between pairs of normalized student and teacher predictions. It captures both the sign and magnitude of each difference. The local ordinal term uses softplus to encourage the correct ordering of nearby pixels where the teacher predicts a discernible difference. The terms use different grids, sampling procedures, and normalization.

Across 15 training samples with motion blur, the mean cosine similarity between the two parameter gradients was approximately 0.195. The similarity was negative for 5 of 15 samples. The gradients therefore differ by more than a simple rescaling. This diagnostic does not establish statistical significance or generalization.

## Training cost

We timed synchronized forward and backward passes on one RTX 4090 using one seed, four training samples, and 20 measurements per condition.

| Blur level | Motion blur applied | With ordinal loss | Without ordinal loss | Time reduction |
|---:|---|---:|---:|---:|
| 0 | No | 81.25 ms | 80.58 ms | 0.83% |
| 1 | Yes | 84.06 ms | 79.71 ms | 5.17% |
| 3 | Yes | 84.69 ms | 80.30 ms | 5.18% |
| 5 | Yes | 85.29 ms | 80.08 ms | 6.11% |

These timings exclude optimizer updates, data loading, and evaluation. End-to-end training speed may differ. The ordinal loss applies only during training, so it leaves the inference architecture and computational cost unchanged.

## Experiment records

This repository includes the [development metrics](metrics_development.csv) and [historical metrics](metrics_historical.csv). The following paths refer to the original research workspace. Unless otherwise specified, they are relative to `project/experiments/signed_ordinal_ablation_v1/`.

- Full training results and audit files include `full_summary.json`, `full_metrics.csv`, and `full_audit.json`.
- Additional dataset results include `extra_full/summary.json` and `extra_full/all_metrics.csv`. The same directory contains per-image predictions and scores.
- Continued training records include `continuation_summary.json`, `continuation_metrics.csv`, and `continuation_audit.json`.
- Gradient diagnostics appear in `preflight.json` and `relation_vs_ordinal.json`. Timing measurements appear in `training_cost.json`.
- Experiment scripts reside in `research/signed_ordinal_ablation_v1/` in the original workspace.

We retained all models, per-image predictions, configurations, and logs in the original workspace. The experiment excluded our teammate's TokMD method.
