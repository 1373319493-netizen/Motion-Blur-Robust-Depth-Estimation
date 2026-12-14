# Training objectives under motion blur

## Matched comparisons

All runs started from the same Depth Anything V2 ViT-S weights and trained for 10,240 steps per seed. We matched the training pool, seeds (123, 124, 125), sample order within each seed, teacher, frozen encoder, AdamW optimizer for the prediction head, and P0 evaluation protocol. The reference is our locally trained AC baseline.

Each percentage is the arithmetic mean of three seed-specific relative changes in AbsRel. Negative values indicate lower error. The three seeds share a training pool. We had previously used both evaluation sets.

## Variant key

- **A** raises the consistency weight to 2.3078 when motion blur occurs.
- **B** adds 0.30 times the local ordinal loss under motion blur.
- **C** stops gradients through the weak view for the full consistency term under motion blur. This also works without A.
- **C-old** stops the weak-view gradient only for the extra consistency term from A and matches gradient norms at each step under blur.
- **D** replaces the original AC spatial term with a signed global relation loss weighted by 4.1974. All other models retain the original spatial term.

The final model uses **A + B + C**. The previous release used A + C + D. A dash indicates an unavailable matched comparison. We did not evaluate clean images on the historical set.

| Model | Development clean (161) | Development blurred (805) | Development level 5 (161) | Historical blurred (2,455) | Historical level 5 (491) |
|---|---:|---:|---:|---:|---:|
|Local AC|0|0|0|0|0|
|A|+0.3137%|-0.1341%|-0.2180%|—|—|
|B|-0.0069%|-0.0865%|-0.1147%|—|—|
|A + B|+0.3073%|-0.2172%|-0.3264%|-0.1481%|-0.2278%|
|A + C-old|+0.1152%|-0.1899%|-0.2203%|—|—|
|A + B + C-old|+0.1067%|-0.2710%|-0.3255%|-0.2193%|-0.2565%|
|C|-0.1451%|-0.0228%|+0.0132%|—|—|
|A + C|-0.0620%|-0.1894%|-0.1824%|-0.1759%|-0.1711%|
|B + C|-0.1523%|-0.1094%|-0.1023%|-0.1101%|-0.0837%|
|A + B + C|-0.0711%|-0.2708%|-0.2878%|-0.2450%|-0.2412%|
|A + B + C + D|+0.7971%|-0.7019%|-0.5340%|-0.0058%|+0.4036%|
|A + C + D|+0.7674%|-0.6769%|-0.4966%|+0.0133%|+0.4274%|
|A + C-old + D|+0.9779%|-0.6413%|-0.4987%|—|—|

The development set covers 161 source images from 7 driving sequences. The historical set covers 491 from 21 sequences. Blur levels of the same image are correlated, so treating them as independent observations would overstate the evidence.

## Mean scores across seeds

Lower AbsRel and RMSE are better. Higher a1 is better.

| Subset | Model | AbsRel | RMSE | a1 |
|---|---|---:|---:|---:|
|Development clean|Local AC|0.085571|3.730068|0.935603|
|Development clean|A + B + C|0.085510|3.721666|0.935591|
|Development clean|B + C|0.085441|3.726062|0.935766|
|Development clean|A + B + C-old|0.085662|3.722587|0.935400|
|Development level 5|Local AC|0.180588|7.023370|0.719124|
|Development level 5|A + B + C|0.180069|7.007268|0.719968|
|Development level 5|B + C|0.180404|7.019703|0.719375|
|Development level 5|A + B + C-old|0.180001|7.004010|0.720125|
|Historical level 5|Local AC|0.159187|6.089838|0.767731|
|Historical level 5|A + B + C|0.158803|6.081883|0.768149|
|Historical level 5|B + C|0.159054|6.088525|0.767882|
|Historical level 5|A + B + C-old|0.158779|6.080105|0.768183|

## Original experiment records

The original workspace stored the following records under `project/experiments/`.

- Development results in `classroom_strength_direct_v1/metrics_all_seeds.csv`
- Historical results with the original spatial term in `fixed_complete_two_sets_v1/raw_metrics.csv`
- Signed variants with and without local ordering in `signed_ordinal_ablation_v1/full_summary.json` and `signed_ordinal_ablation_v1/extra_full/summary.json`
- Signed variant with the earlier gradient rule in `signed_old3_from_v2_v1/summary.json`

The original experiment directories also contain formulas, checksums and per-image records. This comparison covers matched full runs only. Experiments with Restormer, a four-view teacher, weight tuning, parameter averaging or 2,048 additional steps used different settings or budgets. The table cannot establish the performance of untested combinations.
