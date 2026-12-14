# Motion-Blur Robust Relative Depth Estimation

This course research project investigates whether consistency under motion blur and signed pairwise depth constraints improve relative depth estimation. It builds on [DepthAnythingAC](https://github.com/HVision-NKU/DepthAnythingAC) and its dependencies. The code implements our final training objective (variant C in the [ablation study](reports/experiment_results.md)).

## Method

We initialized the model from Depth Anything V2 ViT-S, froze the encoder, and trained the depth prediction head for 10,240 steps per seed. The teacher receives a weakly augmented image. The student receives both weakly and strongly augmented views of the same image.

```text
L = [K + (1 + m*(2.3078101592624707-1))*C + 4.197366412464901*D] / 3
```

- `K` trains the student on the weak view using predictions from the fixed teacher.
- `C` encourages the student's predictions to agree across the two views. Only when motion blur is actually applied (`m=1`) do we increase the weight of this term and stop gradients through its weak-view branch for the entire term.
- `D` compares signed differences between pairs of pixels in the teacher's and student's normalized relative inverse depth maps. It replaces the original spatial relation term. The final objective omits the local ordinal loss.

[`losses_current.py`](losses_current.py) computes `D` using a variance identity for pairwise errors to avoid constructing the full pairwise matrix. These differences do not measure physical 3D distances. On real training samples with and without motion blur, the loss and parameter gradients matched the original experiment code bit for bit.

## Results and limitations

The table shows the mean relative change in P0 absolute relative error (AbsRel) across three independent seeds. The baseline is our local implementation of the original AC model with the same initialization and training budget. Negative values indicate lower error.

| Development subset | Relative change in AbsRel |
|---|---:|
| Clean images | +0.767% |
| All blur levels | -0.677% |
| Strongest blur | -0.497% |

On a previously used evaluation set of 2,455 samples, all three seeds performed worse than the baseline at the strongest blur level. The results do not establish consistent gains across datasets. We had used all evaluation sets previously. On the development set, RMSE also failed to improve at the strongest blur level.

P0 follows the existing `existing_repo_mask_and_alignment` protocol. It aligns scale and shift in relative inverse depth per image and retains the original masking logic. Ground-truth depths above 80 m can contribute to the score, while predictions are capped at 80 m. The original crop had no effect. We used P4 only as a sensitivity check. It is not the paper's official protocol.

See the [experimental results](reports/experiment_results.md), [development metrics](reports/metrics_development.csv), and [historical metrics](reports/metrics_historical.csv).

## Inference

In a Python 3.10 environment, install PyTorch and torchvision for your hardware, then install the remaining dependencies.

```bash
pip install -r requirements.txt
```

We verified single-image inference with Python 3.10.12, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, and an RTX 4090. CPU inference is available, though we have not benchmarked it. You may see a warning if xFormers is missing.

Download a checkpoint from [Release v1.0](https://github.com/1373319493-netizen/Motion-Blur-Robust-Depth-Estimation/releases/tag/v1.0). Save it as `weights/seed_123.pth`, `weights/seed_124.pth`, or `weights/seed_125.pth` to match the training seed. You can also specify a file directly with `--weights`.

```bash
python tools/infer_image.py path/to/image.jpg --seed 123 --output outputs/example
# Alternatively, specify a checkpoint path.
python tools/infer_image.py path/to/image.jpg --weights path/to/model.pth --output outputs/example
```

The `.npy` file contains relative inverse depth and the `.png` file visualizes it. Neither gives depth in meters. The script loads the checkpoint strictly and avoids downloading a separate initialization model.

## Training from cached samples

`tools/train_from_cache.py` implements the training objective, freezes the encoder, and uses AdamW with a 10,240-step learning rate schedule. Supply your own V2 ViT-S initialization weights and the original cached augmentations and teacher predictions for the selected seed. The Git source tree excludes datasets, caches, and weights.

```bash
python tools/train_from_cache.py --initial /path/to/depth_anything_v2_vits.pth \
  --cache-dir /path/to/seed_123/cache --seed 123 --output outputs/seed123
```

The `configs/train_seed*.json` manifests record sample order, motion blur labels, and cache hashes. We removed absolute server paths. The script verifies each file's SHA-256 hash, logs progress every 100 steps, and saves intermediate checkpoints. Use `--max-updates 1` for a single update under the full 10,240-step schedule. The script does not support resuming from a checkpoint.

On the original server, the first training step with the original cache reproduced the original loss. **We have not rerun the full training schedule with this script.** Results may vary across hardware and software environments.

## Checkpoint distribution

The `.gitignore` file excludes weights by default. Keep checkpoints out of Git, including when uploading through the web interface. Before redistributing weights, verify the applicable permissions and licenses. Use GitHub Releases or separate storage for large files. The release checksums are in [weights_sha256.txt](weights_sha256.txt).

## Attribution and licensing

This project includes code derived from [DepthAnythingAC](https://github.com/HVision-NKU/DepthAnythingAC) at reference revision `f1209ed2e103344b346aef69a7e30c5e602e1ccd` and third-party code from DINOv2. The upstream README specifies **CC BY-NC 4.0 (noncommercial use only)**. Each third-party component retains its own copyright and license terms. Preserve attribution and check the individual files and [third-party notices](THIRD_PARTY.md).

This repository does not relicense upstream code under MIT or another more permissive license. It grants no automatic right to redistribute datasets or model weights.
