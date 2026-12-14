# Motion-Blur Robust Relative Depth Estimation

This course project studies how motion blur affects monocular relative depth estimation. The final model retains the original [DepthAnythingAC](https://github.com/HVision-NKU/DepthAnythingAC) spatial relation loss. It adds a local ordering constraint and changes how consistency training works under motion blur.

## Final training objective

We initialized the model from Depth Anything V2 ViT-S, froze the encoder, and trained the depth head for 10,240 steps per seed. The teacher sees a weakly augmented image. The student sees both weakly and strongly augmented views.

```text
L = [K + (1 + m*(2.3078101592624707-1))*C + R] / 3 + 0.30*m*O
```

The flag `m` is 1 when the augmentation actually applies motion blur and 0 otherwise. The fixed teacher supervises the student's weak view through distillation (`K`). The original AC spatial term (`R`) compares the teacher's pairwise distances with those of the student's strong view.

Three changes apply under motion blur.

1. **Consistency weighting.** Raise the weight on the student’s cross-view consistency loss (`C`) from 1 to approximately 2.3078.
2. **Local ordering.** Add `0.30 × O` outside the three-term average. This loss penalizes incorrect near–far ordering for local point pairs and skips near-ties in the teacher's prediction.
3. **Stop-gradient.** Treat the weak prediction as a fixed target for the entire consistency term. Without motion blur, gradients pass through both student views.

See [the implementation](losses_current.py). On two real training samples, one with motion blur and one without, the loss and parameter gradients matched the original experiment bit for bit.

## Results and limitations

Mean relative change in P0 absolute relative error (AbsRel) across seeds 123, 124 and 125, compared with our locally trained AC baseline at the same initialization and training budget. Negative values indicate lower error.

| Evaluation set | Clean | All blur levels | Strongest blur |
|---|---:|---:|---:|
| Development (161 source images) | -0.071% | -0.271% | -0.288% |
| Historical (491 source images) | Unavailable | -0.245% | -0.241% |

The gains are small. Clean-image a1 declined slightly. Both sets had been used before, so neither provided a fresh blind test. The five blur levels yield 805 development and 2,455 historical evaluations. The [experiment report](reports/experiment_results.md) compares the final objective with earlier variants, including the signed global relation model from v1.0. The [development](reports/metrics_development.csv) and [historical](reports/metrics_historical.csv) files label the baseline as `base` and the final model as `ab_direct`.

P0 uses the project's existing masks and aligns relative inverse depth to ground truth per image by scale and shift. Ground-truth depths above 80 m may contribute, predictions are capped at 80 m, and the original crop had no effect. P4 serves as a sensitivity check. These scores do not represent the official KITTI protocol.

## Inference

In a Python 3.10 environment, install PyTorch and torchvision for your hardware, then install the remaining dependencies.

```bash
pip install -r requirements.txt
```

We verified single-image inference with Python 3.10.12, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, and an RTX 4090. CPU inference is available, though we have not benchmarked it. You may see a warning if xFormers is missing.

Download a checkpoint from [Release v2.0](https://github.com/1373319493-netizen/Motion-Blur-Robust-Depth-Estimation/releases/tag/v2.0). Save it as `weights/seed_123.pth`, `weights/seed_124.pth`, or `weights/seed_125.pth` to match the training seed. You can also specify a file directly with `--weights`.

```bash
python tools/infer_image.py path/to/image.jpg --seed 123 --output outputs/example
# Alternatively, specify a checkpoint path.
python tools/infer_image.py path/to/image.jpg --weights path/to/model.pth --output outputs/example
```

The `.npy` file contains relative inverse depth and the `.png` file visualizes it. Neither gives depth in meters. The script loads the checkpoint strictly and avoids downloading a separate initialization model.

## Training from cached samples

`tools/train_from_cache.py` implements the training objective, freezes the encoder, and uses AdamW with a 10,240-step learning rate schedule. Supply your own V2 ViT-S initialization weights and the 10,240 cached COCO augmentations and frozen teacher predictions for the selected seed. The Git source tree excludes datasets, caches, and weights.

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
