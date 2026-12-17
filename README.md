# Learning Emotion Palettes by Intervention

Code for the paper:

> R. Das, M. Scanlon, and S. Dev. **Learning emotion palettes by intervention: Global and spatially grounded color prototypes for emotion-driven image recoloring.** *Computer Vision and Image Understanding*, 2026, 105028. https://doi.org/10.1016/j.cviu.2026.105028

The repository trains scene-emotion classifiers on a DINOv2 backbone, uses a trained classifier as an **emotion critic** to measure how chroma interventions change its emotion score, distills these importance signals into **global and regional emotion palette prototypes** in CIELAB space, and applies the prototypes for **palette-based, emotion-directed recoloring**.

The measured importance is a property of the trained critic. It is not a claim about human emotional response.

## Contents

| Path | Purpose |
|---|---|
| `emotion_pipeline/run_train_shared.py` | Train the emotion critics (Base, Extended, Attention variants) |
| `emotion_pipeline/run_color_importance.py` | Global (K-means) and region-aware (superpixel) chroma-ablation analysis for a single image |
| `emotion_pipeline/palette_transfer/` | Class-level color alignment, global and regional prototype builders, and palette transfer |
| `emotion_pipeline/run_revision_evaluation.py` | **Evaluation used in the paper**: critic recognition and calibration, palette construction, factorial transfer comparison, and counterfactual controls |
| `emotion_pipeline/models/`, `training/`, `eval/` | Model definitions, trainers, metrics, and interventions |
| `emotion_pipeline/xai/`, `demo_xai.py` | Additional attribution visualizations (not part of the paper's results) |
| `emotion_pipeline/tests/` | Unit tests |

`emotion_pipeline` is a Python package, so entry points are run in module mode from the repository root, for example `python -m emotion_pipeline.run_train_shared`.

## Installation

Use Python 3.10 or later with a CUDA-enabled PyTorch installation matching your GPU (see [pytorch.org](https://pytorch.org)). Then install the remaining dependencies:

```bash
pip install numpy scipy pandas scikit-learn scikit-image pillow matplotlib seaborn tqdm captum grad-cam pytest
pip install -r requirements-revision.txt
```

DINOv2 weights are loaded through `torch.hub` (`facebookresearch/dinov2`), and the LPIPS and DINO fidelity models are downloaded on first use.

## Datasets

The image datasets are third-party resources and are **not redistributed** in this repository. Obtain them from their original authors:

- **EmoSet**: J. Yang et al., "EmoSet: A large-scale visual emotion dataset with rich attributes", ICCV 2023.
- **Emotion6**: K.-C. Peng et al., "A mixed bag of emotions: Model, predict, and transfer emotion distributions", CVPR 2015.
- **D-ViSA**: S. Kim et al., "D-ViSA: A dataset for detecting visual sentiment from art images", ICCV Workshops 2023.

Each dataset is described by an image root folder and CSV files that list image paths relative to that folder. Set these paths for your machine in `get_paths()` in `emotion_pipeline/config.py`, or pass a per-dataset JSON file to the evaluation runner with `--paths-json`. The helper scripts `split_emoset.py`, `split_emotion6_ori.py`, and `split_dvisa.py` create stratified CSV splits.

Dataset keys used in the code: `emoset_new` (EmoSet-CT), `emotion6` (Emotion6-CT), and `dvisa` (D-ViSA).

## Reproducing the paper

### 1. Train the critics

In `emotion_pipeline/config.py`, set `DATASET_NAME` (`emoset_new`, `emotion6`, or `dvisa`) and `TRAIN_VARIANT` (`base`, `extended`, or `attention`), then run:

```bash
python -m emotion_pipeline.run_train_shared
```

Weights are written to `checkpoints/<dataset>/<variant>/best_model.pt`. The weights with the best validation performance are used for all evaluations. The Attention critic trained on EmoSet-CT is the critic used for palette construction and transfer.

Note that the CSV configured as `test_csv` is used for validation and model selection during training. For EmoSet-CT, a separate held-out test split is used for the reported results; for Emotion6-CT and D-ViSA, the reported results are selection-validation results, as stated in the paper.

### 2. Run the evaluation

Run on a GPU node from the repository root. First check paths, splits, and checkpoints without running any model:

```bash
bash run_revision_evaluation.sh --mode full \
  --datasets emoset_new \
  --critic-datasets emoset_new emotion6 dvisa \
  --output-dir outputs/paper_evaluation \
  --preflight-only
```

Then repeat the same command without `--preflight-only` to start the evaluation. This runs, with seed 42 by default:

- recognition and calibration for all nine critics (three variants on each of three datasets), with 95% class-stratified bootstrap confidence intervals;
- global and regional, frequency-only and importance-derived palette construction from the first 50 training images per class;
- the 2 × 2 × 2 factorial transfer comparison and the nearest-neighbor controls on 80 EmoSet-CT test images, each recolored toward the seven other emotions (560 source–target pairs per method);
- the counterfactual chroma controls.

A quick pilot run is available with `--mode pilot`. Detailed stage definitions, sample sizes, and output files are documented in `REVISION_COMBINED_RUNNER.md`.

### 3. Single-image analysis and recoloring (optional)

Color-importance analysis for one image:

```bash
python -m emotion_pipeline.run_color_importance --image path/to/image.jpg
```

Build prototype palettes and recolor an image toward every target emotion:

```bash
python -m emotion_pipeline.run_palette_transfer build \
    --dataset emoset_new --split train \
    --output outputs/emoset_new/palette_prototypes/prototypes_global.npz

python -m emotion_pipeline.run_palette_transfer transfer \
    --prototype outputs/emoset_new/palette_prototypes/prototypes_global.npz \
    --image path/to/image.jpg
```

## Tests

```bash
python -m pytest emotion_pipeline/tests
```

## Citation

If you use this code, please cite:

```bibtex
@article{das2026learning,
  title   = {Learning emotion palettes by intervention: Global and spatially grounded color prototypes for emotion-driven image recoloring},
  author  = {Das, Riju and Scanlon, Mark and Dev, Soumyabrata},
  journal = {Computer Vision and Image Understanding},
  pages   = {105028},
  year    = {2026},
  doi     = {10.1016/j.cviu.2026.105028}
}
```

## Acknowledgments

This research was conducted with the financial support of Science Foundation Ireland under Grant Agreement No. 13/RC/2106\_P2 at the ADAPT SFI Research Centre at University College Dublin.
