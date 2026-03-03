# Emotion-recognition-of-scene-dataset

This repo trains **scene emotion recognition** models and provides analysis tools to study **how color and semantics contribute** to perceived emotion in images.

Core ideas implemented in code:
- **Emotion classification** (always) and optionally **Valence/Arousal (VA) regression** (multitask datasets).
- DINOv2-based backbones with multiple training variants:
	- **base**: simple head on top of DINOv2 features
	- **extended**: two-phase training + regularization options
	- **attention**: attention pooling variants (multi-query / hierarchical / emotion-aware)
- Utilities to analyze model behavior:
	- **XAI** (Integrated Gradients, Grad-CAM, SHAP-superpixels, attention rollout)
	- **Color interventions** and **palette-transfer** (prototype palettes per emotion)
	- **Palette/color importance** via ablation-style scoring

## Repo layout 

Most logic lives in `emotion_pipeline/`.

### Training entrypoint
- `emotion_pipeline/run_train_shared.py`
	- Unified training script for all datasets/variants.
	- Uses `emotion_pipeline/config.py` to pick:
		- `DATASET_NAME`: `emotion6`, `emotion_ori`, `dvisa`, `emoset_new`
		- `TRAIN_VARIANT`: `base`, `extended`, `attention`
		- `TASK_MODE`: `auto|multitask|emotion_only`
	- **Important behavior**: the configured `paths.test_csv` is used as the **validation set during training** (for early stopping / best checkpoint selection). If you want a truly held-out test set, keep a separate CSV and evaluate after training (see below).

### Configuration
- `emotion_pipeline/config.py`
	- Dataset paths (`img_root`, `train_csv`, `test_csv`) via `get_paths()`
	- Default hyperparameters via `TrainConfig`
	- Checkpoint + output roots:
		- `checkpoints/<DATASET_NAME>/<run_name>/...`
		- `outputs/<DATASET_NAME>/<category>/...`
- `emotion_pipeline/extended_config.py`
	- Adds probe-phase hyperparams, label smoothing, and attention-model selection knobs.
- `emotion_pipeline/attention_config.py`
	- Attention pooling model selection + attention-specific training knobs.

### Models
- `emotion_pipeline/models/dinov2_multitask.py`
	- Baseline DINOv2 model with:
		- `emotion_head` (classification)
		- `va_head` (regression)
- `emotion_pipeline/models/dinov2_multitask_extended.py`
	- Factory `create_model(...)` for:
		- `baseline` (no attention pooling)
		- `multi_query` (multi-query cross-attention pooling)
		- `hierarchical` (hierarchical pooling)
		- `emotion_aware` (emotion-aware spatial attention)

### Datasets
Dataset registration is in `emotion_pipeline/dataset_registry.py`.

- `emotion_pipeline/data/emoset_new.py` (`EmoSetNewDataset`)
	- Emotion-only dataset (VA targets are zeros to keep tensor shapes consistent).
	- Expects CSV columns at minimum: `image_path`, `emotion`.
- `emotion_pipeline/data/emotion6.py` (`Emotion6Dataset`) and `emotion_pipeline/data/dvisa.py` (`DVisaDataset`)
	- Multitask datasets (emotion + VA).

### Trainers and metrics
- `emotion_pipeline/training/emotion_trainer.py` (`EmotionTrainer`)
	- Emotion-only training loop.
	- Best checkpoint is selected by **validation macro-F1**.
- `emotion_pipeline/training/multitask_trainer.py` (`MultiTaskTrainer`)
	- Multitask training loop (emotion + VA).
	- Best score is a combined objective (emotion F1 with VA penalty).
- `emotion_pipeline/eval/metrics.py`
	- `accuracy`, `macro_f1`, `rmse_va`.


### Palette transfer & prototypes
- `emotion_pipeline/run_palette_transfer.py`
    - `build`: builds per-emotion prototype palettes (global or regional) from a dataset split.
    - `transfer`: recolors a target image towards all target emotions’ prototype palettes, saving a multi-emotion preview grid (composite only).
    - Output directory is set automatically based on prototype type (global/regional).
- All palette transfer and preview logic is unified in `emotion_pipeline/palette_transfer/importance_transfer.py`.
- `emotion_pipeline/palette_transfer/prototype_palette.py` is legacy and not used for transfer/preview.
- Visualization: `emotion_pipeline/visualize_prototypes.py` provides scripts to visualize and compare palette features (colorfulness, chroma, brightness, etc.) for journal-quality figures.

### XAI (explainability)
- `emotion_pipeline/demo_xai.py`
	- Loads a trained checkpoint and generates multiple attribution visualizations.
- `emotion_pipeline/xai/`
	- Explainers: integrated gradients, grad-cam variants, SHAP-superpixels, attention rollout, etc.

### Color analysis utilities
- `emotion_pipeline/run_color_eval.py`
	- Evaluates a checkpoint under color interventions (grayscale, hue shift, saturation change, …).
- `emotion_pipeline/color_importance.py`
	- Palette extraction + ablation scoring to estimate which palette regions/colors most affect a model score.
- `emotion_pipeline/eval/palette_ablation_experiments.py`
	- End-to-end experiment runner for paper results:
		- quantitative ablations (importance-weighted vs uniform, parameter sweeps, baseline comparisons)
		- qualitative exports (source→target recoloring, global vs regional, success/failure case panels)
		- CSV/JSON summaries for direct table reporting.

### Dataset splitting helpers
- `emotion_pipeline/split_emoset.py`
	- Stratified 3-way split (train/val/test) for EmoSet-style CSVs.
- `emotion_pipeline/split_dvisa.py`
	- Stratified train/test split for D-ViSA CSVs.
- `emotion_pipeline/split_emotion6_ori.py`
	- Stratified split for the original Emotion6 ground truth.

## Datasets supported

You select datasets by setting `DATASET_NAME` in `emotion_pipeline/config.py`.

- `emotion6`: processed Emotion6 split CSVs (multitask)
- `emotion_ori`: original Emotion6 dataset folder/CSV (multitask)
- `dvisa`: D-ViSA (multitask)
- `emoset_new`: EmoSet (emotion-only)

Each dataset uses:
- an `img_root` folder containing images
- one or more CSVs referencing images relative to `img_root`

## How to run

### 1) Train

Edit `emotion_pipeline/config.py` and set:
- `DATASET_NAME`
- `TRAIN_VARIANT` (`base|extended|attention`)
- (optional) `TASK_MODE` (`auto` is usually fine)

Then run:

```bash
python -m emotion_pipeline.run_train_shared
```

Outputs:
- Checkpoints:
	- `checkpoints/<dataset>/<variant>/best_model.pt`
	- `checkpoints/<dataset>/<variant>/final_model.pt`
- Training curves/state (pickled) saved alongside checkpoints.

### 2) Evaluate on a true test CSV (especially for EmoSet)

Training uses `paths.test_csv` as validation during training.
If you have a separate held-out test split (e.g. `emoset_test_20.csv`), evaluate it after training:

```bash
python -m emotion_pipeline.run_emotion_eval \
	--csv /home/rdas/color_transfer/emoset_new/emoset_test_20.csv \
	--variant attention \
	--which best
```

This prints `loss`, `acc`, and `macro-F1`.


### 3) Build palette prototypes + run palette transfer

Build prototypes:

```bash
python -m emotion_pipeline.run_palette_transfer build \
    --dataset emoset_new \
    --split train \
    --output outputs/emoset_new/palette_prototypes/prototypes_global.npz
```

Transfer palettes and generate a multi-emotion preview:

```bash
python -m emotion_pipeline.run_palette_transfer transfer \
    --prototype outputs/emoset_new/palette_prototypes/prototypes_global.npz \
    --image amusement/amusement_06284.jpg
```

This will save a composite preview grid for all target emotions in an output directory automatically named by prototype type (e.g., `outputs/emoset_new/palette_transfer/transfer_global`).

#### Visualize and compare palette features

To visualize palette colorfulness, chroma, brightness, and other features for each emotion (for journal figures):

```bash
python emotion_pipeline/visualize_prototypes.py
```
This will save bar plots and radar plots comparing palette features across emotions.

### 4) Run XAI (attribution visualizations)

```bash
python -m emotion_pipeline.demo_xai
```

This writes PNGs under `outputs/<dataset>/attention/xai/`.

### 5) Color intervention evaluation (multitask)

```bash
python -m emotion_pipeline.run_color_eval
```

### 6) Palette ablation studies + qualitative result export (for paper)

Run all experiments (weighting ablation, parameter sweep, baselines, and qualitative panels):

```bash
python -m emotion_pipeline.eval.palette_ablation_experiments \
	--mode all \
	--dataset emoset_new \
	--split test \
	--n_images 80
```

Run individual blocks:

```bash
# Importance weighting vs uniform weighting
python -m emotion_pipeline.eval.palette_ablation_experiments --mode weighting --dataset emoset_new --split test --n_images 80

# Parameter ablation: ab_strength × chroma_scale
python -m emotion_pipeline.eval.palette_ablation_experiments \
	--mode params \
	--dataset emoset_new \
	--split test \
	--ab_strengths 0.4,0.6,0.8 \
	--chroma_scales 0.8,1.0,1.2 \
	--n_images 80

# Baseline comparisons
python -m emotion_pipeline.eval.palette_ablation_experiments --mode baselines --dataset emoset_new --split test --n_images 80

# Qualitative success/failure panels (global vs regional)
python -m emotion_pipeline.eval.palette_ablation_experiments --mode qualitative --dataset emoset_new --split test --n_images 80
```

Default output directory:

- `outputs/<dataset>/palette_ablation/`
	- `ablation_weighting.*` (records + summary tables)
	- `ablation_parameters.*` (records + summary tables)
	- `ablation_baselines.*` (records + summary tables)
	- `qualitative/` (panel images + manifest CSV/JSON)

Notes:
- If needed, override paths with `--checkpoint`, `--global_proto`, and `--regional_proto`.
- The script evaluates target-emotion logit shift (`delta_logit`) and target top-1 hit rate per method.

## Notes / assumptions

- Models use `torch.hub.load("facebookresearch/dinov2", ...)` to load DINOv2. The first run typically downloads weights.
- GPU is used automatically when available (`device = "cuda" if torch.cuda.is_available() else "cpu"`).
- EmoSet is emotion-only in this codebase: VA targets are set to zeros by the dataset loader.

## Testing

There are lightweight tests at the repo root:
- `test_attention_models.py`
- `test_attention_pooling.py`

