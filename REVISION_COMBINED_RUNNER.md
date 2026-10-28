# Combined CVIU revision evaluation

This runner implements the numerical workflow for Reviewer 2 comments 1–5.
It does **not** train models, edit the manuscript, prove human perceptual
causality, or automatically certify that a reviewer concern is resolved.
Keep manuscript changes in `02-manuscript_anonymized.tex` after inspecting results.

## Server launch

Run from the existing repository on an **allocated GPU node**, using the same
Python environment that successfully ran `run_revision_prototypes.py`.
The launcher does not allocate a GPU or guess a scheduler partition/Conda name.

```bash
cd /home/rdas/color_transfer/Emotion-recognition-of-scene-dataset
python -m pip install -r requirements-revision.txt
bash run_revision_evaluation.sh --mode pilot \
  --output-dir outputs/revision_20260920/combined_pilot
```

Default dataset and image/training paths come directly from `config.py`.
Default checkpoints are `checkpoints/<dataset>/{base,attention,extended}/best_model.pt`.
The attention checkpoint is the fixed critic for palette building and transfer.
The runner infers the supported architecture from weights; head counts use the
repository's training defaults: attention=4, extended=8. They cannot be inferred
from weight tensor shapes. Override them only to match actual training.

The first full-quality run may download LPIPS/AlexNet and pretrained DINO weights
if absent from the server cache. It never substitutes random weights or silently
drops LPIPS. Preflight checks package availability, not downloadable weight access.

After checking the combined pilot, run the substantive protocol in a **new** folder:

```bash
bash run_revision_evaluation.sh --mode full \
  --output-dir outputs/revision_20260920/combined_full
```

If Emotion6 and D-ViSA images/checkpoints are also available, include their critic
evaluation without multiplying the primary EmoSet transfer experiment:

```bash
bash run_revision_evaluation.sh --mode full \
  --datasets emoset_new \
  --critic-datasets emoset_new emotion6 dvisa \
  --output-dir outputs/revision_20260920/combined_full_all_critics
```

These are alternatives, not instructions to run the primary full experiment twice.
Use `--preflight-only` with the intended command to check paths, split disjointness,
required images, and checkpoint hashes without running models. Repeat the command
without that flag to start. Missing requested datasets/checkpoints stop preflight;
there is no silent omission of a requested dataset or variant.

## Sample sizes and fixed parameters

| Setting | Pilot | Full default |
|---|---:|---:|
| Training images per emotion for each palette | 2 | 50 |
| Transfer/control source images per emotion | 1 | 10 |
| Critic evaluation images per emotion/model | 2 | All evaluation rows |
| Bootstrap replicates | 100 | 1,000 |

For eight-emotion EmoSet, the full default uses 400 training images, 80 evaluation
source images and all seven alternative target emotions. There are 560 source–target
pairs, NOT 560 independent images. Eight factorial methods produce 4,480 attempted
outputs; two literal nearest-neighbour baselines add 1,120 outputs. Identity rows
add 560 comparisons without additional generation. Counterfactual evaluation has
up to 80 × 2 masks × 10 controls = 1,600 rows, plus region-scoring passes.

`full` means this predefined protocol, not every dataset image for palette/transfer
evaluation. This is a reduced-sample evaluation and should be described as such.
Training uses the first N manifest rows/class (matching the corrected builder).
Evaluation source images are seeded, class-balanced samples without replacement.
The seed, indices, label order, source paths and split/checkpoint hashes are saved.
No parameter is selected using evaluation outcomes.

The common default pixel cap is 20,000 per image and 20,000 per class for BOTH
global and regional extraction. This deliberately avoids the unequal global vs
regional sampling caps in the old prototype-only runner. Do not mix its pilot
palettes or old optimised hyperparameter-sweep results into this factorial run.

## Stage definitions and outputs

```text
combined_full/
  manifest.json
  RUN_STATUS.json
  emoset_new/
    critic_evaluation/<variant>/
      predictions.npz
      metrics.csv
      class_metrics.csv
      summary.json
      calibration_confusion.png
      batches/*.npz
      COMPLETE.json
    prototypes/
      global_frequency.npz
      global_importance.npz
      regional_frequency.npz
      regional_importance.npz
      audit.json
      neutralisation_cache/*.npz
      COMPLETE.json
    factorial_quality/
      records.csv
      summary.json
      images/*.json
      examples/*_pair.png
      examples/selection.json
      COMPLETE.json
    counterfactuals/
      records.csv
      summary.json
      images/*.json
      masks/*.npz
      examples/*.png
      COMPLETE.json
```

Additional requested datasets get separate top-level directories.

### R2.5 — critic recognition

Accuracy, macro F1, class precision/recall/F1, NLL, multiclass sum Brier score,
15-bin equal-width confidence ECE, confusion counts and reliability plots.
95% percentile CIs use a class-stratified image bootstrap. No temperature fitting
or recalibration is performed on evaluation data. CIs are conditional on the
existing checkpoint and do not measure variability across training seeds.

EmoSet evaluation defaults to `emoset_test_20.csv`, beside configured training CSV.
`config.test_csv` is treated as the **validation** manifest used for checkpoint
selection. The runner never falls back to it if the true test CSV is absent.
Emotion6/D-ViSA default evaluation is honestly labelled
`validation_used_for_selection`: it cannot support a claim of unseen test accuracy.
Near-duplicate images under different paths are not detected by path-overlap checks.

### R2.4 — colour alignment

All four palette types use the corrected, frozen class colour references and
explicit nearest-centroid matching, never aggregation of arbitrary local K-means
integer labels. Reference arrays must agree across all four builds. Label-only
selection prevents decoding thousands of already-capped images. Identical critic
neutralisation scores are cached/shared across global and regional builds.

### R2.3 — factorial and extra baselines

Three factors: global/regional **palette extraction**, frequency/importance
weighting, and hard/soft assignment. Transfer segmentation, blend strength,
temperature and neighbourhood size remain fixed across the eight cells.
Frequency-only means replacing critic drops by 1 while retaining aligned frequency
and, for regional extraction, local occupancy. The importance factor affects colour
selection, sampling and final palette mass; these downstream components are not
separately isolated in this 2×2×2 experiment.

Hard and soft use the same top-three nearest positive-mass palette centres and
score `-distance_ab / 12 + log(palette_mass)`; hard uses argmax, soft normalises
exponentiated scores. This weighted hard assignment is NOT plain Euclidean NN.
Two additional baselines therefore apply literal Euclidean NN to global and
regional importance-derived palettes. Identity is also reported separately.
The default chroma blend is 0.6; intended L remains fixed.

Summary JSON includes paired main effects and interactions (signed cell sum / 4).
Numeric contrasts require all eight cell outcomes for the same source–target pair.
Per-metric valid counts are explicit. A missing supportive palette counts as an
operational and target-effect failure, rather than excluding that target.

### R2.2 — quality and examples

Full mode reports LPIPS-AlexNet, RGB SSIM, L-channel SSIM, independent pretrained
DINOv2 CLS cosine, mean delta-E76, L drift, pre-clipping out-of-gamut pixel fraction,
RGB boundary fraction and colourfulness change. Critic and quality models consume
the same clipped, quantised outputs. L can drift after clipping/quantisation even
though the intended LAB transformation preserves it.

These are complementary proxies. DINO similarity is not verified semantic
equivalence; gamut/colourfulness statistics are not validated human colour
naturalness. Target failure means no positive target-logit gain or missing palette.
A separate heuristic quality warning is >5% out-of-gamut pixels or DINO cosine
<0.90, not a validated human perceptual failure threshold.

For each target, the full regional/importance/soft method exports the median-gain,
minimum-gain and worst-fidelity examples, with exact selection records. Cases may
coincide. Qualitative outputs are explicitly selected, not presented as random
human-validated successes. Metrics/CIs are computed overall and by target, with
source images—not repeated target rows—as bootstrap units.

`--quality basic` is an explicit troubleshooting option that records LPIPS and
DINO as NOT COMPUTED. It is **not** equivalent evidence and is not the recommended
paper run. No claim of complete R2.2 coverage should be made from basic mode.

### R2.1 — counterfactual controls

On each source, regional chroma neutralisation selects the mask with the largest
true-label logit drop, even if all region drops are negative. A same-area spatial
control translates this mask, choosing the lowest overlap among 16 seeded shifts
without consulting critic scores. Wraparound can alter spatial coherence and does
not guarantee semantic matching. Degenerate spatial controls are reported failures.

Each mask receives identity, neutralisation, boundary-median chroma replacement,
biharmonic chroma inpainting, LAB hue rotations ±30°/±60°, and chroma scales 0.5/1.5.
Context controls are heuristics for plausibility, not guarantees of naturalness or
generative inpainting. The same output quality measurements are recorded.
Counterfactual summaries report logit/probability drops, sign agreement with
neutralisation and paired attributed-minus-spatial-control effects with image CIs.

Neutralisation selects the mask, so its own effect is selection-biased; it is not
an independent validation score. Sign agreement for hue/saturation is descriptive,
not a success criterion. These experiments measure **model-specific sensitivity**,
not human perceptual causality. First seeded source per emotion is exported as a
control montage; masks, shifts, area and overlap are saved.

## Resuming and changing scope

Repeat the exact launch command to resume. Predictions are saved by critic batch,
transfer/control records by source image, and prototypes by completed palette type.
An interrupted palette type is rebuilt; its completed neutralisation cache remains
reusable. Completion markers are written only after summaries/figures succeed.
A nonblocking file lock prevents two processes from writing one output directory.

The manifest rejects changed parameters, checkpoint hashes, split hashes, selected
image path/size/mtime metadata, Python source hashes and dependency versions.
It does not hash image file contents. Use a fresh directory after code/dependency
updates or parameter changes. Do not rename pilot results into a full-run folder.
`--stages` may restrict/revisit stages within an unchanged protocol; `transfers`
requires completed prototype files in the same output directory.

For nonstandard server paths/checkpoint heads, pass `--paths-json overrides.json`:

```json
{
  "emoset_new": {
    "img_root": "/actual/EmoSet-118K/image",
    "train_csv": "/actual/splits/emoset_train_60.csv",
    "validation_csv": "/actual/splits/emoset_val_20.csv",
    "eval_csv": "/actual/splits/emoset_test_20.csv",
    "eval_role": "held_out_test",
    "checkpoints": {
      "attention": {"path": "/actual/checkpoints/best_model.pt", "heads": 4}
    }
  }
}
```

An `eval_csv` override requires an explicit role. A user-supplied held-out label is
not proof of training history; verify that history independently. Train/evaluation
and held-out/selection path overlaps are always rejected.

## Local verification

```bash
python -m unittest emotion_pipeline.tests.test_revision_evaluation \
  emotion_pipeline.tests.test_revision_config \
  emotion_pipeline.tests.test_revision_prototype_builders -v
python -m pytest emotion_pipeline/tests/test_aligned_frequency.py -q
```

Synthetic tests validate software, not scientific effectiveness. Full GPU runtime
and real LPIPS weight loading must be established by the server pilot.

Implementation references: [LPIPS](https://github.com/richzhang/PerceptualSimilarity),
[DINOv2](https://github.com/facebookresearch/dinov2),
[scikit-image SSIM](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity),
[biharmonic inpainting](https://scikit-image.org/docs/stable/api/skimage.restoration.html#skimage.restoration.inpaint_biharmonic).
