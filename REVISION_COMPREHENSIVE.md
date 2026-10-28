# Expanded CVIU revision implementation (v2)

This is a separate entrypoint from the previously tested v1 runner. It implements
the expanded computational experiments for Reviewer 2 comments 1–5. Successful
execution is not proof of effectiveness or automatic resolution of the reviews.
No paper or response letter is edited. All later manuscript changes belong only
in `02-manuscript_anonymized.tex`, after checking the actual outputs.

## What was expanded

| Comment | Implementation | Important limitation |
|---|---|---|
| 1 | Eleven controls on three masks: identity, neutralisation, boundary-chroma replacement, biharmonic chroma inpainting, luminance-matched donor chroma, hue ±30°/±60°, saturation ×0.5/×1.5. Three critics score the same outputs; image-paired contrasts and bootstrap intervals. | Contextual replacements are heuristics, not learned generative inpainting or guaranteed human-natural images. Outcomes measure model sensitivity, not human perceptual causality. |
| 2 | LPIPS-Alex, independent pretrained-DINO similarity, RGB/luminance SSIM, ΔE76, luminance drift, pre-clipping gamut violation, colourfulness, training-only chroma support, operational/target failures; median-gain, minimum-gain and worst-fidelity examples for each target. | Chroma support and gamut are computational proxies, not validated human naturalness ratings. Heuristic quality warnings are not human-labelled failures. |
| 3 | Full 16-cell design: global/regional palette extraction × frequency/importance palette construction × uniform/learned assignment mass × hard/soft assignment. Three evaluation critics and repeated palette seeds. | Extraction changes where palette evidence comes from; all methods use the same merged-region transfer geometry. Only the primary critic constructs palettes. |
| 4 | Existing corrected shared-reference matching and audits, with references fitted to the declared training subset only. | Local K-means indices are never pooled as globally meaningful labels. Matching can be many-to-one; it is not a Hungarian one-to-one permutation. |
| 5 | All three datasets/model variants: accuracy, macro/weighted/class-wise F1, precision/recall, NLL, Brier, ECE, confusion/calibration plots and class-stratified bootstrap intervals. Optional fresh training on new group-disjoint train/validation/test splits. | Original Emotion6/D-ViSA checkpoints have validation-only evidence. Only genuinely untouched images or newly trained models can supply new held-out evidence. |

The learned-vs-uniform mass comparison keeps palette centres exactly fixed.
Uniform-hard assignment is literal nearest neighbour. Learned-hard tests weighted
hard assignment; global frequency with soft assignment and regional frequency
without critic importance are explicit cells. Main effects and all interactions
use complete paired factorial cells, not comparisons of unrelated subsets.

## Deployment and dependencies

Upload the v2 ZIP and extract its contents into the server repository, preserving
relative paths. It is a **patch for the existing repository**, not a standalone
clone. It contains no datasets, config changes, checkpoints or shell launcher.
Use the existing GPU Python environment and allocated GPU node. The only extra
package remains `lpips==0.1.4` (already working in the previous server pilot).

Do not change source files inside a repository while an old run is executing.
If v1 is still running, use a separate repository copy for v2 or wait for v1 to
finish. Adding v2 Python files changes the source hash used by v1; resuming an old
v1 output after installing v2 will correctly reject the changed protocol. Old
outputs remain intact. v2 must always use a fresh output directory.

Dataset roots and original train/validation CSV paths come from `config.py`.
EmoSet evaluation uses the separate `emoset_test_20.csv`, never the selection
validation file. Original checkpoints come from
`checkpoints/<dataset>/{base,attention,extended}/best_model.pt`.

## Run the expanded pilot first

Run from the repository root; no `.sh` file or new image-root argument is needed:

```bash
python -u -m emotion_pipeline.run_revision_comprehensive \
  --mode pilot \
  --output-dir outputs/revision_20260920/comprehensive_pilot
```

This checks all three datasets, all three critics, all 16 transfer methods, and
all 11 controls. It uses two training images/class, one transfer source/class,
two critic-evaluation images/class, one palette seed and 100 bootstraps. It does
**not** retrain models and cannot validate the fresh-training GPU runtime.
Inspect `RUN_STATUS.json`, each `summary.json` and the galleries. Pilot performance
is not a paper result. A failed content-overlap audit must be investigated, not
bypassed or automatically labelled held out.

## Full expanded evaluation using current checkpoints

```bash
python -u -m emotion_pipeline.run_revision_comprehensive \
  --mode full \
  --datasets emoset_new emotion6 dvisa \
  --critic-datasets emoset_new emotion6 dvisa \
  --seeds 42 123 2026 \
  --train-per-class 200 \
  --eval-per-class 50 \
  --bootstrap 1000 \
  --output-dir outputs/revision_20260920/comprehensive_full
```

This evaluates the entire recognition split for each critic. The palette and
transfer caps are **up to** the stated number per class, without replacement;
rare classes use all available images and their actual counts are saved. `full`
does not mean every image is used for transfer. Set `--train-per-class 0` and/or
`--eval-per-class 0` to remove those caps, at substantially higher cost.

The same source-image IDs are used for all palette seeds. Training samples and
clustering are seeded; increasing a cap uses a nested training sample for a fixed
seed. Repeated seeds concern palette construction, **not independently retrained
critics**. Intervals cross-resample source images and palette seeds after averaging
repeated targets within each source. With only three seeds, seed uncertainty is
necessarily coarsely estimated. Numeric metrics report complete/available image
counts; missing palettes remain counted as operational and target failures.

For EmoSet alone, 400 sources × 7 targets × 16 methods × 3 seeds means **134,400
generated transfer outputs**, each scored by three critics plus quality models.
Emotion6 and D-ViSA add further work. The previous small v1 pilot is not an adequate
runtime guarantee for this expanded protocol. Neither full evaluation nor fresh
training is guaranteed to finish by 9 pm; measure v2 on the actual GPU first.

## Genuine held-out evidence for newly trained Emotion6/D-ViSA models

If no unused test corpus exists, the strongest implemented option is fresh
training. This is a **new experiment**, not a retroactive test of old checkpoints.
The all-in-one command is:

```bash
python -u -m emotion_pipeline.run_revision_comprehensive \
  --mode full \
  --fresh-heldout \
  --require-heldout \
  --seeds 42 123 2026 \
  --train-per-class 200 \
  --eval-per-class 50 \
  --bootstrap 1000 \
  --output-dir outputs/revision_20260920/comprehensive_fresh_heldout
```

It first trains six new models (Emotion6 and D-ViSA × three variants), then runs
the expanded evaluation. EmoSet retains its original checkpoints/held-out split.
It may require considerably more time than remains tonight. Do not shorten
training based on test results, describe unfinished runs as final, or mix the
new checkpoints with old palettes/results.

Fresh training details:

- Existing emotion-trained checkpoints are never used as initialisation. Each
  model starts with generic pretrained DINO and newly initialised task heads.
- The original train/selection-validation corpus is repartitioned approximately
  60/20/20 using class-stratified five-fold **exact-image-content groups**. Test and
  validation are separate folds. Recompressed/near duplicates are not detected.
- Raw affect targets are rescaled using only new training-set extrema. The test
  loader is never supplied to training or checkpoint selection.
- Original variant-specific trainers, augmentation and early stopping are used:
  maxima 100 probe epochs and 20 fine-tuning epochs where that variant uses
  fine-tuning. The original attention multitask variant uses probing only.
- Completed model checkpoints are hash-verified on resume. An interrupted model
  is restarted from generic initialisation, not resumed from optimizer state.
- All new CSVs, checkpoints and provenance live under the new output folder.
  Original files are untouched. Unknown generic-DINO pretraining exposure remains
  a limitation, as does absence of a separate external-domain test corpus.

To inspect the proposed fresh splits without starting training:

```bash
python -u -m emotion_pipeline.run_revision_retrain \
  --prepare-only \
  --output-dir outputs/revision_20260920/fresh_critic_training
```

To train separately, repeat without `--prepare-only`. The resulting
`evaluation_paths.json` can be passed to the comprehensive runner with
`--paths-json outputs/revision_20260920/fresh_critic_training/evaluation_paths.json`
and `--require-heldout`, **without** `--fresh-heldout`.

## Outputs and restart

```text
<output-dir>/
  manifest.json                     # immutable arguments, versions, data/model/code hashes
  RUN_STATUS.json                   # completed stages and stage timings
  review_coverage.json              # explicit remaining scientific limitations
  fresh_training/                   # only for --fresh-heldout
  <dataset>/
    critic_evaluation/<variant>/    # predictions, class metrics, calibration, CIs
    content_audit/                  # exact-byte train/evaluation overlap audit
    colour_support/prior.npz        # training-only chroma distribution
    seeds/<seed>/
      selection.json               # canonical train IDs; shared evaluation IDs
      prototypes/                  # four palette sets, alignment audit, timings
      factorial_quality/
        images/*.json              # per-image physical outputs/metrics and all critics
        outcomes.csv
        summary.json
        examples/*_pair.png
    aggregate/summary.json          # paired multi-seed effects and quality summaries
    counterfactuals/                # masks, 11 controls, paired summaries and galleries
```

Repeat exactly the same command to resume. Completed stages are reused without
loading models; partial prediction/image caches are retained. Use a new directory
when changing the protocol. The basic quality mode is for software diagnosis only,
not complete LPIPS/semantic-preservation evidence. Explicit cached-critic reuse is
available through `--reuse-critic-from`; it rejects changed checkpoints, manifests,
labels, preprocessing or prediction indices. It assumes the source images have
not changed, so use it only when that is known.

No human ratings are generated, no naturalness thresholds are validated by this
code, and no success claims are inserted into the manuscript. Reviewer 2 comment 6
and the model-versus-human wording still require editorial work in the designated
manuscript file once the numerical evidence is available.

## Local software verification

75 focused checks passed (60 unittest checks plus 15 alignment pytest checks).
They include an end-to-end synthetic two-seed run, resume without model loading,
known factorial effects, paired controls, class/seed uncertainty, content-overlap
rejection, and real execution of all three original training routines with tiny
synthetic models. They verify code behaviour, **not** real-dataset effectiveness
or v2 GPU runtime. LPIPS/DINO had real server validation in the earlier v1 pilot;
the expanded v2 GPU pilot remains necessary.

Startup fix: `importlib.metadata` is imported at module scope, not inside
`execute()`. The inner import incorrectly made `importlib` local and broke the
earlier full-quality LPIPS check. Regression tests now cover full-quality startup
with LPIPS present/absent and entry to the fresh-held-out training path. This
failure occurred before training or creation of the run output directory.
