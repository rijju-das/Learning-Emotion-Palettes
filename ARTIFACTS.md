# Local Research Artefacts

The source code in this repository is accompanied locally by trained checkpoints and generated analysis outputs. These files are excluded from Git because the checkpoints are large and many outputs contain dataset-derived images. They remain available in a complete local checkout under the following paths:

- `checkpoints/<dataset>/<variant>/`: best and final DINOv2 critic weights, together with trainer state, for Emotion6, D-ViSA, and EmoSet.
- `outputs/<dataset>/analysis_training/`: training diagnostics and comparisons among critic variants.
- `outputs/<dataset>/palette_prototypes/`: global and regional emotion-palette prototypes.
- `outputs/emoset_new/palette_ablation/`: five-seed palette-transfer evaluations and qualitative examples.
- `outputs/<dataset>/color_importance/` and `outputs/<dataset>/palette_transfer/`: colour-importance analyses and transfer previews.

## Final CVIU Results

The latest CVIU manuscript revision is the source of truth for the reported palette-transfer analysis. Its five-seed results use seeds 42 to 46, with 80 test images per seed. The corresponding local result files are:

- `outputs/emoset_new/palette_ablation/ablation_parameters_seed<seed>.summary_cross_target_only.csv`
- `outputs/emoset_new/palette_ablation/importance_vs_baseline_seed<seed>.summary_cross_target_only.csv`

For each seed, the manuscript's soft-transfer result corresponds to the highest target-logit improvement for that method in the parameter-ablation CSV. The selected `ab_strength` and `chroma_scale` values therefore vary across seeds. Aggregating these selected rows reproduces the reported mean improvements of `0.0456` for regional soft assignment and `0.0445` for global soft assignment. The K-means nearest and frequency nearest baselines reproduce the reported means of `0.0393` and `0.0339`, respectively.

## Excluded Stale Files

The consolidation deliberately excludes ad hoc checkpoint-inspection scripts, an unfinished fair-comparison runner with parameters that do not match the final manuscript, Python cache files, and an internal class-hierarchy review. These files are not required by the paper-backed training, prototype-construction, palette-transfer, or evaluation workflow.
