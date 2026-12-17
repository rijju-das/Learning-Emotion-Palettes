# Research Artifacts

Trained critic weights and generated outputs are not included in this repository. The weights are large, and many outputs contain images derived from third-party datasets that cannot be redistributed.

Running the code produces these artifacts locally:

- `checkpoints/<dataset>/<variant>/`: critic weights (`best_model.pt`, `final_model.pt`) and training state for each dataset and variant.
- `outputs/<dataset>/analysis_training/`: training curves and comparisons among critic variants.
- `outputs/<dataset>/palette_prototypes/`: global and regional emotion palette prototypes.
- `outputs/<dataset>/color_importance/` and `outputs/<dataset>/palette_transfer/`: color-importance analyses and recoloring previews.
- `<output-dir>/` from `run_revision_evaluation.sh`: the evaluation reported in the paper (critic recognition, palettes, factorial transfer comparison, and counterfactual controls). See the "Reproducing the paper" section of `README.md`.

The results reported in the paper come from a single evaluation run with seed 42, as described in the paper and in `README.md`.
