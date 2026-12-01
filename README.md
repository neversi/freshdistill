# FreshDistill

Knowledge distillation for 8-class fruit-ripeness classification: strawberries and avocados, each
*unripe / partially ripe / ripe / rotten*. Large teachers (ConvNeXt, DINOv2 up to ViT-L/14) are distilled
into small students (1.5–15 M parameters) for an embedded camera. We evaluate on five session-grouped splits
of Kamat et al. and test transfer on the Sultana et al. strawberry set.

Course project, CS594/794 Deep Learning, Nazarbayev University.

## Results

Test macro-F1 (%), mean over the five splits. Full tables are in [`results/`](results/), and the interactive
overview is [`notebooks/results_overview.ipynb`](notebooks/results_overview.ipynb).

| Student | Params (M) | CE, base recipe | CE, best recipe | KD from teacher ensemble |
|---|---:|---:|---:|---:|
| MobileNetV3-Small | 1.5 | 84.5 | 85.8 | **86.9** |
| MobileNetV3-Large | 4.2 | 84.3 | **87.6** | 85.1 |
| EfficientNet-B0 | 4.0 | 83.4 | 86.0 | **86.1** |
| DeiT-Tiny | 5.5 | 87.1 | 87.1 | **88.6** |
| EfficientNet-B2 | 7.7 | 86.2 | 85.8 | **87.7** |
| ConvNeXt-Nano | 15.0 | 85.5 | **87.4** | 87.2 |
| **Mean of six** | | 85.2 | 86.6 | **86.9** |

Teachers: ConvNeXt-T 88.5, DINOv2 ViT-B/14 88.0, DINOv2 ViT-L/14 88.9, ConvNeXt-S (IN-22k) 88.3.
The 4-teacher logit ensemble reaches 89.8 (with flip TTA).

Main findings:

- Standard training recipes (label smoothing, mixup/CutMix, weight EMA, longer training) raise the mean student
  macro-F1 by **+1.4 pp** (95% CI 0.8–2.3).
- KD from the ensemble adds **+0.3 pp** on top of that, which is not distinguishable from zero (CI −0.5 to +1.1).
  Single-teacher KD gave no significant gain.
- On Sultana (never trained on), ranking transfers (ROC-AUC up to 0.95), but accuracy at a fixed threshold stays
  at 52–71%.

## Repository layout

```
configs/        experiment profiles (full.yaml = reported run, smoke.yaml = CPU test on synthetic data)
src/freshdistill/
  config.py       run context: profile, device, output folders, logger
  download.py     Mendeley downloads (Kamat, Sultana) with SHA-256 checks
  data.py         EXIF-correct crops, session groups, grouped splits, cross-fit folds, background masks
  sultana.py      OWLv2 zero-shot strawberry boxes and evaluation views
  dataset.py      in-memory caches, augmentation, background swap, GPU colour jitter
  models.py       timm model zoo and teacher/student roles
  losses.py       decoupled KD loss, mixup/CutMix
  train.py        one training run: KD targets, loop, exports, ledger, GPU-hour budget
  hpo.py          grouped-fold hyperparameter search and KD temperature/alpha search
  baseline.py     baseline grid (teachers, CE/KD students, ablations)
  campaign.py     accuracy campaign (recipes, KD variants, teacher ensemble)
  metrics.py      macro-F1, calibration, ordinal conformal sets, AUC
  report.py, campaign_report.py   tables, figures, summaries
  evaluate.py     evaluate a checkpoint
  cli.py          `python -m freshdistill {prepare,train,report,evaluate}`
scripts/        checkpoint download / verification / packaging
notebooks/      Colab runner and results overview
tests/          unit tests (+ an end-to-end smoke test marked `slow`)
results/        saved outputs of the reported run: metrics tables, figures, HPO records, log, run ledger
checkpoints/    manifest of released checkpoints (weights are release assets)
data/sample/    32 test crops (4 per class) for a quick check without downloading
docs/           HPO methodology
```

## Setup

Python ≥ 3.11. The reported run used Python 3.13, torch 2.14.1 (CUDA 13.0) and timm 1.0.31 on one A100 40 GB.

```bash
git clone https://github.com/neversi/freshdistill.git
cd freshdistill
python -m venv .venv && source .venv/bin/activate
make install          # or: pip install -e .     (add `make dev` for tests, ruff and Jupyter)
```

On Google Colab, open [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) and choose **Run all**.
Outputs are written to Google Drive, and the run resumes after a disconnect.

## Quick start (no training, no dataset download)

```bash
make checkpoints                     # 17 student checkpoints (416 MB) from the v1.0 release, SHA-256 checked
make evaluate-sample                 # MobileNetV3-Small (KD) on the 32 bundled crops
make evaluate-sample MODEL=deit_tiny ARM=ce-base
```

## Data

Both datasets are public under **CC BY 4.0** and are downloaded automatically. Nothing large is committed.

| Dataset | Use | Source |
|---|---|---|
| Kamat et al., *Comprehensive dataset on ripening stages of strawberries and avocados* (Data in Brief 60, 2025) | train / val / cal / test | Mendeley Data, [doi:10.17632/zysvgmxcyz.1](https://doi.org/10.17632/zysvgmxcyz.1) |
| Sultana et al., *Fresh and rotten fruits dataset* (strawberry photos only) | external test | Mendeley Data, [doi:10.17632/bdd69gyhv8.1](https://doi.org/10.17632/bdd69gyhv8.1) |

```bash
make data             # ~2 GB of Kamat photos + 400 Sultana photos → outputs/_scratch/full/
```

This step crops 924 fruit boxes from 758 photos, applying the EXIF orientation. It groups photos into capture
sessions, writes five session-grouped train/val/cal/test splits and three cross-fit folds per training set,
and runs OWLv2 to find strawberries in the Sultana photos. Audit files (`crop_audit.json`, `split_audit.csv`,
a background-mask contact sheet) are written next to the data. [`data/sample/`](data/sample/) holds 32 crops
from the split-0 test set with their labels.

## Train and evaluate

```bash
make all              # everything: install, lint, tests, data, train, report, checkpoints, verify
make train            # full experiment; resumable, skips finished runs; GPU-hour budget in configs/full.yaml
make report           # tables, figures, summary.md and campaign_summary.md → outputs/full/results/
make evaluate MODEL=effnet_b2 ARM=kd-ens      # one checkpoint on the split-0 test set
make verify           # every released checkpoint vs. the test F1 recorded during training
make smoke            # whole pipeline on synthetic data on CPU (~30 min)
```

`make train` runs the whole protocol in a fixed order:

1. HPO and the baseline grid on splits s0 and s1.
2. The accuracy campaign: recipes chosen on validation scores of s0 and s1 only, then the teacher pool and
   KD variants.
3. The final runs on all five splits.
4. The baseline grid on the remaining splits.

Every run appends a line to `ledger.jsonl` with its config, code hash, data hash, environment, scores and file
hashes. Every selection is recorded in `decisions.json`. The protocol, fixed before the campaign ran, is in
[`results/protocol.md`](results/protocol.md).

## Checkpoints

[`checkpoints/manifest.csv`](checkpoints/manifest.csv) lists the 17 released checkpoints, all trained on split
s0. Each of the six students has CE with the base recipe, CE with its chosen recipe, and KD from the teacher
ensemble (DeiT-Tiny kept the base recipe, so it has two). The manifest records each file's run name, recorded
test F1 and SHA-256, which matches the hash in the run ledger. Files are `<model>_<arm>_s0.pt` PyTorch state
dicts, loaded with `freshdistill.models.build_model(model, pretrained=False)`.

`make verify` re-evaluates them on the split-0 test set (185 crops). On Apple MPS in float32, 7 of 17 reproduce
the recorded F1 exactly and the rest are within 1.3 pp. The difference comes from numeric precision: training
evaluated in bfloat16 autocast on the A100, and switching precision flips 0–3 borderline test crops. Teacher
checkpoints (11.5 GB) were not kept; they can be rebuilt with `make train`.

## Reproducibility

- **Fixed seeds.** Splits use `StratifiedGroupKFold(random_state=0)`, then seed-indexed val/cal and fold
  seeds (`make_splits` in `data.py`). Each run seeds `torch`, `numpy` and `random` from a hash of its run name
  (`seed_everything`). The HPO Latin hypercube uses seed 0, and every bootstrap uses `default_rng(0)`.
- **Data integrity.** Downloads are SHA-256 checked against Mendeley, and every run stores a hash of its exact
  split. A finished run is reused only if its config and data hash match.
- **Not bitwise.** GPU kernels (`cudnn.benchmark`, bfloat16 autocast) are not bit-reproducible, so a re-run gives
  slightly different numbers. The per-split spread in `results/` shows the size of such variation.

## Results files

See [`results/README.md`](results/README.md). The headline tables are `campaign_final_students.csv`,
`campaign_teachers.csv`, `campaign_paired_vs_ce_base.csv`, `campaign_sultana.csv`, `main.csv` (baseline grid,
calibration and conformal metrics) and `paired_effects.csv`.

## Tests and code quality

```bash
make dev
make test             # 24 unit tests: metrics, splits, masks, losses, HPO sampling, config (~5 s)
make test-all         # + end-to-end smoke run of train and report on synthetic data
make lint             # ruff (lint + format check), config in pyproject.toml
```

## Authors

Rakhat Dosmailov, Abdarrakhman Akhmetgali, Askar Koishiyev (Nazarbayev University).

## License

Code: MIT (see [`LICENSE`](LICENSE)). Datasets and the crops in `data/sample/` remain under CC BY 4.0 by their
authors (see the citations above).
