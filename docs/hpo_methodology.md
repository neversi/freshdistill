# Hyperparameter optimisation (HPO): method and results

Numbers are from the A100 run of 2026-11-29 (`results/hpo/*.json`, `results/decisions.json`,
`results/teacher_pool.json`). Every run is recorded in `results/ledger.jsonl`. Code: `src/freshdistill/hpo.py`.

## 1. Why we changed the HPO

The first version tuned a few settings on one split with a single validation fold, and tuning ran on the same crops
that later served as test data for some splits. The feedback asked for "more robust HPO". The new protocol:

1. **Folds are grouped by photo session.** Crops of one photo session never appear on both sides of a fold, so a
   trial is not rewarded for memorising a session.
2. **Selection uses only training data.** Trials are scored by cross-validation on the *training set* of split s0
   (3 inner folds). The validation, calibration and test crops of any split never choose a hyperparameter.
3. **The score is the mean macro-F1 of the last 3 epochs**, not the best epoch, so a lucky single epoch cannot win.
4. **The current recipe is trial 0 (the "anchor") of every search.** A new setting is adopted only if it beats the
   previous recipe under the same protocol.

## 2. Stage A: model hyperparameters (Latin hypercube + successive halving)

| Item | Setting |
|---|---|
| Search method | Latin-hypercube sample (scipy `qmc`, fixed seed 0), not a grid; log-uniform for lr and weight decay |
| Trials | 8 per student, 6 per teacher (including the anchor) |
| Stage 1 | every trial runs on inner fold 0 |
| Stage 2 | the better half of the trials runs on folds 1 and 2; the winner has the best 3-fold mean |
| Epochs per run | 40 for students, 30 for teachers |
| Tuned on | split s0 training set only |

Search ranges:

| Family | learning rate | weight decay | min crop scale (`smin`) | layer-wise LR decay |
|---|---|---|---|---|
| CNN students | 1e-4 to 3e-3 | 1e-3 to 0.1 | 0.25 to 0.8 | fixed at 1.0 |
| ViT student (DeiT-Tiny) | 3e-5 to 1e-3 | 1e-3 to 0.1 | 0.25 to 0.8 | 0.65 to 0.95 |
| Teachers | 1e-5 to 3e-4 | 1e-3 to 0.1 | 0.25 to 0.8 | 0.65 to 0.95 |

Layer-wise LR decay multiplies the learning rate of layer *l* by `decay^(depth - l)`, so early layers of a
pretrained backbone move less than the head. It is the standard fine-tuning recipe for ViTs.

### Winners (cross-validated macro-F1 on the s0 training folds)

| Model | Winning trial | lr | weight decay | smin | LR decay | CV F1 | Anchor (previous recipe) |
|---|---|---|---|---|---|---|---|
| MobileNetV3-Small | 1 | 8.3e-4 | 0.084 | 0.40 | 1.0 | 0.840 | 0.839 |
| MobileNetV3-Large | 1 | 8.3e-4 | 0.084 | 0.40 | 1.0 | 0.849 | 0.830 |
| EfficientNet-B0 | 6 | 2.8e-3 | 0.029 | 0.68 | 1.0 | 0.842 | fold 0: 0.825 (winner fold 0: 0.873) |
| EfficientNet-B2 | 5 | 1.2e-3 | 0.014 | 0.51 | 1.0 | 0.849 | 0.812 |
| ConvNeXt-Nano | 3 | 3.2e-4 | 0.002 | 0.60 | 1.0 | 0.852 | 0.847 |
| DeiT-Tiny | 5 | 2.4e-4 | 0.003 | 0.38 | 0.89 | 0.871 | 0.842 |
| ConvNeXt-Tiny (teacher) | 0 (anchor) | 1.0e-4 | 0.050 | 0.60 | 1.0 | 0.863 | 0.863 (anchor won) |
| DINOv2 ViT-B/14 (teacher) | 3 | 1.4e-5 | 0.007 | 0.49 | 0.95 | 0.868 | 0.835 |

Notes for reading the table:

- MobileNetV3-Small and -Large drew the same Latin-hypercube points (same seed and family), so they share a winner.
- ViT-L/14 and ConvNeXt-S (in22k) were **not** searched; they borrow the ViT-B and ConvNeXt-Tiny settings
  (`HP_DONOR` in `src/freshdistill/campaign.py`). This is a limitation: a 300M-parameter model may prefer a lower learning rate.
- The anchor's 3-fold score is only available when it reached the second stage. For EfficientNet-B0 it did not, so
  only the fold-0 comparison is shown.
- Gains over the anchor are +0.001 (MobileNetV3-S) to +0.037 (EfficientNet-B2) macro-F1. Fold-to-fold spread inside
  one search is large (fold-0 scores span about 0.75 to 0.89 for most models; one ConvNeXt-Nano trial diverged to
  0.02), so differences below about 0.01 should be read as ties. ConvNeXt-Tiny kept the anchor, which is a
  legitimate outcome of the protocol.

## 3. Stage B: KD temperature and weight (grid, per split)

For each teacher and each split, a 2 x 2 grid over temperature `T` in {2, 4} and loss weight `alpha` in {0.5, 0.9}
is scored with MobileNetV3-Small on that split's 3 inner folds, using that split's cross-fitted teacher targets.
Each grid point costs 3 runs (12 per teacher per split). The test and calibration crops of a split never choose its T
and alpha.

| Teacher | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| ConvNeXt-Tiny | T4 a.5 (CV 0.857) | T4 a.9 (0.872) | T4 a.5 (0.868) | T4 a.5 (0.885) | T4 a.5 (0.887) |
| DINOv2 ViT-B | T4 a.9 (0.874) | T4 a.5 (0.893) | T2 a.5 (0.864) | T4 a.5 (0.906) | T4 a.5 (0.902) |

`T = 4` wins in 9 of 10 cells and `alpha = 0.5` in 8 of 10. The spread inside a grid is 0.01 to 0.04 macro-F1, so the
choice matters, and it varies by split, which is the reason for tuning it per split instead of once.

## 4. Stage C: training recipe and KD variant (accuracy campaign)

This stage is a second, coarse search over *techniques*, not continuous values. Rule: a technique replaces the
baseline only if its mean validation macro-F1 over splits s0 and s1 beats the baseline by at least 0.005
(`MIN_GAIN`). The test set is never used for selection.

Techniques: label smoothing 0.1; mixup (alpha 0.2) and CutMix (alpha 1.0), p = 0.5; weight EMA (decay 0.98 with
warm-up ramp); 1.5x epochs; and their combination ("all+long").

**Teachers (mean validation F1, s0 and s1)**

| Teacher | base | label smoothing | mixup/CutMix | EMA | LS+mix+EMA | all+long | Chosen |
|---|---|---|---|---|---|---|---|
| DINOv2 ViT-B | 0.891 | **0.899** | 0.856 | 0.867 | 0.863 | 0.856 | label smoothing |
| ConvNeXt-Tiny | 0.874 | 0.891 | 0.863 | 0.884 | 0.873 | **0.894** | all+long |
| DINOv2 ViT-L | 0.864 | 0.890 | 0.855 | 0.875 | 0.888 | **0.904** | all+long |
| ConvNeXt-S (in22k) | **0.929** | 0.879 | 0.899 | 0.904 | 0.866 | 0.901 | base |

ConvNeXt-S is the one model that no technique improved: its base recipe is already the best, and every added
technique lowered the score.

**Students (CE, mean validation F1, s0 and s1)**

| Student | base | LS | mix | EMA | LS+mix+EMA | all+long | Chosen |
|---|---|---|---|---|---|---|---|
| MobileNetV3-Small | 0.837 | 0.825 | 0.843 | 0.864 | 0.848 | **0.865** | all+long |
| MobileNetV3-Large | 0.818 | 0.831 | 0.807 | 0.834 | 0.862 | **0.863** | all+long |
| EfficientNet-B0 | 0.822 | 0.836 | 0.839 | 0.829 | 0.849 | **0.858** | all+long |
| DeiT-Tiny | **0.870** | 0.867 | 0.859 | 0.866 | 0.859 | 0.874 | base (gain < 0.005) |
| EfficientNet-B2 | 0.850 | 0.836 | 0.862 | **0.886** | 0.872 | 0.849 | EMA |
| ConvNeXt-Nano | 0.880 | **0.900** | **0.900** | 0.879 | 0.849 | 0.886 | label smoothing |

**KD variant (mean validation F1 over all students, s0 and s1):** CE 0.874; KL from the best single teacher 0.873;
KL from the 4-teacher ensemble **0.887** (chosen); DKD from the best teacher 0.884; DKD from the ensemble 0.877.
The ensemble averages the logits of ConvNeXt-Tiny, ViT-B, ViT-L and ConvNeXt-S.

**Teacher pool rule:** the larger teachers (ViT-L, ConvNeXt-S) join the pool only if their validation F1 is at least
that of the best original teacher. All four qualified; the lead teacher is ConvNeXt-S (0.929).

## 5. Limitations (state these in the report)

- **Small budgets.** 8 trials per student and 6 per teacher is a narrow search. The Latin hypercube covers the box
  more evenly than random search, but the winners are good settings, not optima.
- **Tuned on s0 only.** The s0 training set contains the test folds of splits s2 to s4, so HPO on s0 has seen those
  crops as training data. Results on s0 and s1 (and the s0+s1 "clean" estimate) are the least affected; s2 to s4 are
  mildly optimistic. KD (T, alpha) is tuned per split and does not have this problem.
- **Recipe settings were not re-tuned for each technique.** Mixup, EMA and label smoothing used the learning rate
  and weight decay found for the plain recipe. A technique that loses (for example mixup on ViT-B) may win with its
  own learning rate.
- **Selection noise.** Technique selection uses only two splits; with differences of 0.005 to 0.01, some choices are
  within noise. The final five-split paired bootstrap on the test sets is the check on the selections.
- **ViT-L and ConvNeXt-S use borrowed settings** (Section 2).
- **Group labels are session heuristics**, so the grouped folds reduce but may not remove session leakage.

## 6. Reproducibility

Every trial, grid point and technique run is one line in `ledger.jsonl` with its configuration, code hash, data hash,
environment, score and checkpoint hash. `decisions.json` holds every technique choice with the scores behind it.
`hpo/<model>/summary.json` holds every trial's scores. `deviations.md` lists the interruptions (restarts) and why.
