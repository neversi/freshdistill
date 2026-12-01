# Results of the reported run

A100 40 GB, 2026-11-28/29, 651 runs. Rebuild with `make report` after `make train`. All F1 values are
test-set macro-F1 over 8 classes unless the column says otherwise.

| File | Contents |
|---|---|
| `campaign_final_students.csv` | Students per arm: mean/sd over splits, with flip-TTA and accuracy |
| `campaign_teachers.csv` | Teachers per training recipe |
| `campaign_paired_vs_ce_base.csv` | Each arm minus CE-with-base-recipe, paired hierarchical bootstrap (95% CI) |
| `campaign_ablation_s01.csv` | Every recipe/KD variant on the selection splits s0+s1 (validation and test) |
| `campaign_ensembles.csv` | Teacher-pool and student ensembles per split |
| `campaign_sultana.csv` | Transfer to Sultana: ROC-AUC, accuracy at 0.5 and at a cross-validated threshold |
| `campaign_runs.csv` | One row per campaign run (incl. checkpoint SHA-256) |
| `campaign_summary.md` | Readable summary of the campaign, including every decision |
| `main.csv` | Baseline grid: F1, accuracy, QWK, rotten recall, ECE before/after temperature scaling, conformal coverage and set size |
| `paired_effects.csv` | Baseline KD / background-swap effects, all splits and the HPO-clean splits s0+s1 |
| `runs.csv` | One row per baseline run |
| `teacher_targets.csv` | In-sample vs cross-fitted teacher targets (confidence, entropy) |
| `bgprobe.csv` | Background-swap probe: F1 when the background is repainted in 9 colours |
| `sultana.csv` | Baseline Sultana transfer per input view |
| `kd_gap.csv` | Empty in this run (a column-name bug, fixed in the package; see note below) |
| `summary.md` | Readable summary of the baseline report |
| `fig_*.png`, `fig_mask_check.jpg` | KD effects, teacher confidence, Sultana AUC, background-mask check |
| `hpo/*.json` | Every HPO study: trials, fold scores, winner |
| `decisions.json`, `teacher_pool.json`, `protocol.md` | Selections with the scores behind them; protocol fixed before the campaign |
| `ledger.jsonl` | Append-only record of every run: config, code/data hash, environment, scores, file hashes |
| `log.txt` | Timeline of the run |
| `crop_audit.json`, `bg_hue_by_class.csv` | Data audit (EXIF rotations, class counts, background colour per class) |

Note: in the notebook version used for this run, `kd_gap.csv` compared the `DataFrame.mode` method with a
string instead of reading the `mode` column, so the file came out empty. The package fixes this. All other
tables are unaffected.
