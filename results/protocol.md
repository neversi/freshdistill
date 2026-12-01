# Protocol (written before the campaign ran)

Goal: raise test macro-F1 of teachers and of students with standard techniques; report what does and does not help.

Data and splits: session-grouped 5-fold rotation (s0..s4); every run is tied to a split by its data hash.
Selection rule: techniques are chosen ONLY from validation scores (mean of the last 3 epochs) of splits s0 and s1,
averaged over the two splits. A technique replaces the baseline only if it beats it by more than 0.005.
Test folds are used for reporting only, never for a choice. Hyper-parameters (lr, wd, ...) come from the v2 HPO
(s0 training folds) and are NOT re-tuned per technique (a limitation: techniques may prefer other settings).
Techniques: label smoothing 0.1, mixup/cutmix (p=0.5), weight EMA (0.98), 1.5x epochs, flip test-time augmentation
(always exported next to plain predictions), decoupled KD (DKD) against logit KD, teacher ensemble (mean of logits),
larger teachers (DINOv2 ViT-L/14, ConvNeXt-S IN-22k), larger students (EfficientNet-B2, ConvNeXt-Nano).
Teacher targets for students are always cross-fitted (out-of-fold). KD temperature/alpha come from the v2 KD search
of the same teacher family on split s0/s1 (seed-0 value for splits s2..s4).
Final comparison: all 5 splits, paired hierarchical bootstrap (resample test session groups within each split).
Tracking: ledger.jsonl (append-only, one line per run: config, code hash, data hash, environment, scores, checkpoint
and output hashes); decisions.json (each selection with the scores behind it); log.txt (timeline).
