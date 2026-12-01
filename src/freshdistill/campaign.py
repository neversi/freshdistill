"""Accuracy campaign: training recipes for teachers and students, KD variants (KL vs DKD, lead vs ensemble).

Every run goes to ledger.jsonl; every selection goes to decisions.json with the scores behind it.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from . import config
from .baseline import EXPORT_STUDENT, EXPORT_TEACHER
from .config import log
from .data import N_FOLDS
from .hpo import tune_kd, tune_model
from .models import BIG_STUDENTS, BIG_TEACHERS, STUDENTS, TEACHERS
from .train import BudgetExhausted, fit_run, make_cfg, start_budget
from .utils import write_json

# Larger models borrow the tuned settings of their family sibling.
HP_DONOR = {"dinov2_vitl14": "dinov2_vitb14", "convnext_s_in22k": "convnext_t_in1k"}

PROTOCOL = """# Protocol (written before the campaign ran)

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
"""


def recipes() -> dict[str, dict]:
    """Recipe name -> settings, restricted to ``campaign.use_recipes`` when given."""
    camp = config.get().cfg["campaign"]
    use = camp.get("use_recipes")
    return {k: v for k, v in camp["recipes"].items() if use is None or k in use}


def campaign_models() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(teachers, students) of the campaign."""
    big = config.get().cfg["campaign"]["big_models"]
    return TEACHERS + (BIG_TEACHERS if big else ()), STUDENTS + (BIG_STUDENTS if big else ())


def decide(name: str, scores: dict[str, list[float]], order: list[str]) -> str:
    """Pick the arm with the best mean validation score; keep the baseline (order[0]) unless beaten by min_gain."""
    ctx = config.get()
    min_gain = ctx.cfg["campaign"]["min_gain"]
    decisions = ctx.experiment / "decisions.json"
    means = {arm: float(np.mean(v)) for arm, v in scores.items()}
    base = order[0]
    best = max(means, key=means.get)
    chosen = best if means[best] - means[base] > min_gain else base
    book = json.loads(decisions.read_text()) if decisions.exists() else {}
    book[name] = dict(chosen=chosen, means=means, scores=scores, min_gain=min_gain)
    write_json(decisions, book)
    log(f"DECISION {name}: {chosen}  " + ", ".join(f"{a} {m:.3f}" for a, m in means.items()))
    return chosen


def decided(name: str) -> str | None:
    decisions = config.get().experiment / "decisions.json"
    return json.loads(decisions.read_text()).get(name, {}).get("chosen") if decisions.exists() else None


def c_teacher(model: str, tag: str, seed: int, hp: dict, folds: bool = False) -> dict:
    """Campaign teacher with recipe `tag` (seed-0 checkpoint kept); with `folds`, also its cross-fit fold teachers."""
    ctx = config.get()
    stem = f"{model}__{tag}"
    recipe, model_hp = recipes()[tag], hp[HP_DONOR.get(model, model)]
    fit_run(
        make_cfg(
            f"T_{stem}_s{seed}",
            model,
            seed,
            role="c-teacher",
            hp=model_hp,
            export=EXPORT_TEACHER,
            recipe=recipe,
            tta=True,
            save=seed == 0,
            teacher_root="campaign",
        ),
        ctx.work_root,
        ctx.camp_root,
    )
    if folds:
        for k in range(N_FOLDS):
            fit_run(
                make_cfg(
                    f"T_{stem}_s{seed}_f{k}",
                    model,
                    seed,
                    role="c-fold",
                    hp=model_hp,
                    train_part=f"train-fold{k}",
                    export=[f"fold{k}"],
                    recipe=recipe,
                    tta=True,
                    teacher_root="campaign",
                ),
                ctx.work_root,
                ctx.camp_root,
            )
    return json.loads((ctx.camp_root / f"T_{stem}_s{seed}" / "meta.json").read_text())


def c_student(
    student: str,
    tag: str,
    seed: int,
    hp: dict,
    *,
    teacher: str | None = None,
    kd_kind: str = "kl",
    kd: dict | None = None,
) -> dict:
    """Campaign student with recipe `tag`: CE, or KD ('kl' / 'dkd') from cross-fitted `teacher` logits."""
    ctx = config.get()
    kd = kd or {}
    arm = f"ce[{tag}]" if teacher is None else f"{kd_kind}[{tag}]_from_{teacher}"
    cfg = make_cfg(
        f"S_{student}_{arm}_s{seed}",
        student,
        seed,
        role="c-student",
        hp=hp[student],
        export=EXPORT_STUDENT,
        mode="ce" if teacher is None else "kd",
        teacher=teacher,
        targets=None if teacher is None else "cf",
        temp=kd.get("temp"),
        alpha=kd.get("alpha"),
        kd_kind=kd_kind,
        recipe=recipes()[tag],
        tta=True,
        save=seed == 0,
        teacher_root="campaign",
    )
    return fit_run(cfg, ctx.work_root, ctx.camp_root)


def seed_kd(model: str, hp_student: dict, seed: int) -> dict:
    """KD temperature/alpha of the model's family for this split if searched, else the split-0 value."""
    donor = HP_DONOR.get(model, model)
    searched = (config.get().hpo_root / f"kd_{donor}_s{seed}" / "summary.json").exists()
    return tune_kd(donor, hp_student, seed if searched else 0)


def run_campaign() -> None:
    """1. teacher recipes, 2. teacher pool on all splits, 3. student recipes, 4. KD variants, 5. final runs."""
    ctx = config.get()
    sel_splits = tuple(ctx.cfg["selection_splits"])
    camp_teachers, camp_students = campaign_models()
    budget = start_budget((ctx.runs_root, ctx.hpo_root, ctx.camp_root))
    (ctx.results_root / "protocol.md").write_text(PROTOCOL)
    log(
        f"Campaign start; protocol sha256 {hashlib.sha256(PROTOCOL.encode()).hexdigest()[:16]}; "
        f"code {ctx.code_sha[:12]}; budget used {budget.used_hours():.2f} of {ctx.cfg['max_gpu_hours']} h"
    )
    hp = {model: tune_model(model) for model in STUDENTS + TEACHERS + BIG_STUDENTS}
    order = list(recipes())
    try:
        # 1. Teacher recipes, chosen on validation of the selection splits.
        for model in camp_teachers:
            scores = {tag: [c_teacher(model, tag, s, hp)["score"] for s in sel_splits] for tag in order}
            decide(f"teacher_recipe/{model}", scores, order)
        # 2. A larger teacher joins the pool only if it matches the best base teacher on validation.
        chosen = {model: decided(f"teacher_recipe/{model}") for model in camp_teachers}

        def val_score(model, s):
            return json.loads((ctx.camp_root / f"T_{model}__{chosen[model]}_s{s}" / "meta.json").read_text())["score"]

        val = {model: float(np.mean([val_score(model, s) for s in sel_splits])) for model in camp_teachers}
        base_best = max(val[m] for m in TEACHERS)
        pool = [m for m in camp_teachers if m in TEACHERS or val[m] >= base_best]
        lead = max(pool, key=val.get)
        log(f"Teacher pool {pool}; lead {lead}; validation scores " + ", ".join(f"{m} {v:.3f}" for m, v in val.items()))
        write_json(ctx.experiment / "teacher_pool.json", dict(pool=pool, lead=lead, recipes=chosen, val=val))
        for seed in ctx.seeds:
            for model in pool:
                c_teacher(model, chosen[model], seed, hp, folds=True)
        stems = {m: f"{m}__{chosen[m]}" for m in pool}
        ens = "&".join(stems[m] for m in pool)
        # 3. Student recipes with plain CE.
        for student in camp_students:
            scores = {tag: [c_student(student, tag, s, hp)["score"] for s in sel_splits] for tag in order}
            decide(f"student_recipe/{student}", scores, order)
        best_tag = {student: decided(f"student_recipe/{student}") for student in camp_students}
        # 4. KD variants: logit KD vs DKD, lead teacher vs teacher ensemble.
        arms = {
            f"{kind}_from_{who}": (kind, src)
            for kind in ("kl", "dkd")
            for who, src in (("lead", stems[lead]), ("ens", ens))
        }
        scores = {arm: [] for arm in arms}
        for arm, (kind, src) in arms.items():
            for student in camp_students:
                for s in sel_splits:
                    kd = seed_kd(lead, hp["mnv3_small"], s)
                    run = c_student(student, best_tag[student], s, hp, teacher=src, kd_kind=kind, kd=kd)
                    scores[arm].append(run["score"])
        scores["ce"] = [
            json.loads((ctx.camp_root / f"S_{st}_ce[{best_tag[st]}]_s{s}" / "meta.json").read_text())["score"]
            for st in camp_students
            for s in sel_splits
        ]
        kd_arm = decide("kd_variant", scores, ["ce"] + list(arms))
        # 5. Final runs on all splits: CE base recipe, CE best recipe, best KD arm.
        for seed in ctx.seeds:
            for student in camp_students:
                c_student(student, "base", seed, hp)
                c_student(student, best_tag[student], seed, hp)
                if kd_arm != "ce":
                    kind, src = arms[kd_arm]
                    c_student(
                        student,
                        best_tag[student],
                        seed,
                        hp,
                        teacher=src,
                        kd_kind=kind,
                        kd=seed_kd(lead, hp["mnv3_small"], seed),
                    )
            log(f"Campaign split s{seed} complete")
        log("Campaign complete")
    except BudgetExhausted as exc:
        log(f"Campaign stopped: {exc}. Raise max_gpu_hours and rerun to continue; finished runs are kept.")
