"""Baseline grid: teachers (full + cross-fit folds), CE and KD students, in-sample KD and background-swap ablations."""

from __future__ import annotations

import json
from collections.abc import Sequence

from . import config
from .config import log
from .data import N_FOLDS
from .hpo import tune_kd, tune_model
from .models import EXTRA_TEACHERS, STUDENTS, TEACHERS
from .train import BudgetExhausted, fit_run, make_cfg, start_budget

EXPORT_TEACHER = ["train", "val", "cal", "test", "bgprobe", "sultana"]
EXPORT_STUDENT = ["val", "cal", "test", "bgprobe", "sultana"]


def teacher_runs(teacher: str, seed: int, hp: dict) -> None:
    """Full teacher on the split plus one teacher per cross-fit fold (out-of-fold KD targets)."""
    ctx = config.get()
    fit_run(
        make_cfg(f"T_{teacher}_s{seed}", teacher, seed, role="teacher", hp=hp, export=EXPORT_TEACHER, save=seed == 0),
        ctx.work_root,
        ctx.runs_root,
    )
    for k in range(N_FOLDS):
        fit_run(
            make_cfg(
                f"T_{teacher}_s{seed}_f{k}",
                teacher,
                seed,
                role="fold",
                hp=hp,
                train_part=f"train-fold{k}",
                export=[f"fold{k}"],
            ),
            ctx.work_root,
            ctx.runs_root,
        )


def student_run(
    student: str,
    seed: int,
    hp: dict,
    teacher: str | None = None,
    targets: str | None = None,
    kd: dict | None = None,
    bg: bool = False,
) -> dict:
    """One student run: CE when `teacher` is None, else KD with 'cf' or 'insample' targets."""
    ctx = config.get()
    tag = "ce" if teacher is None else f"kd-{targets}_{teacher}"
    name = f"S_{student}_{tag}{'_bg' if bg else ''}_s{seed}"
    kd = kd or {}
    cfg = make_cfg(
        name,
        student,
        seed,
        role="student",
        hp=hp,
        export=EXPORT_STUDENT,
        mode="ce" if teacher is None else "kd",
        teacher=teacher,
        targets=targets,
        temp=kd.get("temp"),
        alpha=kd.get("alpha"),
        bg_prob=0.5 if bg else 0.0,
        save=seed == 0,
    )
    return fit_run(cfg, ctx.work_root, ctx.runs_root)


def run_queue(seeds: Sequence[int] | None = None) -> None:
    """HPO -> per split: teachers, KD search, CE and KD students, ablations -> optional extras.

    Ordered by priority, so a budget stop still leaves complete tables. Model settings are tuned once on s0's
    training folds; KD temperature/alpha per split. s0's training set holds the test folds of s2-s4, so
    reports also give every paired effect on s0+s1 alone.
    """
    ctx = config.get()
    seeds = ctx.seeds if seeds is None else tuple(seeds)
    budget = start_budget((ctx.runs_root, ctx.hpo_root))
    log(
        f"Queue start (splits {list(seeds)}); budget used so far {budget.used_hours():.2f} "
        f"of {ctx.cfg['max_gpu_hours']} h"
    )
    try:
        hp = {model: tune_model(model) for model in STUDENTS + TEACHERS}
        cv = {t: json.loads((ctx.hpo_root / t / "summary.json").read_text())["best_cv_f1"] for t in TEACHERS}
        lead = max(TEACHERS, key=cv.get)
        for seed in seeds:
            for teacher in TEACHERS:
                teacher_runs(teacher, seed, hp[teacher])
            kd = {teacher: tune_kd(teacher, hp["mnv3_small"], seed) for teacher in TEACHERS}
            for student in STUDENTS:
                student_run(student, seed, hp[student])
            for teacher in TEACHERS:
                for student in STUDENTS:
                    student_run(student, seed, hp[student], teacher, "cf", kd[teacher])
            for teacher in TEACHERS:
                student_run("mnv3_small", seed, hp["mnv3_small"], teacher, "insample", kd[teacher])
            student_run("mnv3_small", seed, hp["mnv3_small"], bg=True)
            student_run("mnv3_small", seed, hp["mnv3_small"], lead, "cf", kd[lead], bg=True)
            log(f"Split s{seed} complete")
        if ctx.cfg["run_extras"]:
            for teacher in EXTRA_TEACHERS:
                hp[teacher] = tune_model(teacher)
                for seed in seeds:
                    teacher_runs(teacher, seed, hp[teacher])
                    kd = tune_kd(teacher, hp["mnv3_small"], seed)
                    student_run("mnv3_small", seed, hp["mnv3_small"], teacher, "cf", kd)
        log("Queue complete")
    except BudgetExhausted as exc:
        log(f"Stopped: {exc}. Raise max_gpu_hours and rerun to continue; finished runs are kept.")
