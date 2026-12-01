"""Campaign report: recipe ablations, final student comparison (paired hierarchical bootstrap), ensembles,
Sultana transfer of the final arms, and copies of the run ledger and selection records."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from . import config
from .config import log
from .metrics import macro_f1, sultana_row


def _arm_name(cfg: dict) -> tuple[str, str]:
    """(recipe, arm), e.g. ('ls+mix+ema', 'kl[ls+mix+ema]_ens')."""
    recipe = "+".join(k for k, v in cfg["recipe"].items() if v and not (k == "long" and v == 1)) or "base"
    if cfg["mode"] == "ce":
        return recipe, f"ce[{recipe}]"
    return recipe, f"{cfg['kd_kind']}[{recipe}]" + ("_ens" if "&" in cfg["teacher"] else "_lead")


def load_campaign() -> tuple[pd.DataFrame, dict]:
    """One row per campaign teacher/student run, plus run name -> (test arrays, row)."""
    rows, store = [], {}
    for meta_path in sorted(config.get().camp_root.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        cfg, run = meta["config"], meta_path.parent
        if cfg["role"] not in ("c-teacher", "c-student") or not (run / "outputs.npz").exists():
            continue
        with np.load(run / "outputs.npz") as saved:
            test = {k: saved[k] for k in saved.files if k.startswith("test_")}
        y = test["test_y"]
        recipe, arm = _arm_name(cfg)
        row = dict(
            run=run.name,
            role=cfg["role"],
            model=cfg["model"],
            seed=cfg["seed"],
            mode=cfg["mode"],
            kd_kind=cfg["kd_kind"] if cfg["mode"] == "kd" else "",
            teacher=cfg["teacher"] or "",
            recipe=recipe,
            val_score=meta["score"],
            val_best=meta["best_val_f1"],
            test_f1=macro_f1(y, test["test_logits"].argmax(1)),
            test_acc=float((test["test_logits"].argmax(1) == y).mean()),
            test_f1_tta=macro_f1(y, test["test_tta_logits"].argmax(1)),
            params_m=meta["params_m"],
            wall_s=meta["wall_s"],
            checkpoint_sha=(meta.get("checkpoint") or {}).get("sha256", ""),
            arm=arm,
        )
        rows.append(row)
        store[run.name] = (test, row)
    return pd.DataFrame(rows), store


def boot_diff(items: list, n_boot: int, rng) -> tuple[float, float, float]:
    """items: (split, y, groups, pred_a, pred_b). Mean F1(b) - F1(a) with a 95% CI; groups resampled per split."""
    by_split = {}
    for item in items:
        by_split.setdefault(item[0], []).append(item)
    index = {s: [np.flatnonzero(its[0][2] == g) for g in np.unique(its[0][2])] for s, its in by_split.items()}
    point = float(np.mean([macro_f1(y, pb) - macro_f1(y, pa) for _, y, _, pa, pb in items]))
    draws = []
    for _ in range(n_boot):
        diffs = []
        for s, its in by_split.items():
            pick = np.concatenate([index[s][i] for i in rng.integers(len(index[s]), size=len(index[s]))])
            diffs += [macro_f1(y[pick], pb[pick]) - macro_f1(y[pick], pa[pick]) for _, y, _, pa, pb in its]
        draws.append(np.mean(diffs))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def campaign_report() -> pd.DataFrame | None:
    """Write the campaign tables and campaign_summary.md to results/; returns the final student table."""
    ctx = config.get()
    results, experiment, n_boot = ctx.results_root, ctx.experiment, ctx.cfg["bootstrap_samples"]
    frame, store = load_campaign()
    if frame.empty:
        log("No campaign runs yet")
        return None
    frame.to_csv(results / "campaign_runs.csv", index=False)
    for name in ("ledger.jsonl", "decisions.json", "teacher_pool.json"):
        if (experiment / name).exists():
            shutil.copy(experiment / name, results / name)
    rng = np.random.default_rng(0)
    sel = frame[frame.seed.isin(ctx.cfg["selection_splits"])]
    ablation = (
        sel.groupby(["role", "model", "arm"])
        .agg(
            n=("seed", "size"),
            val=("val_score", "mean"),
            test_f1=("test_f1", "mean"),
            test_f1_tta=("test_f1_tta", "mean"),
        )
        .round(4)
    )
    ablation.to_csv(results / "campaign_ablation_s01.csv")
    students = frame[frame.role == "c-student"]

    # Each arm vs CE with the base recipe, on the splits where both exist.
    base_arm = "ce[base]"
    comparison = []
    for arm in sorted(students.arm.unique()):
        if arm == base_arm:
            continue
        items, per_student = [], {}
        for student in students.model.unique():
            for seed in sorted(students.seed.unique()):
                a = students[(students.model == student) & (students.seed == seed) & (students.arm == base_arm)]
                b = students[(students.model == student) & (students.seed == seed) & (students.arm == arm)]
                if len(a) and len(b):
                    ta, tb = store[a.run.iloc[0]][0], store[b.run.iloc[0]][0]
                    item = (
                        seed,
                        ta["test_y"],
                        ta["test_group"],
                        ta["test_logits"].argmax(1),
                        tb["test_logits"].argmax(1),
                    )
                    items.append(item)
                    per_student.setdefault(student, []).append(item)
        if len({i[0] for i in items}) < 2 or len(per_student) < 2:
            continue
        point, lo, hi = boot_diff(items, n_boot, rng)
        comparison.append(dict(arm=arm, students="all", splits=len({i[0] for i in items}), diff_f1=point, lo=lo, hi=hi))
        for student, its in per_student.items():
            p, low, high = boot_diff(its, n_boot, rng)
            comparison.append(
                dict(arm=arm, students=student, splits=len({i[0] for i in its}), diff_f1=p, lo=low, hi=high)
            )
    comparison = pd.DataFrame(comparison)
    if len(comparison):
        comparison.round(4).to_csv(results / "campaign_paired_vs_ce_base.csv", index=False)
    final = (
        students.groupby(["model", "arm"])
        .agg(
            splits=("seed", "nunique"),
            test_f1=("test_f1", "mean"),
            test_f1_sd=("test_f1", "std"),
            test_f1_tta=("test_f1_tta", "mean"),
            test_acc=("test_acc", "mean"),
            params_m=("params_m", "first"),
        )
        .round(4)
    )
    final.to_csv(results / "campaign_final_students.csv")
    teachers = (
        frame[frame.role == "c-teacher"]
        .groupby(["model", "arm"])
        .agg(
            splits=("seed", "nunique"),
            test_f1=("test_f1", "mean"),
            test_f1_tta=("test_f1_tta", "mean"),
            test_acc=("test_acc", "mean"),
        )
        .round(4)
    )
    teachers.to_csv(results / "campaign_teachers.csv")

    extra = ensembles(frame, students, store)
    if len(extra):
        extra.round(4).to_csv(results / "campaign_ensembles.csv", index=False)
    campaign_sultana()
    decisions = experiment / "decisions.json"
    lines = [
        "# Accuracy campaign",
        "",
        f"Runs: {len(frame)}; code `{ctx.code_sha[:12]}`; protocol in protocol.md; ledger.jsonl has every run.",
        "",
        "## Decisions (validation, splits s0+s1)",
        "```",
        decisions.read_text() if decisions.exists() else "none",
        "```",
        "## Teachers (test macro-F1, mean over splits)",
        teachers.to_markdown(),
        "## Students: final table (test macro-F1)",
        final.to_markdown(),
    ]
    if len(comparison):
        lines += [
            "## Paired difference vs CE with the baseline recipe (test macro-F1, 95% CI, groups resampled)",
            comparison.round(4).to_markdown(index=False),
        ]
    if len(extra):
        lines += ["## Ensembles", extra.groupby("what")[["test_f1", "best_single"]].mean().round(4).to_markdown()]
    (results / "campaign_summary.md").write_text("\n\n".join(lines))
    return final


def ensembles(frame: pd.DataFrame, students: pd.DataFrame, store: dict) -> pd.DataFrame:
    """Test macro-F1 of the teacher-pool ensemble and of per-arm student ensembles (mean TTA logits)."""
    pool_file = config.get().experiment / "teacher_pool.json"
    extra = []
    if pool_file.exists():
        pool = json.loads(pool_file.read_text())
        for seed in sorted(frame.seed.unique()):
            names = [f"T_{m}__{pool['recipes'][m]}_s{seed}" for m in pool["pool"]]
            members = [store[n] for n in names if n in store]
            if len(members) == len(pool["pool"]):
                y = members[0][0]["test_y"]
                logits = np.mean([m[0]["test_tta_logits"] for m in members], axis=0)
                extra.append(
                    dict(
                        what="teacher ensemble (tta)",
                        seed=seed,
                        test_f1=macro_f1(y, logits.argmax(1)),
                        best_single=max(m[1]["test_f1_tta"] for m in members),
                    )
                )
    for arm in students.arm.unique():
        for seed in sorted(students.seed.unique()):
            members = [store[r] for r in students[(students.arm == arm) & (students.seed == seed)].run]
            if len(members) >= 4:
                y = members[0][0]["test_y"]
                logits = np.mean([m[0]["test_tta_logits"] for m in members], axis=0)
                extra.append(
                    dict(
                        what=f"student ensemble {arm}",
                        seed=seed,
                        test_f1=macro_f1(y, logits.argmax(1)),
                        best_single=max(m[1]["test_f1_tta"] for m in members),
                    )
                )
    return pd.DataFrame(extra)


def campaign_sultana() -> pd.DataFrame | None:
    """Sultana transfer (whole photo and detector views) of the final teachers and students -> campaign_sultana.csv."""
    ctx = config.get()
    decisions, pool_file = ctx.experiment / "decisions.json", ctx.experiment / "teacher_pool.json"
    views_file = ctx.work_root / "sultana" / "views.csv"
    if not (decisions.exists() and pool_file.exists() and views_file.exists()):
        return None
    dec, pool = json.loads(decisions.read_text()), json.loads(pool_file.read_text())
    views = pd.read_csv(views_file)
    arms = []
    for model, recipe in pool["recipes"].items():
        arms += [(f"teacher {model}[{recipe}]", f"T_{model}__{recipe}_s{s}") for s in ctx.seeds]
    students = [k.split("/", 1)[1] for k in dec if k.startswith("student_recipe/")]
    kd_arm = dec.get("kd_variant", {}).get("chosen", "ce")  # e.g. 'kl_from_ens'; 'ce' = no KD arm in the final runs
    kind, who = kd_arm.split("_from_") if kd_arm != "ce" else (None, None)
    for student in students:
        best = dec[f"student_recipe/{student}"]["chosen"]
        for s in ctx.seeds:
            arms.append((f"{student} CE base", f"S_{student}_ce[base]_s{s}"))
            if best != "base":
                arms.append((f"{student} CE {best}", f"S_{student}_ce[{best}]_s{s}"))
            if kind is None:
                continue
            kd = [
                d.name
                for d in ctx.camp_root.glob(f"S_{student}_{kind}[[]{best}]_from_*_s{s}")
                if ("&" in d.name) == (who == "ens")
            ]
            if kd:
                label = "KD ens" if kd_arm == "kl_from_ens" else f"{kind.upper()} {who}"
                arms.append((f"{student} {label}", kd[0]))
    rows = []
    for arm, name in arms:
        path = ctx.camp_root / name / "outputs.npz"
        if not path.exists():
            continue
        with np.load(path) as d:
            if "sultana_logits" not in d:
                continue
            run_views = views.iloc[d["sultana_row"]].reset_index(drop=True)
            rows += [
                dict(arm=arm, **r)
                for r in sultana_row(d["sultana_logits"], run_views)
                if r["view"] in ("whole", "detmean")
            ]
    if not rows:
        return None
    table = (
        pd.DataFrame(rows)
        .groupby(["arm", "view"])
        .agg(
            auc=("auc", "mean"),
            acc05=("acc_at_0_5", "mean"),
            miss=("rotten_called_fresh", "mean"),
            acc_cv=("acc_cv_threshold", "mean"),
            n=("auc", "size"),
        )
        .round(3)
    )
    table.to_csv(ctx.results_root / "campaign_sultana.csv")
    return table
