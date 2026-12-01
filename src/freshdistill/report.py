"""Baseline report: calibrated test metrics, conformal sets, paired bootstrap KD effects, teacher-target diagnostics,
Sultana transfer by view and the background-swap probe. Writes CSV tables, figures and summary.md."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import softmax  # noqa: E402

from . import config  # noqa: E402
from .config import log  # noqa: E402
from .data import N_FOLDS  # noqa: E402
from .dataset import PROBE_COLORS  # noqa: E402
from .metrics import conformal, fit_temperature, macro_f1, metrics, sultana_row  # noqa: E402

CLEAN_SPLITS = (0, 1)  # test folds never used by any HPO
SULTANA_VIEWS = ("whole", "center", "det1", "detmean")


def arm_of(cfg: dict) -> str:
    """Readable arm name, e.g. 'mnv3_small KD-cf <- dinov2_vitb14 +bg'."""
    if cfg["role"] == "teacher":
        return f"teacher {cfg['model']}"
    tag = "CE" if cfg["mode"] == "ce" else f"KD-{cfg['targets']} <- {cfg['teacher']}"
    return f"{cfg['model']} {tag}{' +bg' if cfg['bg_prob'] else ''}"


def load_runs() -> list[tuple[dict, dict]]:
    """(meta, outputs) of every finished baseline teacher/student run."""
    runs = []
    for path in sorted(config.get().runs_root.glob("*/outputs.npz")):
        if not (path.parent / "meta.json").exists():  # interrupted between the two writes; rerun redoes it
            continue
        meta = json.loads((path.parent / "meta.json").read_text())
        if meta["config"]["role"] in ("teacher", "student"):
            runs.append((meta, dict(np.load(path))))
    return runs


def paired_bootstrap(keep: dict, arm_a: str, arm_b: str, subset, n_boot: int, rng) -> dict | None:
    """Mean per-split Δ macro-F1 (a - b) with a hierarchical bootstrap CI: test session groups are resampled
    within each split (same resample for both arms)."""
    seeds = sorted(s for (a, s) in keep if a == arm_a and (arm_b, s) in keep and (subset is None or s in subset))
    if not seeds:
        return None
    deltas, boot = [], np.zeros(n_boot)
    for s in seeds:
        da, db = keep[(arm_a, s)], keep[(arm_b, s)]
        y, g = da["test_y"], da["test_group"]
        pa, pb = da["test_logits"].argmax(1), db["test_logits"].argmax(1)
        deltas.append(macro_f1(y, pa) - macro_f1(y, pb))
        uniq = np.unique(g)
        members = [np.flatnonzero(g == u) for u in uniq]
        for b in range(n_boot):
            idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
            boot[b] += macro_f1(y[idx], pa[idx]) - macro_f1(y[idx], pb[idx])
    boot /= len(seeds)
    return dict(
        arm=arm_a,
        baseline=arm_b,
        splits=len(seeds),
        delta_f1=float(np.mean(deltas)),
        ci_low=float(np.percentile(boot, 2.5)),
        ci_high=float(np.percentile(boot, 97.5)),
        splits_improved=int(np.sum(np.array(deltas) > 0)),
    )


def report() -> pd.DataFrame | None:
    """Build every baseline table and figure in results/; returns the main table (None if no runs yet)."""
    ctx = config.get()
    results, n_boot = ctx.results_root, ctx.cfg["bootstrap_samples"]
    frame = pd.read_csv(ctx.work_root / "manifest.csv").set_index("crop_id")
    views = pd.read_csv(ctx.work_root / "sultana" / "views.csv")
    runs = load_runs()
    if not runs:
        log("No finished runs yet")
        return None
    rows, sultana_rows, bg_rows, keep = [], [], [], {}
    for meta, d in runs:
        cfg = meta["config"]
        arm = arm_of(cfg)
        temp = fit_temperature(d["val_logits"], d["val_y"])
        row = dict(
            arm=arm,
            name=cfg["name"],
            seed=cfg["seed"],
            model=cfg["model"],
            role=cfg["role"],
            mode=cfg["mode"],
            teacher=cfg["teacher"],
            targets=cfg["targets"],
            bg=bool(cfg["bg_prob"]),
            params_m=meta["params_m"],
            temperature=temp,
            **metrics(d["test_logits"], d["test_y"]),
        )
        calibrated = metrics(d["test_logits"], d["test_y"], temp)
        row.update({k + "_ts": v for k, v in calibrated.items() if k in ("ece15", "nll")})
        sets = conformal(
            d["cal_logits"], d["cal_y"], d["cal_group"], d["test_logits"], d["test_y"], d["test_group"], temp
        )
        row.update({k + "_a0.10": v for k, v in sets.items()})
        rows.append(row)
        keep[(arm, cfg["seed"])] = d
        if "sultana_logits" in d:
            sultana_views = views.iloc[d["sultana_row"]].reset_index(drop=True)
            sultana_rows += [
                dict(arm=arm, seed=cfg["seed"], **r) for r in sultana_row(d["sultana_logits"], sultana_views)
            ]
        if len(d.get("bg_crop_id", [])):
            y = frame.loc[d["bg_crop_id"], "class8"].to_numpy()
            orig = d["bg_orig_logits"].argmax(1)
            per_color = {c: d[f"bg_{c}_logits"].argmax(1) for c in PROBE_COLORS}
            f1s = {c: macro_f1(y, pred) for c, pred in per_color.items()}
            bg_rows.append(
                dict(
                    arm=arm,
                    seed=cfg["seed"],
                    crops=len(y),
                    f1_original=macro_f1(y, orig),
                    f1_swapped_mean=np.mean(list(f1s.values())),
                    f1_swapped_worst=min(f1s.values()),
                    worst_color=min(f1s, key=f1s.get),
                    flip_rate=np.mean([np.mean(pred != orig) for pred in per_color.values()]),
                    **{f"f1_{c}": v for c, v in f1s.items()},
                )
            )
    raw = pd.DataFrame(rows)
    raw.to_csv(results / "runs.csv", index=False)
    keys = [
        "f1_8",
        "acc8",
        "qwk",
        "stage_mae",
        "rotten_recall",
        "rotten_as_fresh",
        "ece15",
        "ece15_ts",
        "nll_ts",
        "coverage_a0.10",
        "set_size_a0.10",
        "rotten_miss_a0.10",
        "params_m",
    ]
    main = raw.groupby("arm")[keys].agg(["mean", "std", "count"])
    main.columns = ["_".join(c) for c in main.columns]
    main = main.sort_values("f1_8_mean", ascending=False)
    main.to_csv(results / "main.csv")

    rng = np.random.default_rng(0)

    def paired(arm_a, arm_b):
        """All splits, plus s0+s1 alone (their test folds never entered HPO)."""
        full = paired_bootstrap(keep, arm_a, arm_b, None, n_boot, rng)
        if full is None:
            return None
        clean = paired_bootstrap(keep, arm_a, arm_b, CLEAN_SPLITS, n_boot, rng)
        if clean is not None:
            full.update({f"{k}_s01": clean[k] for k in ("splits", "delta_f1", "ci_low", "ci_high")})
        return full

    comparisons = []
    for arm in sorted(raw.arm.unique()):
        model = arm.split(" ")[0]
        if " KD-" in arm:
            comparisons.append(paired(arm, f"{model} CE" + (" +bg" if arm.endswith("+bg") else "")))
        if arm.endswith(" +bg"):
            comparisons.append(paired(arm, arm[:-4]))
        if "KD-insample" in arm:
            comparisons.append(paired(arm.replace("KD-insample", "KD-cf"), arm))
    for teacher in raw[raw.role == "teacher"].model.unique():
        for student in raw[raw.role == "student"].model.unique():
            comparisons.append(paired(f"teacher {teacher}", f"{student} CE"))
    effects = pd.DataFrame([c for c in comparisons if c])
    effects.to_csv(results / "paired_effects.csv", index=False)

    gaps = kd_gaps(raw)
    gaps.to_csv(results / "kd_gap.csv", index=False)
    diag = teacher_target_diagnostics(runs, frame)
    if len(diag):
        diag.to_csv(results / "teacher_targets.csv")

    sultana = pd.DataFrame(sultana_rows)
    if len(sultana):
        sultana = sultana.groupby(["arm", "view"]).agg(["mean", "std"]).drop(columns="seed")
        sultana.columns = ["_".join(c) for c in sultana.columns]
        sultana.to_csv(results / "sultana.csv")
    bgprobe = pd.DataFrame(bg_rows)
    if len(bgprobe):
        numeric = bgprobe.drop(columns=["worst_color"]).groupby("arm").mean(numeric_only=True).drop(columns="seed")
        numeric["worst_color_mode"] = bgprobe.groupby("arm").worst_color.agg(lambda s: s.mode().iloc[0])
        bgprobe = numeric
        bgprobe.to_csv(results / "bgprobe.csv")
    figures(effects, sultana, keep)
    write_summary(main, effects, gaps, diag, sultana, bgprobe)
    return main


def kd_gaps(raw: pd.DataFrame) -> pd.DataFrame:
    """Share of the teacher-student F1 gap recovered by cross-fitted KD, per (student, teacher)."""
    gaps = []
    for (student, teacher), block in raw[(raw["mode"] == "kd") & (raw.targets == "cf") & ~raw.bg].groupby(
        ["model", "teacher"]
    ):
        ce = raw[(raw.arm == f"{student} CE")].set_index("seed").f1_8
        tf1 = raw[(raw.arm == f"teacher {teacher}")].set_index("seed").f1_8
        kd = block.set_index("seed").f1_8
        seeds = kd.index.intersection(ce.index).intersection(tf1.index)
        if len(seeds):
            gap = (tf1[seeds] - ce[seeds]).mean()
            gaps.append(
                dict(
                    student=student,
                    teacher=teacher,
                    splits=len(seeds),
                    teacher_f1=tf1[seeds].mean(),
                    student_ce_f1=ce[seeds].mean(),
                    student_kd_f1=kd[seeds].mean(),
                    teacher_gap=gap,
                    gap_recovered=(kd[seeds] - ce[seeds]).mean() / gap if gap > 0 else np.nan,
                )
            )
    return pd.DataFrame(gaps)


def teacher_target_diagnostics(runs: list[tuple[dict, dict]], frame: pd.DataFrame) -> pd.DataFrame:
    """Teacher targets on training crops: in-sample (teacher saw the crop) vs cross-fitted (it did not)."""
    ctx = config.get()
    diag = []
    for meta, d in runs:
        cfg = meta["config"]
        if cfg["role"] != "teacher":
            continue
        seed, teacher = cfg["seed"], cfg["model"]
        folds = [ctx.runs_root / f"T_{teacher}_s{seed}_f{k}" / "outputs.npz" for k in range(N_FOLDS)]
        if not all(p.exists() for p in folds):
            continue
        oof_logits, oof_ids = [], []
        for k, p in enumerate(folds):
            with np.load(p) as f:
                oof_logits.append(f[f"fold{k}_logits"])
                oof_ids.append(f[f"fold{k}_crop_id"])
        oof = pd.DataFrame(np.concatenate(oof_logits), index=np.concatenate(oof_ids))
        ins = pd.DataFrame(d["train_logits"], index=d["train_crop_id"]).loc[oof.index]
        y = frame.loc[oof.index, "class8"].to_numpy()
        kd_file = ctx.hpo_root / f"kd_{teacher}_s{seed}" / "summary.json"
        temp = json.loads(kd_file.read_text())["best"]["temp"] if kd_file.exists() else 2.0
        for kind, logits in (("in-sample", ins.to_numpy()), ("cross-fitted", oof.to_numpy())):
            for t in (1.0, temp):
                p = softmax(logits / t, axis=1)
                diag.append(
                    dict(
                        teacher=teacher,
                        seed=seed,
                        targets=kind,
                        temperature=t,
                        train_accuracy=float(np.mean(p.argmax(1) == y)),
                        mean_max_prob=float(p.max(1).mean()),
                        mean_entropy_bits=float(-(p * np.log2(np.clip(p, 1e-12, 1))).sum(1).mean()),
                        non_target_mass=float(1 - p[np.arange(len(y)), y].mean()),
                    )
                )
    diag = pd.DataFrame(diag)
    if len(diag):
        diag = diag.groupby(["teacher", "targets", "temperature"]).mean(numeric_only=True).drop(columns="seed")
    return diag


def figures(effects: pd.DataFrame, sultana: pd.DataFrame, keep: dict) -> None:
    """fig_kd_effect.png, fig_sultana_auc.png and fig_teacher_confidence.png."""
    ctx = config.get()
    results = ctx.results_root
    if len(effects):
        block = effects[effects.baseline.str.contains(" CE") & effects.arm.str.contains("KD-")]
        if len(block):
            fig, ax = plt.subplots(figsize=(7, 0.35 * len(block) + 1.2))
            ys = np.arange(len(block))
            err = [100 * (block.delta_f1 - block.ci_low), 100 * (block.ci_high - block.delta_f1)]
            ax.errorbar(100 * block.delta_f1, ys, xerr=err, fmt="o", color="#1f6f8b", capsize=3)
            ax.axvline(0, color=".4", lw=1)
            ax.set_yticks(ys, block.arm)
            ax.set_xlabel("Change in test macro-F1 vs the same student trained with CE (pp, 95% CI)")
            fig.savefig(results / "fig_kd_effect.png", bbox_inches="tight", dpi=150)
            plt.close(fig)
    if len(sultana):
        table = sultana["auc_mean"].unstack("view")
        table = table[[v for v in SULTANA_VIEWS if v in table]]
        fig, ax = plt.subplots(figsize=(8, 0.3 * len(table) + 1.5))
        table.plot.barh(ax=ax)
        ax.axvline(0.5, color=".4", lw=1, ls=":")
        ax.set_xlabel("Sultana ROC-AUC (rotten vs fresh), mean over splits")
        fig.savefig(results / "fig_sultana_auc.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
    teachers = sorted({a for a, s in keep if a.startswith("teacher ") and s == 0})
    if teachers:
        fig, axes = plt.subplots(ncols=len(teachers), figsize=(4.5 * len(teachers), 3.2), squeeze=False)
        for ax, arm in zip(axes[0], teachers):
            model = arm.split(" ")[1]
            ins = softmax(keep[(arm, 0)]["train_logits"], axis=1).max(1)
            oof = []
            for k in range(N_FOLDS):
                path = ctx.runs_root / f"T_{model}_s0_f{k}" / "outputs.npz"
                if path.exists():
                    with np.load(path) as f:
                        oof.append(softmax(f[f"fold{k}_logits"], axis=1).max(1))
            ax.hist(ins, bins=20, range=(0, 1), alpha=0.6, label="in-sample (v1)")
            if oof:
                ax.hist(np.concatenate(oof), bins=20, range=(0, 1), alpha=0.6, label="cross-fitted")
            ax.set(title=model, xlabel="Teacher max probability on training crops (T=1)")
            ax.legend(fontsize=8)
        fig.savefig(results / "fig_teacher_confidence.png", bbox_inches="tight", dpi=150)
        plt.close(fig)


def write_summary(main, effects, gaps, diag, sultana, bgprobe) -> None:
    """Markdown summary of all baseline tables (results/summary.md)."""
    ctx = config.get()

    def pct(x):
        return f"{100 * x:.1f}"

    lines = ["# FreshDistill v2: automatic summary", ""]
    audit = ctx.work_root / "crop_audit.json"
    if audit.exists():
        a = json.loads(audit.read_text())
        lines += [
            f"- Data: {a['images']} photos, {a['crops']} crops; {a['exif_rotated_images']} photos carry an EXIF "
            f"rotation ({a['crops_from_exif_rotated_images']} crops were mis-cropped in v1).",
            "",
        ]
    lines += [
        "## Test macro-F1 (mean ± std over splits)",
        "",
        "| arm | F1 | QWK | rotten→fresh | ECE (TS) | params (M) | splits |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, r in main.iterrows():
        std = r.f1_8_std if r.f1_8_count > 1 else 0
        lines.append(
            f"| {arm} | {pct(r.f1_8_mean)} ± {pct(std)} | {r.qwk_mean:.3f} | {pct(r.rotten_as_fresh_mean)}% | "
            f"{pct(r.ece15_ts_mean)}% | {r.params_m_mean:.1f} | {int(r.f1_8_count)} |"
        )
    if len(effects):
        lines += [
            "",
            "## Paired effects (Δ macro-F1, pp, 95% hierarchical-bootstrap CI)",
            "",
            "Model hyperparameters were tuned on s0's training folds, which are the test folds of s2–s4. "
            "The s0+s1 columns use only splits whose test folds never entered HPO.",
            "",
            "| arm | vs | Δ all splits | CI | splits improved | Δ s0+s1 | CI s0+s1 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in effects.to_dict("records"):
            clean = (
                f"{100 * r['delta_f1_s01']:+.1f} | [{100 * r['ci_low_s01']:+.1f}, {100 * r['ci_high_s01']:+.1f}]"
                if pd.notna(r.get("delta_f1_s01"))
                else "– | –"
            )
            lines.append(
                f"| {r['arm']} | {r['baseline']} | {100 * r['delta_f1']:+.1f} | [{100 * r['ci_low']:+.1f}, "
                f"{100 * r['ci_high']:+.1f}] | {r['splits_improved']}/{r['splits']} | {clean} |"
            )
    if len(gaps):
        lines += ["", "## Teacher–student gap recovered by cross-fitted KD", "", gaps.round(3).to_markdown(index=False)]
    if len(diag):
        lines += ["", "## Teacher targets on training crops", "", diag.round(3).to_markdown()]
    if len(sultana):
        cols = ["auc_mean", "acc_at_0_5_mean", "acc_cv_threshold_mean", "rotten_called_fresh_mean"]
        lines += [
            "",
            "## Sultana (binary rotten vs fresh, 400 photos, no training on Sultana)",
            "",
            sultana[cols].round(3).to_markdown(),
        ]
    if len(bgprobe):
        cols = ["crops", "f1_original", "f1_swapped_mean", "f1_swapped_worst", "worst_color_mode", "flip_rate"]
        lines += [
            "",
            "## Background-swap probe (solid-background test crops)",
            "",
            bgprobe[cols].round(3).to_markdown(),
        ]
    (ctx.results_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
