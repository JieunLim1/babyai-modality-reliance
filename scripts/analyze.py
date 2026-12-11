"""Aggregate run CSVs into figures and a results table.

    python scripts/analyze.py --runs runs/interventions --out figures/interventions

Per condition: mean and 95% bootstrap CI (over seeds) of success, LR
(normal - lang_random), VR (normal - vis_blank) and held-out success (if a
`heldout` eval_condition is present in the CSVs).

With few seeds the bootstrap CI is wide and optimistic; read it with that in
mind. Differences from the baseline smaller than 0.05 are flagged: one
within-run binomial SE at 400 episodes is ~0.025.
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THRESH = 0.05
N_BOOT = 10_000


def load(runs_dir):
    paths = glob.glob(f"{runs_dir}/*/results.csv") or [f"{runs_dir}/all_results.csv"]
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def per_seed(df):
    """One row per (condition, seed, step) with success / LR / VR / heldout."""
    w = df.pivot_table(index=["condition", "seed", "step"],
                       columns="eval_condition", values="success").reset_index()
    w["LR"] = w["normal"] - w["lang_random"]
    w["VR"] = w["normal"] - w["vis_blank"]
    if "heldout" not in w:
        w["heldout"] = np.nan
    return w.rename(columns={"normal": "success"})


def boot_ci(x, rng=None):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = rng or np.random.default_rng(0)
    means = rng.choice(x, (N_BOOT, len(x))).mean(1)
    return x.mean(), *np.percentile(means, [2.5, 97.5])


def final_rows(w):
    return w.loc[w.groupby(["condition", "seed"])["step"].idxmax()]


def table(w, baseline="baseline"):
    fin = final_rows(w)
    rows = []
    for c, g in fin.groupby("condition", sort=False):
        r = {"condition": c, "n_seeds": len(g), "final_step": int(g.step.max())}
        for m in ("success", "LR", "VR", "heldout"):
            mean, lo, hi = boot_ci(g[m])
            r.update({m: mean, f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(r)
    t = pd.DataFrame(rows)
    if baseline in set(t.condition):
        b = t[t.condition == baseline].iloc[0]
        for m in ("success", "LR", "VR", "heldout"):
            d = t[m] - b[m]
            t[f"d_{m}"] = d
            t[f"{m}_meaningful"] = (d.abs() >= THRESH) | (t.condition == baseline)
    return t


def to_markdown(t):
    lines = ["| condition | seeds | step | success | LR | VR | held-out |",
             "|---|---|---|---|---|---|---|"]
    def cell(r, m):
        if np.isnan(r[m]):
            return "n/a"
        s = f"{r[m]:.3f} [{r[m+'_lo']:.3f}, {r[m+'_hi']:.3f}]"
        if f"{m}_meaningful" in r and not r[f"{m}_meaningful"]:
            s += " †"
        return s
    for _, r in t.iterrows():
        lines.append(f"| {r.condition} | {r.n_seeds} | {r.final_step} | "
                     + " | ".join(cell(r, m) for m in
                                  ("success", "LR", "VR", "heldout")) + " |")
    lines += ["", f"† |difference from baseline| < {THRESH}: not meaningful "
              "(binomial SE ≈ 0.025 at 400 episodes). Brackets: 95% bootstrap "
              "CI over seeds."]
    return "\n".join(lines)


def fig_reliance(w, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for i, (m, title) in enumerate([("LR", "Language Reliance"),
                                    ("VR", "Vision Reliance")]):
        for c, g in w.groupby("condition", sort=False):
            steps, mu, lo, hi = [], [], [], []
            for s, gs in g.groupby("step"):
                a, l, h = boot_ci(gs[m]); steps.append(s)
                mu.append(a); lo.append(l); hi.append(h)
            ax[i].plot(steps, mu, label=c, lw=1.6)
            ax[i].fill_between(steps, lo, hi, alpha=.15)
        ax[i].axhline(0, color="k", lw=.5)
        ax[i].set_title(title); ax[i].set_xlabel("env steps")
        ax[i].grid(alpha=.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_bars(t, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(t))
    for a, (m, title) in zip(ax, [("success", "Final success"),
                                  ("LR", "Final Language Reliance"),
                                  ("heldout", "Held-out success")]):
        err = np.array([t[m] - t[m + "_lo"], t[m + "_hi"] - t[m]])
        a.bar(x, t[m].fillna(0), yerr=np.nan_to_num(err), capsize=3,
              color="#2a6f97")
        a.set_xticks(x); a.set_xticklabels(t.condition, rotation=40,
                                            ha="right", fontsize=8)
        a.set_title(title + ("" if t[m].notna().any() else " (n/a)"))
        a.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/interventions")
    ap.add_argument("--out", default="figures/interventions")
    ap.add_argument("--baseline", default="baseline")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    w = per_seed(load(a.runs))
    t = table(w, a.baseline)
    t.to_csv(f"{a.out}/results_table.csv", index=False)
    open(f"{a.out}/results_table.md", "w").write(to_markdown(t) + "\n")
    fig_reliance(w, f"{a.out}/reliance_vs_step.png")
    fig_bars(t, f"{a.out}/final_bars.png")
    print(to_markdown(t)); print("wrote", a.out)


if __name__ == "__main__":
    main()
