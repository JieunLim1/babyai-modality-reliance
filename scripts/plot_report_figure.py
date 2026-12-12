"""Two-panel report figure: LR vs training step, and LR vs success.

    python scripts/plot_report_figure.py --runs runs/interventions --out figures/interventions/report_lr.png
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze

CONDS = [("baseline", "baseline (λ=0)", "#555555"),
         ("align_lambda_0.5", "alignment λ=0.5", "#e08a3c"),
         ("align_lambda_1.0", "alignment λ=1.0", "#2a6f97")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/interventions")
    ap.add_argument("--out", default="figures/interventions/report_lr.png")
    a = ap.parse_args()
    w = analyze.per_seed(analyze.load(a.runs))
    w = w[w.step <= 500_000]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for c, label, col in CONDS:
        g = w[w.condition == c]
        steps, mu, lo, hi, sc = [], [], [], [], []
        for s, gs in g.groupby("step"):
            m, l, h = analyze.boot_ci(gs.LR)
            steps.append(s); mu.append(m); lo.append(l); hi.append(h)
            sc.append(gs.success.mean())
        n = g.seed.nunique()
        ax[0].plot(steps, mu, color=col, lw=1.8, label=f"{label} (n={n})")
        ax[0].fill_between(steps, lo, hi, color=col, alpha=.15)
        ax[1].plot(sc, mu, "o-", color=col, ms=3.5, lw=1.4, label=label)
    ax[0].axhline(0, color="k", lw=.5)
    ax[0].set_xlabel("environment steps"); ax[0].set_ylabel("Language Reliance")
    ax[0].set_title("Reliance over training (95% bootstrap CI over seeds)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].axhline(0, color="k", lw=.5)
    ax[1].set_xlabel("evaluation success at each checkpoint (seed mean)")
    ax[1].set_ylabel("Language Reliance")
    ax[1].set_title("Reliance at matched success")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
