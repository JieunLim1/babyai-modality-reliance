"""Aggregate diagnostic runs across seeds, and plot the budget sweep.

    python aggregate.py                     # table for every run in runs/
    python aggregate.py --plot              # + figures/aggregate.png
    python aggregate.py --sweep b           # + the budget-sweep figure for
                                            #   configs whose name starts "b"

Run names are grouped by stripping a trailing "_s<N>", so

    main, main_s1, main_s2   -> one configuration, three seeds

Every reported value is a mean over seeds with an ACROSS-SEED standard error.
That is the number that matters: the per-run binomial error bars that
run_diagnostic.py plots say nothing about run-to-run variance, which in RL is
usually larger. Two nominally identical runs in this project gave LR of 0.153
and 0.19, so a difference smaller than about 0.04 is not evidence of anything.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

CONDITIONS = ["normal", "lang_shuffled", "lang_blank", "lang_random",
              "vis_random", "vis_blank"]
DERIVED = ["LR_random", "LR_blank", "VR_blank", "VR_random"]


def config_name(run_dir: str) -> str:
    """main_s1 -> main ; nolang -> nolang ; b20_s2 -> b20"""
    return re.sub(r"_s\d+$", "", os.path.basename(run_dir.rstrip("/")))


def read_cfg(run_dir: str) -> dict:
    """Pull the training config out of the checkpoint, if it is still there.

    Checkpoints are gitignored, so this quietly returns {} on a fresh clone --
    the table still works, it just cannot show the budget or the level.
    """
    for fname in ("final.pt", *sorted(glob.glob(f"{run_dir}/ckpt_*.pt"))):
        path = fname if os.path.isabs(fname) else f"{run_dir}/{fname}"
        if not os.path.exists(path):
            continue
        try:
            import torch
            return torch.load(path, map_location="cpu",
                              weights_only=False).get("cfg", {})
        except Exception:  # noqa: BLE001
            return {}
    return {}


def collect(root="runs"):
    runs = defaultdict(list)
    for p in sorted(glob.glob(f"{root}/*/diagnostic.json")):
        run_dir = os.path.dirname(p)
        with open(p) as f:
            d = json.load(f)
        runs[config_name(run_dir)].append({"dir": run_dir, "diag": d["final"],
                                           "curve": d.get("curve", [])})
    return runs


def summarise(entries):
    """Mean and across-seed standard error for each condition."""
    out = {"n_seeds": len(entries)}
    for key in CONDITIONS:
        vals = [e["diag"][key]["success"] for e in entries if key in e["diag"]]
        if vals:
            out[key] = (float(np.mean(vals)),
                        float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                        if len(vals) > 1 else float("nan"))
    for key in DERIVED:
        vals = [e["diag"][key] for e in entries if key in e["diag"]]
        if vals:
            out[key] = (float(np.mean(vals)),
                        float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                        if len(vals) > 1 else float("nan"))
    return out


def fmt(pair):
    if pair is None:
        return "     --     "
    m, se = pair
    return f"{m:.3f}" + (f" ±{se:.3f}" if se == se else "  (1 seed)")


def print_table(runs, summaries):
    print(f"\n{'config':<14} {'n':>2}  {'budget':>7}  " +
          "  ".join(f"{c:>14}" for c in ["normal", "lang_random",
                                         "vis_random", "LR_random"]))
    print("-" * 92)
    for name in sorted(summaries):
        s = summaries[name]
        cfg = read_cfg(runs[name][0]["dir"])
        budget = cfg.get("step_budget")
        blabel = str(budget) if budget else ("default" if cfg else "?")
        row = "  ".join(fmt(s.get(c)) for c in
                        ["normal", "lang_random", "vis_random", "LR_random"])
        print(f"{name:<14} {s['n_seeds']:>2}  {blabel:>7}  {row}")

    print("\nFull condition means (across-seed ± SE):")
    print(f"\n{'config':<14} " + "  ".join(f"{c:>14}" for c in CONDITIONS))
    print("-" * 104)
    for name in sorted(summaries):
        s = summaries[name]
        print(f"{name:<14} " +
              "  ".join(fmt(s.get(c)) for c in CONDITIONS))


def language_worth(summaries, baseline="main", control="nolang"):
    """The cleanest estimate of what language is worth.

    LR measures the drop under a WRONG instruction, which is inflated: a wrong
    instruction actively misleads. The honest number is how much better the
    language-using agent is than a policy trained without language at all.
    """
    if baseline not in summaries or control not in summaries:
        return
    b = summaries[baseline]["normal"][0]
    c = summaries[control]["normal"][0]
    print(f"\n{'=' * 60}\nWhat language is actually worth\n{'=' * 60}")
    print(f"  baseline (with language)        {b:.3f}")
    print(f"  vision-only ceiling ({control:<8})   {c:.3f}")
    print(f"  --> language contributes        {b - c:+.3f}")
    print("\n  Report this beside LR, not instead of it: LR stays the cheap "
          "diagnostic\n  (no retraining), this is the clean estimate.")


def plot_conditions(summaries, out="figures/aggregate.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(out), exist_ok=True)
    names = sorted(summaries)
    x = np.arange(len(CONDITIONS))
    width = 0.8 / max(len(names), 1)

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, name in enumerate(names):
        s = summaries[name]
        vals = [s.get(c, (np.nan, np.nan))[0] for c in CONDITIONS]
        errs = [s.get(c, (np.nan, np.nan))[1] for c in CONDITIONS]
        errs = [0 if e != e else e for e in errs]
        ax.bar(x + i * width, vals, width, yerr=errs, capsize=3,
               label=f"{name} (n={s['n_seeds']})")
    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels(CONDITIONS, rotation=25, ha="right")
    ax.set_ylabel("success rate")
    ax.set_title("Success under ablation — across-seed mean ± SE")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    return out


def plot_sweep(runs, summaries, prefix, out="figures/budget_sweep.png"):
    """H3: does pricing out the shortcut raise language reliance?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = []
    for name in summaries:
        if not name.startswith(prefix):
            continue
        cfg = read_cfg(runs[name][0]["dir"])
        budget = cfg.get("step_budget")
        if budget is None:
            m = re.search(r"(\d+)", name)
            budget = int(m.group(1)) if m else None
        if budget is None:
            continue
        s = summaries[name]
        pts.append({"budget": budget,
                    "success": s["normal"][0],
                    "LR": s.get("LR_random", (np.nan, np.nan))[0],
                    "LR_se": s.get("LR_random", (np.nan, np.nan))[1],
                    "n": s["n_seeds"]})
    if not pts:
        print(f"\n(no runs named {prefix}* with a recoverable budget — "
              "skipping the sweep plot)")
        return None
    pts.sort(key=lambda p: p["budget"])

    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    b = [p["budget"] for p in pts]

    ax[0].plot(b, [p["success"] for p in pts], "o-", label="success")
    ax[0].set_xlabel("episode step budget"); ax[0].set_ylabel("success rate")
    ax[0].set_title("Success vs. step budget")
    ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)

    errs = [0 if p["LR_se"] != p["LR_se"] else p["LR_se"] for p in pts]
    ax[1].errorbar(b, [p["LR"] for p in pts], yerr=errs, fmt="s-", capsize=3,
                   color="#e08a3c")
    ax[1].axhline(0, color="k", lw=.6)
    ax[1].set_xlabel("episode step budget")
    ax[1].set_ylabel("Language Reliance")
    ax[1].set_title("H3: does a tighter budget raise language reliance?")
    ax[1].grid(alpha=.3)

    fig.suptitle("Budget sweep — across-seed mean ± SE", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--sweep", default=None,
                    help="name prefix of the budget-sweep runs, e.g. 'b'")
    ap.add_argument("--baseline", default="main")
    ap.add_argument("--control", default="nolang")
    a = ap.parse_args()

    runs = collect(a.root)
    if not runs:
        print(f"no diagnostic.json found under {a.root}/")
        return
    summaries = {name: summarise(entries) for name, entries in runs.items()}

    print_table(runs, summaries)
    language_worth(summaries, a.baseline, a.control)

    single = [n for n, s in summaries.items() if s["n_seeds"] < 3]
    if single:
        print(f"\nNOTE: fewer than 3 seeds for: {', '.join(sorted(single))}.")
        print("Run-to-run spread on this project is about 0.04 in LR, so "
              "treat those as provisional.")

    if a.plot:
        print("\nfigure:", plot_conditions(summaries))
    if a.sweep:
        p = plot_sweep(runs, summaries, a.sweep)
        if p:
            print("figure:", p)


if __name__ == "__main__":
    main()