"""One command: train, measure modality reliance, plot.

    python run_diagnostic.py --name main --steps 500000

Writes runs/<name>/{final.pt, history.json, diagnostic.json} and
figures/<name>_diagnostic.png

Run level_audit.py FIRST. A reliance number is meaningless without the
level's measured chance baseline to read it against.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modality.ppo import Config, train
from modality.evaluate import diagnose


def reliance_over_training(run_dir, n_episodes=200):
    """H2: when during training does language reliance appear?"""
    pts = []
    for p in sorted(glob.glob(f"{run_dir}/ckpt_*.pt"),
                    key=lambda s: int(re.findall(r"\d+", os.path.basename(s))[0])):
        step = int(re.findall(r"\d+", os.path.basename(p))[0])
        d = diagnose(p, n_episodes=n_episodes, verbose=False)
        pts.append({"step": step, "success": d["normal"]["success"],
                    "LR": d["LR_random"], "VR": d["VR_blank"]})
        print(f"  step {step:>7}  success {pts[-1]['success']:.3f} "
              f"LR {pts[-1]['LR']:+.3f}  VR {pts[-1]['VR']:+.3f}", flush=True)
    return pts


def plot(diag, curve, history, name, out="figures"):
    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    ax[0].plot([r["step"] for r in history], [r["success"] for r in history],
               lw=1.8)
    ax[0].set_title("Training success rate")
    ax[0].set_xlabel("env steps"); ax[0].set_ylabel("success")
    ax[0].grid(alpha=.3)

    names = ["normal", "lang_shuffled", "lang_blank", "lang_random",
             "vis_random", "vis_blank"]
    vals = [diag[n]["success"] for n in names]
    errs = [diag[n]["stderr"] for n in names]
    colors = ["#2a6f97"] + ["#e08a3c"] * 3 + ["#9b5de5"] * 2
    ax[1].bar(range(len(names)), vals, yerr=errs, color=colors, capsize=3)
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax[1].set_title("Success under ablation")
    ax[1].grid(alpha=.3, axis="y")

    if curve:
        s = [c["step"] for c in curve]
        ax[2].plot(s, [c["success"] for c in curve], "o-", label="success")
        ax[2].plot(s, [c["LR"] for c in curve], "s-", label="Language Reliance")
        ax[2].plot(s, [c["VR"] for c in curve], "^-", label="Vision Reliance")
        ax[2].axhline(0, color="k", lw=.6)
        ax[2].set_title("Does reliance track performance?")
        ax[2].set_xlabel("env steps"); ax[2].legend(fontsize=8)
        ax[2].grid(alpha=.3)

    fig.suptitle(f"Modality reliance diagnostic — {name}", fontsize=12)
    fig.tight_layout()
    path = f"{out}/{name}_diagnostic.png"
    fig.savefig(path, dpi=140)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="BabyAI-GoToLocalS8N7-v0")
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--name", default="run0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=20,
                    help="episode step limit; lower prices out the shortcut. "
                         "0 uses the level's own default.")
    ap.add_argument("--fusion", default="film",
                    choices=["film", "concat", "none"])
    ap.add_argument("--lang-encoder", default="gru", choices=["gru", "mean"],
                    help="'mean' removes word order entirely -- the control "
                         "for the bag-of-words finding")
    ap.add_argument("--film-random-init", action="store_true",
                    help="start FiLM with small random weights instead of the "
                         "identity, so language has influence from step zero")
    ap.add_argument("--train-lang", default="normal",
                    choices=["normal", "blank"],
                    help="'blank' trains without language: the vision-only "
                         "ceiling control")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()

    run_dir = f"runs/{a.name}"
    if not a.skip_train:
        train(Config(env_id=a.env, total_steps=a.steps, out_dir=run_dir,
                     seed=a.seed, fusion=a.fusion,
                     lang_encoder=a.lang_encoder,
                     film_identity_init=not a.film_random_init,
                     train_lang_mode=a.train_lang,
                     step_budget=a.budget or None,
                     checkpoint_every=max(a.steps // 4, 1), log_every=20))

    print("\n== final diagnostic ==")
    diag = diagnose(f"{run_dir}/final.pt", n_episodes=a.episodes)
    print("\n== reliance over training ==")
    curve = reliance_over_training(run_dir)
    history = json.load(open(f"{run_dir}/history.json"))

    json.dump({"final": diag, "curve": curve},
              open(f"{run_dir}/diagnostic.json", "w"), indent=2)
    print("\nfigure:", plot(diag, curve, history, a.name))


if __name__ == "__main__":
    main()
