"""Experiment grid: conditions x seeds, parallel, resumable.

    python scripts/run_interventions.py --phase sweep --jobs 3
    python scripts/run_interventions.py --phase final --lambda-final 0.5 --jobs 3
    python scripts/run_interventions.py --conditions baseline align_lambda_0.5 \
        --seeds 0 --total-steps 100000          # quick smoke run

Each run lives in <out>/<condition>_s<seed>/ and is "done" once its
results.csv exists (written atomically after training + evaluation), so
re-running the same command skips finished runs and redoes interrupted ones
from scratch. <out>/all_results.csv is rebuilt from the per-run CSVs.

CSV columns: run_id, condition, seed, step, eval_condition, success, se,
n_episodes.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import multiprocessing as mp
import os
import re
import sys
from dataclasses import dataclass, asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

COLUMNS = ["run_id", "condition", "seed", "step", "eval_condition",
           "success", "se", "n_episodes"]
EVAL_CONDITIONS = {"normal": ("normal", "normal"),
                   "lang_random": ("random", "normal"),   # instruction replaced
                   "vis_blank": ("normal", "blank")}      # observation replaced
CHECKPOINT_EVERY = 50_000

# name -> (total_steps, lambda_align)
CONDITIONS = {
    "baseline": (500_000, 0.0),
    "long_baseline_2x": (1_000_000, 0.0),
    "long_baseline_4x": (2_000_000, 0.0),
    "align_lambda_0.1": (500_000, 0.1),
    "align_lambda_0.5": (500_000, 0.5),
    "align_lambda_1.0": (500_000, 1.0),
}


@dataclass
class Run:
    condition: str
    seed: int
    total_steps: int
    lambda_align: float
    out_root: str
    neg_ratio: float = 0.5
    aux_mode: str = "timestep"
    aux_success_only: bool = False
    n_episodes: int = 400

    @property
    def run_id(self):
        return f"{self.condition}_s{self.seed}"

    @property
    def dir(self):
        return os.path.join(self.out_root, self.run_id)

    @property
    def results_path(self):
        return os.path.join(self.dir, "results.csv")


def is_done(run: Run) -> bool:
    return os.path.exists(run.results_path)


def plan_runs(conditions, seeds, out_root, steps_override=None, **kw):
    runs = []
    for c in conditions:
        steps, lam = CONDITIONS[c]
        if steps_override:                      # keep 1x/2x/4x proportions
            steps = int(steps_override * steps / 500_000)
        for s in seeds:
            runs.append(Run(c, s, steps, lam, out_root, **kw))
    return runs


def execute_run(run: Run):
    """Train one run, then evaluate every checkpoint. Runs in a worker."""
    import torch
    from interventions.aux_alignment import AlignConfig, build_hook
    from modality.evaluate import build_vocab, load, run_condition
    from modality.ppo import Config, train

    os.makedirs(run.dir, exist_ok=True)
    cfg = Config(total_steps=run.total_steps, seed=run.seed, out_dir=run.dir,
                 checkpoint_every=CHECKPOINT_EVERY, num_threads=1)
    hook = build_hook(AlignConfig(run.lambda_align, run.neg_ratio,
                                  run.aux_mode, run.aux_success_only),
                      cfg.env_id, cfg.seed, cfg.max_len)
    json.dump({"run": asdict(run), "cfg": asdict(cfg)},
              open(f"{run.dir}/config.json", "w"), indent=2)
    train(cfg, extra_losses=hook)

    rows, seen = [], set()
    ckpts = glob.glob(f"{run.dir}/ckpt_*.pt") + [f"{run.dir}/final.pt"]
    for path in ckpts:
        net, vocab, c = load(path)
        step = torch.load(path, weights_only=False)["step"]
        if step in seen:
            continue
        seen.add(step)
        _, pool = build_vocab(c["env_id"], seed=c["seed"])
        for name, (lang, vis) in EVAL_CONDITIONS.items():
            m, se = run_condition(net, vocab, pool, c, lang, vis,
                                  n_episodes=run.n_episodes)
            rows.append([run.run_id, run.condition, run.seed, step, name,
                         m, se, run.n_episodes])
    rows.sort(key=lambda r: (r[3], r[4]))
    tmp = run.results_path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLUMNS); w.writerows(rows)
    os.replace(tmp, run.results_path)           # atomic: marks the run done
    return run.run_id


def _worker(run):
    return execute_run(run)


def execute(runs, jobs=3, worker=_worker):
    pending = [r for r in runs if not is_done(r)]
    print(f"{len(runs) - len(pending)} done, {len(pending)} to run", flush=True)
    if jobs <= 1 or len(pending) <= 1:
        for r in pending:
            print("finished", worker(r), flush=True)
    else:
        with mp.get_context("spawn").Pool(jobs, maxtasksperchild=1) as pool:
            for rid in pool.imap_unordered(worker, pending):
                print("finished", rid, flush=True)
    return pending


def merge(out_root):
    rows = []
    for p in sorted(glob.glob(f"{out_root}/*/results.csv")):
        with open(p) as f:
            rows += list(csv.DictReader(f))
    path = os.path.join(out_root, "all_results.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS); w.writeheader(); w.writerows(rows)
    return path, len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sweep", "final"], default="sweep")
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS))
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--lambda-final", type=float,
                    help="chosen lambda for --phase final (0.1, 0.5 or 1.0)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default="runs/interventions")
    ap.add_argument("--total-steps", type=int,
                    help="1x-baseline step count override (smoke tests); "
                         "2x/4x scale proportionally")
    ap.add_argument("--neg-ratio", type=float, default=0.5)
    ap.add_argument("--aux-mode", choices=["timestep", "trajectory"],
                    default="timestep")
    ap.add_argument("--aux-success-only", action="store_true")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    if a.phase == "final" and not a.conditions:
        if a.lambda_final is None:
            ap.error("--phase final needs --lambda-final or --conditions")
        a.conditions = ["baseline", f"align_lambda_{a.lambda_final}"]
    conditions = a.conditions or list(CONDITIONS)
    seeds = a.seeds or (list(range(5)) if a.phase == "final" else [0, 1, 2])
    runs = plan_runs(conditions, seeds, a.out, a.total_steps,
                     neg_ratio=a.neg_ratio, aux_mode=a.aux_mode,
                     aux_success_only=a.aux_success_only,
                     n_episodes=a.episodes)
    if a.dry_run:
        for r in runs:
            print(("done " if is_done(r) else "todo ") + r.run_id,
                  r.total_steps, r.lambda_align)
        return
    os.makedirs(a.out, exist_ok=True)
    execute(runs, a.jobs)
    print("merged", *merge(a.out))


if __name__ == "__main__":
    main()
