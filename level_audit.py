"""Pick a diagnostic level by measuring its chance baseline.

RUN THIS BEFORE TRUSTING ANY RELIANCE NUMBER.

A level is only useful for this study if ignoring the instruction is actually
costly. That is an empirical property of the level, not something you can
infer from the number of objects: in a small room with a generous step limit,
a random walk reaches the target often enough that the shortcut is nearly
free, and LR comes out small whatever the agent learned.

Measured on this codebase (300 random-policy episodes each):

    level                        budget   chance
    GoToRedBall                  default  0.460
    GoToLocalS6N3                default  0.497   <- our first choice. bad.
    GoToLocalS7N5                default  0.457
    GoToLocalS8N5                default  0.447
    GoToLocalS8N7                default  0.440
    GoToLocal                    default  0.420
    GoToObjMaze                  default  0.107
    GoToLocalS8N7                     32  0.293
    GoToLocalS8N7                     20  0.200   <- what we use
    GoToLocalS8N7                     14  0.167
    GoToLocalS8N7                     10  0.113

Two things follow. The whole GoToLocal family is a poor diagnostic level at
default settings -- chance is around 0.45, so ignoring the instruction already
wins half the episodes. And adding distractors barely helps: S6N3 to S8N7
moves chance only 0.50 to 0.44. The step budget, not the object count, is the
difficulty knob, because the shortcut is "wander until you bump into
something" and that is cheap only when there is time to wander.

Usage:
    python level_audit.py                       # the default sweep
    python level_audit.py BabyAI-GoToLocal-v0   # specific levels
    python level_audit.py --budgets 64 32 20 10 # sweep budgets instead
"""
from __future__ import annotations

import argparse

import gymnasium as gym
import numpy as np

from modality.envs import build_vocab, make_env

LEVELS = [
    "BabyAI-GoToRedBall-v0",        # constant mission -> LR must come out ~0
    "BabyAI-GoToLocalS6N3-v0",
    "BabyAI-GoToLocalS7N5-v0",
    "BabyAI-GoToLocalS8N5-v0",
    "BabyAI-GoToLocalS8N7-v0",
    "BabyAI-GoToLocal-v0",
    "BabyAI-GoToObjMaze-v0",
]


def chance(env_id, budget=None, n_episodes=300, n_envs=8, seed=9000):
    vocab, pool = build_vocab(env_id, n_samples=150)
    envs = gym.vector.SyncVectorEnv([
        make_env(env_id, vocab, pool, seed=seed + i, step_budget=budget)
        for i in range(n_envs)])
    envs.reset(seed=[seed + i for i in range(n_envs)])
    rng = np.random.default_rng(0)
    n_act = envs.single_action_space.n
    succ, steps = [], 0
    while len(succ) < n_episodes and steps < 300_000:
        _, _, _, _, info = envs.step(rng.integers(0, n_act, size=n_envs))
        steps += n_envs
        if "episode" in info:
            m = np.asarray(info.get("_episode", np.ones(n_envs, bool)))
            for x in np.asarray(info["episode"]["r"])[m]:
                succ.append(float(x > 0))
    envs.close()
    return float(np.mean(succ[:n_episodes])), len(pool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("levels", nargs="*", default=None)
    ap.add_argument("--budgets", type=int, nargs="*", default=None,
                    help="sweep these step budgets on each level")
    ap.add_argument("--episodes", type=int, default=300)
    a = ap.parse_args()

    levels = a.levels or LEVELS
    budgets = a.budgets or [None]

    print(f"{'level':<32} {'budget':>7} {'chance':>8} {'headroom':>9} "
          f"{'missions':>9}")
    print("-" * 70)
    for lv in levels:
        for b in budgets:
            try:
                c, n_missions = chance(lv, budget=b, n_episodes=a.episodes)
                label = str(b) if b else "default"
                print(f"{lv:<32} {label:>7} {c:>8.3f} {1 - c:>9.3f} "
                      f"{n_missions:>9}")
            except Exception as e:  # noqa: BLE001
                print(f"{lv:<32}  failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
