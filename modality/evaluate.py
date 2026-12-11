"""Modality-reliance evaluation.

Load a trained policy, run it under each ablation condition on an identical
set of held-out seeds, and report:

    Language Reliance  LR = success(normal) - success(language destroyed)
    Vision   Reliance  VR = success(normal) - success(vision destroyed)

Episode seeds are shared across conditions, so differences come from the
ablation and not from drawing easier layouts.

Read both against the level's MEASURED chance baseline (level_audit.py), not
against an assumed 1/N. On a small room with a generous step limit a random
walk reaches the target often enough that the shortcut is nearly free, and LR
comes out small no matter what the agent learned.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from .envs import build_vocab, make_env
from .model import ActorCritic

CONDITIONS = {
    "normal":          dict(lang_mode="normal",   vis_mode="normal"),
    "lang_random":     dict(lang_mode="random",   vis_mode="normal"),
    "lang_blank":      dict(lang_mode="blank",    vis_mode="normal"),
    "lang_shuffled":   dict(lang_mode="shuffled", vis_mode="normal"),
    "vis_blank":       dict(lang_mode="normal",   vis_mode="blank"),
    "vis_random":      dict(lang_mode="normal",   vis_mode="random"),
}


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    vocab = ck["vocab"]
    # Infer the action count from the checkpoint itself rather than from the
    # raw environment: training may have restricted the action space.
    n_actions = ck["model"]["actor.bias"].shape[0]
    net = ActorCritic(len(vocab), n_actions,
                      fusion=cfg.get("fusion", "film"),
                      lang_encoder=cfg.get("lang_encoder", "gru"))
    net.load_state_dict(ck["model"])
    net.eval()
    return net, vocab, cfg


@torch.no_grad()
def run_condition(net, vocab, pool, cfg, lang_mode, vis_mode,
                  n_episodes=300, base_seed=10_000, deterministic=False):
    n_envs = 8
    envs = gym.vector.SyncVectorEnv([
        make_env(cfg["env_id"], vocab, pool, cfg["max_len"],
                 lang_mode=lang_mode, vis_mode=vis_mode,
                 seed=base_seed + i,
                 step_budget=cfg.get("step_budget"),
                 strict_goto=cfg.get("strict_goto", False),
                 strict_penalty=cfg.get("strict_penalty", 0.0),
                 strict_terminate=cfg.get("strict_terminate", True))
        for i in range(n_envs)
    ])
    obs, _ = envs.reset(seed=[base_seed + i for i in range(n_envs)])
    img = torch.as_tensor(obs["image"], dtype=torch.long)
    tok = torch.as_tensor(obs["tokens"], dtype=torch.long)
    succ = []
    while len(succ) < n_episodes:
        a, _, _, _ = net.act(img, tok, deterministic=deterministic)
        obs, r, term, trunc, info = envs.step(a.numpy())
        img = torch.as_tensor(obs["image"], dtype=torch.long)
        tok = torch.as_tensor(obs["tokens"], dtype=torch.long)
        if "episode" in info:
            # Same masking bug as in the trainer: without this every
            # still-running environment counts as a failure on every step,
            # and the reported success rate collapses (we saw 0.163 reported
            # where the true value was 0.943).
            mask = np.asarray(info.get("_episode",
                                       np.ones(n_envs, dtype=bool)))
            for x in np.asarray(info["episode"]["r"])[mask]:
                succ.append(float(x > 0))
    envs.close()
    s = np.array(succ[:n_episodes])
    # Binomial standard error. Note this is WITHIN-run only -- it says nothing
    # about variance across seeds, which in RL is usually much larger.
    return float(s.mean()), float(np.sqrt(s.mean() * (1 - s.mean()) / len(s)))


def diagnose(ckpt_path, n_episodes=300, deterministic=False, verbose=True,
             override_cfg=None):
    """Evaluate a trained policy under every ablation condition.

    override_cfg changes the EVALUATION environment without retraining. That
    is what makes the intervention-2 viability check cheap: take the existing
    baseline, evaluate it under strict GoTo, and see whether a grounded policy
    survives the rule before spending an hour of training runs on it.
    """
    net, vocab, cfg = load(ckpt_path)
    if override_cfg:
        cfg = {**cfg, **override_cfg}
    _, pool = build_vocab(cfg["env_id"], seed=cfg["seed"])
    out = {}
    for name, kw in CONDITIONS.items():
        m, se = run_condition(net, vocab, pool, cfg,
                              n_episodes=n_episodes,
                              deterministic=deterministic, **kw)
        out[name] = {"success": m, "stderr": se}
        if verbose:
            print(f"  {name:<14} {m:.3f} ± {se:.3f}")

    out["LR_random"] = out["normal"]["success"] - out["lang_random"]["success"]
    out["LR_blank"] = out["normal"]["success"] - out["lang_blank"]["success"]
    out["VR_blank"] = out["normal"]["success"] - out["vis_blank"]["success"]
    out["VR_random"] = out["normal"]["success"] - out["vis_random"]["success"]

    if verbose:
        print(f"  --> Language Reliance (random swap) = {out['LR_random']:+.3f}"
              "   <- report this one")
        print(f"  --> Language Reliance (blank)       = {out['LR_blank']:+.3f}")
        print(f"  --> Vision   Reliance (blank)       = {out['VR_blank']:+.3f}"
              "   <- upper bound")
        print(f"  --> Vision   Reliance (random grid) = {out['VR_random']:+.3f}")
    return out
