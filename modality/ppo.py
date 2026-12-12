"""PPO for BabyAI with multimodal observations (single file, CleanRL style).

Written by hand rather than taken from a library because the interventions
modify the PPO objective and the episode reward, which is awkward inside
someone else's trainer.

A note on reward: BabyAI is NOT binary. Reaching the target returns
    1 - 0.9 * (steps taken / step limit)
and everything else returns 0. So mean return and success rate are different
quantities -- success rate here means "fraction of episodes with positive
return". The time term also rewards speed, which independently favours
heading straight for the nearest object: the reward function itself tilts
toward the shortcut this project measures.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .envs import build_vocab, make_env
from .model import ActorCritic


@dataclass
class Config:
    env_id: str = "BabyAI-GoToLocalS8N7-v0"
    total_steps: int = 500_000
    n_envs: int = 8
    n_steps: int = 128          # rollout length per environment
    lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    n_minibatches: int = 4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # --- architecture -----------------------------------------------------
    fusion: str = "film"              # film | concat | none
    lang_encoder: str = "gru"         # gru | mean  (mean = order-free control)
    film_identity_init: bool = True

    # --- difficulty and controls -----------------------------------------
    step_budget: int | None = 20      # None = the level's own default
    train_lang_mode: str = "normal"   # "blank" = the no-language control

    # --- intervention 2: strict GoTo --------------------------------------
    # Defaults reproduce the baseline exactly; never change that.
    strict_goto: bool = False
    strict_penalty: float = 0.0
    strict_terminate: bool = True     # False = cost without ending the episode

    # --- bookkeeping ------------------------------------------------------
    seed: int = 0
    max_len: int = 12
    out_dir: str = "runs/default"
    checkpoint_every: int = 125_000
    log_every: int = 20
    num_threads: int | None = None   # None = all cores (previous behaviour)


def train(cfg: Config, extra_losses=None):
    """`extra_losses`: optional hook, called once per minibatch as
    `extra_losses(net, mb, rollout) -> (loss_tensor, log_dict)`; the returned
    loss is added to the PPO loss. It must expose `.parameters()` so they are
    optimised too. With `extra_losses=None` this function is unchanged."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(cfg.num_threads or max(1, os.cpu_count() or 1))
    os.makedirs(cfg.out_dir, exist_ok=True)

    vocab, pool = build_vocab(cfg.env_id, seed=cfg.seed)
    envs = gym.vector.SyncVectorEnv([
        make_env(cfg.env_id, vocab, pool, cfg.max_len,
                 lang_mode=cfg.train_lang_mode, seed=cfg.seed * 1000 + i,
                 step_budget=cfg.step_budget,
                 strict_goto=cfg.strict_goto,
                 strict_penalty=cfg.strict_penalty,
                 strict_terminate=cfg.strict_terminate)
        for i in range(cfg.n_envs)
    ])
    n_actions = envs.single_action_space.n
    net = ActorCritic(len(vocab), n_actions, fusion=cfg.fusion,
                      lang_encoder=cfg.lang_encoder,
                      film_identity_init=cfg.film_identity_init)
    params = list(net.parameters())
    if extra_losses is not None:
        params += list(extra_losses.parameters())
    opt = optim.Adam(params, lr=cfg.lr, eps=1e-5)

    batch = cfg.n_envs * cfg.n_steps
    mb_size = batch // cfg.n_minibatches
    n_updates = cfg.total_steps // batch

    img_shape = envs.single_observation_space["image"].shape
    b_img = torch.zeros((cfg.n_steps, cfg.n_envs, *img_shape), dtype=torch.long)
    b_tok = torch.zeros((cfg.n_steps, cfg.n_envs, cfg.max_len), dtype=torch.long)
    b_act = torch.zeros((cfg.n_steps, cfg.n_envs), dtype=torch.long)
    b_logp = torch.zeros((cfg.n_steps, cfg.n_envs))
    b_rew = torch.zeros((cfg.n_steps, cfg.n_envs))
    b_done = torch.zeros((cfg.n_steps, cfg.n_envs))
    b_val = torch.zeros((cfg.n_steps, cfg.n_envs))

    obs, _ = envs.reset(seed=cfg.seed)
    img = torch.as_tensor(obs["image"], dtype=torch.long)
    tok = torch.as_tensor(obs["tokens"], dtype=torch.long)
    done = torch.zeros(cfg.n_envs)

    successes, returns, history = [], [], []
    gstep, t0 = 0, time.time()

    for update in range(1, n_updates + 1):
        frac = 1.0 - (update - 1.0) / n_updates
        opt.param_groups[0]["lr"] = frac * cfg.lr

        for t in range(cfg.n_steps):
            gstep += cfg.n_envs
            b_img[t], b_tok[t], b_done[t] = img, tok, done
            with torch.no_grad():
                a, lp, _, v = net.act(img, tok)
            b_act[t], b_logp[t], b_val[t] = a, lp, v

            obs, r, term, trunc, info = envs.step(a.numpy())
            b_rew[t] = torch.as_tensor(r, dtype=torch.float32)
            done = torch.as_tensor(np.logical_or(term, trunc),
                                   dtype=torch.float32)
            img = torch.as_tensor(obs["image"], dtype=torch.long)
            tok = torch.as_tensor(obs["tokens"], dtype=torch.long)

            # Only environments flagged by the mask actually finished this
            # step. Without it every still-running environment contributes a
            # spurious zero and the success rate collapses.
            if "episode" in info:
                mask = np.asarray(info.get("_episode",
                                           np.ones(cfg.n_envs, dtype=bool)))
                for x in np.asarray(info["episode"]["r"])[mask]:
                    returns.append(float(x))
                    successes.append(float(x > 0))

        with torch.no_grad():
            next_val = net(img, tok)[1]
            adv = torch.zeros_like(b_rew)
            last = 0.0
            for t in reversed(range(cfg.n_steps)):
                nonterm = 1.0 - (done if t == cfg.n_steps - 1 else b_done[t + 1])
                nv = next_val if t == cfg.n_steps - 1 else b_val[t + 1]
                delta = b_rew[t] + cfg.gamma * nv * nonterm - b_val[t]
                last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                adv[t] = last
            ret = adv + b_val

        f_img = b_img.reshape(batch, *img_shape)
        f_tok = b_tok.reshape(batch, cfg.max_len)
        f_act = b_act.reshape(batch)
        f_logp = b_logp.reshape(batch)
        f_adv = adv.reshape(batch)
        f_ret = ret.reshape(batch)

        idx = np.arange(batch)
        ent_log, kl_log, aux_logs = [], [], []
        rollout = None
        if extra_losses is not None:
            rollout = dict(img=f_img, tok=f_tok, rew=b_rew, done=b_done,
                           next_done=done, n_steps=cfg.n_steps,
                           n_envs=cfg.n_envs, update=update)
        for _ in range(cfg.epochs):
            np.random.shuffle(idx)
            for s in range(0, batch, mb_size):
                mb = idx[s:s + mb_size]
                _, newlp, ent, val = net.act(f_img[mb], f_tok[mb], f_act[mb])
                ratio = (newlp - f_logp[mb]).exp()
                madv = f_adv[mb]
                madv = (madv - madv.mean()) / (madv.std() + 1e-8)
                pg = torch.max(
                    -madv * ratio,
                    -madv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                vloss = 0.5 * ((val - f_ret[mb]) ** 2).mean()
                loss = pg - cfg.ent_coef * ent.mean() + cfg.vf_coef * vloss
                if extra_losses is not None:
                    aux, aux_log = extra_losses(net, mb, rollout)
                    loss = loss + aux
                    aux_logs.append(aux_log)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                ent_log.append(ent.mean().item())
                with torch.no_grad():
                    kl_log.append(
                        ((ratio - 1) - (newlp - f_logp[mb])).mean().item())

        if update % cfg.log_every == 0 or update == n_updates:
            sr = float(np.mean(successes[-200:])) if successes else 0.0
            rec = {"step": gstep, "success": sr,
                   "return": float(np.mean(returns[-200:])) if returns else 0.0,
                   "entropy": float(np.mean(ent_log)),
                   "approx_kl": float(np.mean(kl_log)),
                   "fps": int(gstep / (time.time() - t0))}
            for k in sorted({k for d in aux_logs for k in d}):
                v = [d[k] for d in aux_logs if d.get(k) is not None]
                if v:
                    rec[k] = float(np.mean(v))
            history.append(rec)
            # Entropy is logged on purpose: a small policy can collapse to a
            # single action within a few dozen updates, and the success curve
            # alone will not tell you that is what happened.
            print(f"[{cfg.out_dir}] step {gstep:>7} success {sr:.3f} "
                  f"ent {rec['entropy']:.3f} fps {rec['fps']}", flush=True)

        if gstep % cfg.checkpoint_every < batch:
            torch.save({"model": net.state_dict(), "vocab": vocab,
                        "cfg": asdict(cfg), "step": gstep},
                       f"{cfg.out_dir}/ckpt_{gstep}.pt")

    torch.save({"model": net.state_dict(), "vocab": vocab,
                "cfg": asdict(cfg), "step": gstep}, f"{cfg.out_dir}/final.pt")
    with open(f"{cfg.out_dir}/history.json", "w") as f:
        json.dump(history, f, indent=2)
    envs.close()
    return history
