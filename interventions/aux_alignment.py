"""Level 3: instruction-alignment auxiliary loss.

A small MLP classifies "does this instruction match this observation /
trajectory?" from the policy's OWN fused features, `net.features(img, tokens)`
(CNN -> FiLM(GRU(instruction)) -> trunk). Positives use the true instruction,
negatives a mismatched real one (see negatives.py). Because the head reads the
shared representation, its gradient flows into the vision encoder, the
language encoder and FiLM -- that is the whole point.

Plugs into modality.ppo.train via `extra_losses=`; build with `build_hook`,
which returns None for lambda_align = 0 so the baseline code path is untouched.

Notes on semantics
  * Segments: gymnasium 1.x uses NEXT_STEP autoreset, so the buffer index
    after one flagged `done` is the dummy reset step and the index after THAT
    starts a new episode. Segments are cut accordingly.
  * aux_mode="trajectory": negatives are assigned per segment (one instruction
    per episode) and features are mean-pooled over the segment's steps that are
    present in the current minibatch (minibatches are random subsets of steps,
    so this is a subsample-pool, not the full episode).
  * aux_success_only: keep only steps of segments that finished inside the
    rollout with positive reward. Segments cut by the rollout boundary have an
    unknown outcome and are dropped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from modality.envs import build_vocab
from .negatives import NegativeSampler


@dataclass
class AlignConfig:
    lambda_align: float = 0.0
    neg_ratio: float = 0.5
    aux_mode: str = "timestep"          # "timestep" | "trajectory"
    aux_success_only: bool = False
    hidden: int = 128


class AlignHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, z):
        return self.mlp(z).squeeze(-1)


def segment_info(rollout):
    """Per flat step: segment id, whether the segment finished, whether it
    succeeded. Flat index = t * n_envs + e."""
    T, E = rollout["n_steps"], rollout["n_envs"]
    done = rollout["done"].numpy() > 0.5                         # (T, E)
    rew = rollout["rew"].numpy()
    start = np.zeros((T, E), dtype=bool)
    start[1:] = done[:-1]                     # NEXT_STEP autoreset, see above
    local = np.cumsum(start, axis=0)
    seg = local + np.arange(E)[None, :] * (T + 1)               # unique ids
    n = (T + 1) * E
    ended = np.zeros(n, dtype=bool)
    ended[seg[done]] = True
    ended[seg[-1][rollout["next_done"].numpy() > 0.5]] = True
    won = np.zeros(n, dtype=bool)
    won[seg[rew > 0]] = True
    seg = seg.reshape(-1)
    return seg, (ended & won)[seg]


class AlignmentAux:
    def __init__(self, cfg: AlignConfig, vocab, pool, max_len, feat_dim,
                 seed=0):
        assert cfg.aux_mode in ("timestep", "trajectory")
        self.cfg = cfg
        # Build the head without touching the global RNG, so that the shared
        # network's initialisation and PPO's shuffling are identical to a
        # baseline run with the same seed.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20_011 + seed)
            self.head = AlignHead(feat_dim, cfg.hidden)
        self.sampler = NegativeSampler(vocab, pool, max_len, cfg.neg_ratio,
                                       seed)
        self._cache_key, self._cache = None, None

    def parameters(self):
        return self.head.parameters()

    def _segments(self, rollout):
        if self._cache_key != rollout["update"]:
            self._cache = segment_info(rollout)
            self._cache_key = rollout["update"]
        return self._cache

    def __call__(self, net, mb, rollout):
        seg_all, win_all = self._segments(rollout)
        mb = np.asarray(mb)
        img, tok = rollout["img"][mb], rollout["tok"][mb]
        seg = torch.as_tensor(seg_all[mb])
        if self.cfg.aux_success_only:
            keep = torch.as_tensor(win_all[mb])
            if not keep.any():
                return torch.zeros(()), {"aux_loss": None,
                                         "aux_accuracy": None}
            img, tok, seg = img[keep], tok[keep], seg[keep]

        if self.cfg.aux_mode == "timestep":
            cand, is_neg = self.sampler.sample(tok)
            z = net.features(img, cand)
        else:
            useg, inv = torch.unique(seg, return_inverse=True)
            first = torch.zeros(len(useg), dtype=torch.long).scatter_(
                0, inv.flip(0), torch.arange(len(inv)).flip(0))
            cand_seg, is_neg_seg = self.sampler.sample(tok[first])
            z = net.features(img, cand_seg[inv])
            pooled = torch.zeros(len(useg), z.shape[1]).index_add_(0, inv, z)
            z = pooled / torch.bincount(inv, minlength=len(useg))[:, None]
            is_neg = is_neg_seg

        label = (~is_neg).float()
        logit = self.head(z)
        bce = F.binary_cross_entropy_with_logits(logit, label)
        with torch.no_grad():
            acc = ((logit > 0).float() == label).float().mean().item()
        return self.cfg.lambda_align * bce, {"aux_loss": bce.item(),
                                             "aux_accuracy": acc}


def build_hook(cfg: AlignConfig, env_id: str, seed: int, max_len: int = 12,
               feat_dim: int = 128):
    """None when lambda_align == 0 (exact baseline); else the hook for
    `modality.ppo.train(cfg, extra_losses=hook)`."""
    if cfg.lambda_align <= 0:
        return None
    vocab, pool = build_vocab(env_id, seed=seed)
    return AlignmentAux(cfg, vocab, pool, max_len, feat_dim, seed)
