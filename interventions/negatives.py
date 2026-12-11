"""Mismatched-instruction sampling for the alignment loss.

A negative is always a REAL, well-formed instruction: either another row of
the batch (an instruction that belongs to a different episode) or, when no row
in the batch has a different target, a draw from the full mission pool.
"Different" means the (colour, object type) target differs. The article
("a" / "the") is irrelevant, so 'go to a red ball' is never a negative for
'go to the red ball'.
"""
from __future__ import annotations

import numpy as np
import torch

from modality.envs import PAD, encode


def id_to_word(vocab: dict) -> dict:
    return {i: w for w, i in vocab.items()}


def parse_target(tokens, id2word) -> tuple[str, str]:
    """(colour, type) from one token row: the last two non-PAD words."""
    words = [id2word[int(t)] for t in tokens if int(t) != PAD]
    if len(words) < 2:
        raise ValueError(f"cannot parse target from {words}")
    return words[-2], words[-1]


class NegativeSampler:
    def __init__(self, vocab: dict, pool: list[str], max_len: int,
                 neg_ratio: float = 0.5, seed: int = 0):
        self.id2word = id_to_word(vocab)
        self.max_len = max_len
        self.neg_ratio = neg_ratio
        # Own generator: sampling negatives must not consume the global RNG
        # that PPO's minibatch shuffling uses, or lambda_align = 0 could not
        # reproduce the baseline.
        self.gen = torch.Generator().manual_seed(10_007 + seed)
        self.pool_tokens = torch.as_tensor(
            np.stack([encode(m, vocab, max_len) for m in pool]),
            dtype=torch.long)
        self._keys = {}
        self.pool_keys = self._keys_of(self.pool_tokens)

    def _keys_of(self, tokens: torch.Tensor) -> torch.Tensor:
        out = []
        for row in tokens.tolist():
            tgt = parse_target(row, self.id2word)
            out.append(self._keys.setdefault(tgt, len(self._keys)))
        return torch.as_tensor(out, dtype=torch.long)

    def sample(self, tokens: torch.Tensor, n_neg: int | None = None):
        """Return (new_tokens, is_neg) for a (B, L) token batch."""
        B = tokens.shape[0]
        keys = self._keys_of(tokens)
        if n_neg is None:
            n_neg = int(round(self.neg_ratio * B))
        is_neg = torch.zeros(B, dtype=torch.bool)
        out = tokens.clone()
        if n_neg <= 0:
            return out, is_neg
        rows = torch.randperm(B, generator=self.gen)[:n_neg]
        valid = keys[rows][:, None] != keys[None, :]            # (n_neg, B)
        for j, r in enumerate(rows.tolist()):
            if valid[j].any():
                c = torch.multinomial(valid[j].float(), 1,
                                      generator=self.gen).item()
                out[r] = tokens[c]
            else:                                   # batch has no alternative
                ok = (self.pool_keys != keys[r]).nonzero().squeeze(-1)
                c = ok[torch.randint(len(ok), (1,), generator=self.gen)].item()
                out[r] = self.pool_tokens[c]
            is_neg[r] = True
        return out, is_neg
