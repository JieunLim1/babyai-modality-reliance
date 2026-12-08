"""Multimodal actor-critic for BabyAI.

Vision  : 7x7x3 symbolic grid -> per-channel embeddings -> small CNN
Language: token ids -> embedding -> GRU -> one instruction vector
Fusion  : FiLM (the instruction modulates the conv feature maps) or concat.

The fusion choice is itself an experimental variable: FiLM gives language a
multiplicative path into the visual stream, concat only an additive one at the
end. Whether that changes how much the policy *uses* language is measurable.

Note on parameter counts: about 93% of the network is the final vision
projection, and only ~2% is the language pathway. That asymmetry is worth
knowing when you report results -- the language encoder is nowhere near
capacity-limited on a 15-token vocabulary, so under-use of language cannot be
blamed on model size.
"""
from __future__ import annotations

import torch
import torch.nn as nn

N_OBJ, N_COLOR, N_STATE = 11, 6, 3


def _init(layer, std=2 ** 0.5, bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias)
    return layer


class FiLM(nn.Module):
    """Feature-wise linear modulation: h <- gamma(instr) * h + beta(instr).

    Initialised to the identity (gamma = 1, beta = 0), which is the standard
    choice for training stability. Be aware of what it implies for this
    project: at step zero the instruction has exactly zero influence, so the
    agent begins as a pure vision network and has to learn language influence
    in from nothing. If you want to rule that out as the cause of low early
    LR, re-run with `identity_init=False` and compare the LR curve.
    """

    def __init__(self, instr_dim, n_channels, identity_init=True):
        super().__init__()
        self.gamma = nn.Linear(instr_dim, n_channels)
        self.beta = nn.Linear(instr_dim, n_channels)
        if identity_init:
            nn.init.zeros_(self.gamma.weight); nn.init.ones_(self.gamma.bias)
            nn.init.zeros_(self.beta.weight); nn.init.zeros_(self.beta.bias)
        else:
            nn.init.normal_(self.gamma.weight, std=0.02)
            nn.init.ones_(self.gamma.bias)
            nn.init.normal_(self.beta.weight, std=0.02)
            nn.init.zeros_(self.beta.bias)

    def forward(self, h, instr):
        g = self.gamma(instr).unsqueeze(-1).unsqueeze(-1)
        b = self.beta(instr).unsqueeze(-1).unsqueeze(-1)
        return h * g + b


class ActorCritic(nn.Module):
    def __init__(self, vocab_size, n_actions, instr_dim=64, fusion="film",
                 lang_encoder="gru", film_identity_init=True):
        super().__init__()
        assert fusion in ("film", "concat", "none")
        assert lang_encoder in ("gru", "mean")
        self.fusion = fusion
        self.lang_encoder = lang_encoder
        self.instr_dim = instr_dim

        # vision
        self.obj = nn.Embedding(N_OBJ, 8)
        self.col = nn.Embedding(N_COLOR, 4)
        self.sta = nn.Embedding(N_STATE, 4)
        self.conv1 = _init(nn.Conv2d(16, 32, 3, padding=1))
        self.conv2 = _init(nn.Conv2d(32, 64, 3, padding=1))
        # Flatten the full 7x7 map rather than pooling it. Pooling to 2x2
        # discards *where* the target is relative to the agent, which is the
        # one thing a GoTo policy needs; it made the task near-unlearnable.
        self.vis_proj = _init(nn.Linear(64 * 7 * 7, 256))

        # language
        self.word = nn.Embedding(vocab_size, 32, padding_idx=0)
        if lang_encoder == "gru":
            self.gru = nn.GRU(32, instr_dim, batch_first=True)
        else:
            # Order-free control. The pilot found that shuffling word order
            # costs nothing, which implies the GRU's sequence handling is
            # unused; this encoder makes that structural rather than learned.
            self.mean_proj = _init(nn.Linear(32, instr_dim))

        feat = 256 + (instr_dim if fusion == "concat" else 0)
        if fusion == "film":
            self.film1 = FiLM(instr_dim, 32, film_identity_init)
            self.film2 = FiLM(instr_dim, 64, film_identity_init)

        self.trunk = nn.Sequential(_init(nn.Linear(feat, 128)), nn.ReLU())
        self.actor = _init(nn.Linear(128, n_actions), std=0.01)
        self.critic = _init(nn.Linear(128, 1), std=1.0)

    def encode_instr(self, tokens):
        if self.fusion == "none":
            return torch.zeros(tokens.shape[0], self.instr_dim,
                               device=tokens.device)
        emb = self.word(tokens)
        if self.lang_encoder == "gru":
            _, h = self.gru(emb)
            return h.squeeze(0)
        mask = (tokens != 0).float().unsqueeze(-1)
        pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.mean_proj(pooled)

    def features(self, image, tokens):
        # image: (B, 7, 7, 3) long
        e = torch.cat([self.obj(image[..., 0]), self.col(image[..., 1]),
                       self.sta(image[..., 2])], dim=-1)      # B,7,7,16
        h = e.permute(0, 3, 1, 2)
        instr = self.encode_instr(tokens)

        h = torch.relu(self.conv1(h))
        if self.fusion == "film":
            h = self.film1(h, instr)
        h = torch.relu(self.conv2(h))
        if self.fusion == "film":
            h = self.film2(h, instr)
        h = torch.relu(self.vis_proj(h.flatten(1)))

        if self.fusion == "concat":
            h = torch.cat([h, instr], dim=-1)
        return self.trunk(h)

    def forward(self, image, tokens):
        z = self.features(image, tokens)
        return self.actor(z), self.critic(z).squeeze(-1)

    def act(self, image, tokens, action=None, deterministic=False):
        logits, value = self(image, tokens)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = logits.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value
