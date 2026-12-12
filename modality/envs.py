"""BabyAI environment wrappers with per-modality ablation.

The whole diagnostic rests on being able to corrupt ONE modality at a time,
at evaluation time, without retraining. That is what these wrappers do.
"""
from __future__ import annotations

import gymnasium as gym
import minigrid  # noqa: F401  (registers the BabyAI levels)
import numpy as np

PAD, UNK = 0, 1

# Cardinality of each observation channel, from MiniGrid's own tables.
# vis_mode="random" must respect these or it indexes past the model's
# embedding tables and the forward pass crashes.
N_OBJ, N_COLOR, N_STATE = 11, 6, 3


# ---------------------------------------------------------------- vocabulary


def build_vocab(env_id: str, n_samples: int = 400, seed: int = 0):
    """Collect the mission vocabulary and a pool of real missions.

    The mission pool is what the "random" language ablation draws from:
    swapping in a *real but wrong* instruction is a fairer control than feeding
    noise, because the input stays in distribution.
    """
    env = gym.make(env_id)
    words, missions = {"<pad>": PAD, "<unk>": UNK}, set()
    for s in range(n_samples):
        obs, _ = env.reset(seed=seed * 100000 + s)
        missions.add(obs["mission"])
        for w in obs["mission"].split():
            if w not in words:
                words[w] = len(words)
    env.close()
    return words, sorted(missions)


def encode(mission: str, vocab: dict, max_len: int) -> np.ndarray:
    toks = [vocab.get(w, UNK) for w in mission.split()][:max_len]
    return np.array(toks + [PAD] * (max_len - len(toks)), dtype=np.int64)


# ----------------------------------------------------------------- ablations

LANG_MODES = ("normal", "blank", "random", "shuffled")
VIS_MODES = ("normal", "blank", "random")


class AblationWrapper(gym.Wrapper):
    """Corrupt the language and/or vision channel.

    The ablation is resampled at reset and held fixed for the whole episode: a
    mission that changed mid-episode would be noise, not a counterfactual.

    Language modes
      normal   : untouched
      blank    : all-PAD tokens (instruction removed)
      random   : a different real mission from the pool -- the main control,
                 since token statistics stay the same and only content changes
      shuffled : same tokens, order destroyed (bag-of-words vs. syntax)

    Vision modes
      normal   : untouched
      blank    : zeros
      random   : a random grid, sampled per channel within its own cardinality
    """

    def __init__(self, env, vocab, mission_pool, max_len=12,
                 lang_mode="normal", vis_mode="normal"):
        super().__init__(env)
        assert lang_mode in LANG_MODES and vis_mode in VIS_MODES
        self.vocab, self.pool, self.max_len = vocab, mission_pool, max_len
        self.lang_mode, self.vis_mode = lang_mode, vis_mode
        self._rng = np.random.default_rng(0)
        self._tokens = np.zeros(max_len, dtype=np.int64)
        img = env.observation_space["image"]
        self.observation_space = gym.spaces.Dict({
            "image": img,
            "tokens": gym.spaces.Box(0, len(vocab), (max_len,), dtype=np.int64),
        })

    # -- language is resampled once per episode --------------------------
    def _set_tokens(self, mission: str):
        if self.lang_mode == "blank":
            self._tokens = np.full(self.max_len, PAD, dtype=np.int64)
        elif self.lang_mode == "random":
            others = [m for m in self.pool if m != mission] or self.pool
            self._tokens = encode(others[self._rng.integers(len(others))],
                                  self.vocab, self.max_len)
        elif self.lang_mode == "shuffled":
            w = mission.split()
            self._rng.shuffle(w)
            self._tokens = encode(" ".join(w), self.vocab, self.max_len)
        else:
            self._tokens = encode(mission, self.vocab, self.max_len)

    def _obs(self, obs):
        img = obs["image"]
        if self.vis_mode == "blank":
            img = np.zeros_like(img)
        elif self.vis_mode == "random":
            # Per-channel bounds: object, colour and state have different
            # cardinalities, and one shared range indexes outside the model's
            # embedding tables.
            img = np.stack([
                self._rng.integers(0, N_OBJ, size=img.shape[:2]),
                self._rng.integers(0, N_COLOR, size=img.shape[:2]),
                self._rng.integers(0, N_STATE, size=img.shape[:2]),
            ], axis=-1).astype(img.dtype)
        return {"image": img, "tokens": self._tokens.copy()}

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self._rng = np.random.default_rng(seed + 7919)
        self._set_tokens(obs["mission"])
        info["mission"] = obs["mission"]
        return self._obs(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._obs(obs), r, term, trunc, info


# ------------------------------------------------------- difficulty controls


class NavActionsWrapper(gym.ActionWrapper):
    """Restrict the action space to left / right / forward.

    GoTo levels are pure navigation: pickup, drop, toggle and done cannot
    change the state there, so with the full 7-action space 4/7 of every
    exploratory action is wasted. Removing them is not a hint to the agent --
    it removes actions that are provably no-ops on these levels.

    Measured effect: success at 200k steps went from 0.21 to 0.94.

    Do NOT apply this to Pickup / Open / PutNext levels, which need those
    actions.
    """

    def __init__(self, env, n=3):
        super().__init__(env)
        self.n = n
        self.action_space = gym.spaces.Discrete(n)

    def action(self, a):
        return int(a)


class StepBudgetWrapper(gym.Wrapper):
    """Shorten the episode time limit.

    This is the difficulty knob that matters. The vision-only shortcut is
    "wander until you bump into some object", and it is cheap only when there
    is time to wander. Cutting the budget makes going straight to the named
    object -- which requires reading the instruction -- the only way to
    succeed, so the chance baseline falls and grounding starts to pay.

    Measured chance on GoToLocalS8N7: 0.440 at the default 64 steps,
    0.293 at 32, 0.200 at 20, 0.113 at 10.
    """

    def __init__(self, env, max_steps: int):
        super().__init__(env)
        self.budget = max_steps

    def reset(self, **kw):
        out = self.env.reset(**kw)
        self.env.unwrapped.max_steps = self.budget
        return out


class StrictGoToWrapper(gym.Wrapper):
    """End the episode when the agent tries to walk INTO a non-target object.

    Intervention 2, the reward-level one. BabyAI's GoToInstr.verify() has no
    failure branch -- reaching a wrong object returns "continue" and the
    episode carries on, so trying every object in turn costs only time. That
    is the shortcut's free lunch. This wrapper removes it: the agent gets one
    real attempt, so a blind policy's expected success falls toward 1/N.

    BabyAI already does this for doors (OpenInstr has a strict mode that
    returns "failure" on the wrong door) and simply did not extend it to
    GoTo. This is that extension, not a new idea.

    THE TRIGGER WAS CHOSEN BY MEASUREMENT -- do not loosen it casually.
    Per episode at a 20-step budget, under a random policy:

        any timestep facing a wrong object      2.04   far too aggressive
        newly faces a wrong object              1.24
        tries to walk into a wrong object       0.71   <- this one

    Objects are obstacles, so an agent sits facing one while it turns away,
    and every such timestep would fire a "facing" trigger. Requiring an
    attempted forward move means the agent chose to approach -- a deliberate
    act, not navigating past.

    penalty=0.0 ends the episode with no reward. A negative value punishes
    further; with terminate=False it is a cost without ending the episode,
    which is the softer variant to fall back on if hard termination stops
    the agent learning at all.
    """

    TARGET_TYPES = ("ball", "box", "key")
    FORWARD = 2

    def __init__(self, env, penalty: float = 0.0, terminate: bool = True):
        super().__init__(env)
        self.penalty = penalty
        self.terminate = terminate

    def _wrong_object_ahead(self) -> bool:
        u = self.env.unwrapped
        cell = u.grid.get(*u.front_pos)
        if cell is None or cell.type not in self.TARGET_TYPES:
            return False
        desc = getattr(getattr(u, "instrs", None), "desc", None)
        if desc is None:            # level without a single-object mission
            return False
        matches = (cell.type == desc.type
                   and (desc.color is None or cell.color == desc.color))
        return not matches

    def step(self, action):
        # Check BEFORE stepping: after the move the agent may have turned,
        # and front_pos would name a different cell.
        about_to_bump = (int(action) == self.FORWARD
                         and self._wrong_object_ahead())
        obs, r, term, trunc, info = self.env.step(action)
        if about_to_bump and not term:
            info["wrong_object"] = True
            if self.terminate:
                return obs, self.penalty, True, trunc, info
            return obs, r + self.penalty, term, trunc, info
        return obs, r, term, trunc, info


def needs_full_actions(env_id: str) -> bool:
    """True for levels where pickup/drop/toggle actually do something."""
    return "GoTo" not in env_id


def make_env(env_id, vocab, pool, max_len=12, lang_mode="normal",
             vis_mode="normal", seed=0, restrict_actions=True,
             step_budget=None, strict_goto=False, strict_penalty=0.0,
             strict_terminate=True):
    def thunk():
        env = gym.make(env_id)
        if restrict_actions and not needs_full_actions(env_id):
            env = NavActionsWrapper(env)
        if strict_goto:
            # Before the budget wrapper, so its reset still sets max_steps.
            env = StrictGoToWrapper(env, strict_penalty, strict_terminate)
        if step_budget:
            env = StepBudgetWrapper(env, step_budget)
        env = AblationWrapper(env, vocab, pool, max_len, lang_mode, vis_mode)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return env
    return thunk
