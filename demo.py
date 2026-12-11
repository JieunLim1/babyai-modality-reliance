"""Render side-by-side GIFs of the agent acting, for slides and the demo.

Each GIF puts two policies (or one policy under two instructions) in the SAME
room from the SAME seed, so the only thing that differs is the thing named in
the caption. Writes to report/figures/.

Usage, from the repository root:

    python make_demo_gifs.py                 # all three comparisons
    python make_demo_gifs.py --only training
    python make_demo_gifs.py --only swap
    python make_demo_gifs.py --only budget

Requires runs/main/final.pt. The budget comparison also needs runs/b40 and
runs/b10. Everything else is generated here -- the "before training" panel is
a randomly initialised network, so no early checkpoint is needed.
"""
from __future__ import annotations

import argparse, contextlib, io, pathlib
import numpy as np, torch, gymnasium as gym
import matplotlib
from PIL import Image, ImageDraw, ImageFont

from modality import envs as E
from modality.envs import build_vocab
from modality.evaluate import load
from modality.model import ActorCritic

OUT = pathlib.Path("report/figures")
FONT_DIR = pathlib.Path(matplotlib.get_data_path()) / "fonts/ttf"
F_REG = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 15)
F_BOLD = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 17)
F_SMALL = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 13)


def fit(text, max_w, bold=True, size=17, floor=9):
    # Shrink until the string fits the canvas; captions vary a lot in length.
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    while size > floor:
        f = ImageFont.truetype(str(FONT_DIR / name), size)
        if f.getlength(text) <= max_w:
            return f
        size -= 1
    return ImageFont.truetype(str(FONT_DIR / name), floor)

PANEL = 288          # render size per panel, px
PAD = 14
HEAD = 58            # header strip per panel
FOOT = 34            # footer strip per panel
HOLD_END = 8         # frames to hold on the final state
MS_PER_FRAME = 420


@contextlib.contextmanager
def quiet():
    # MiniGrid prints a benign "Sampling rejected" line on placement retries.
    with contextlib.redirect_stdout(io.StringIO()):
        yield


# --------------------------------------------------------------- environment
def single_env(cfg, vocab, pool, lang_mode="normal", render=True,
               step_budget="inherit"):
    env = gym.make(cfg["env_id"], render_mode="rgb_array" if render else None)
    if not E.needs_full_actions(cfg["env_id"]):
        env = E.NavActionsWrapper(env)
    budget = cfg.get("step_budget") if step_budget == "inherit" else step_budget
    if budget:
        env = E.StepBudgetWrapper(env, budget)
    return E.AblationWrapper(env, vocab, pool, cfg["max_len"], lang_mode, "normal")


@torch.no_grad()
def rollout(env, net, seed, inv, render=True):
    obs, info = env.reset(seed=seed)
    frames = [env.render()] if render else []
    out = dict(true=info["mission"],
               seen=" ".join(inv[int(t)] for t in obs["tokens"] if int(t) != E.PAD))
    done, ret = False, 0.0
    while not done:
        a, _, _, _ = net.act(
            torch.as_tensor(obs["image"][None], dtype=torch.long),
            torch.as_tensor(obs["tokens"][None], dtype=torch.long),
            deterministic=True)
        obs, r, term, trunc, _ = env.step(int(a[0]))
        if render:
            frames.append(env.render())
        ret += r
        done = term or trunc
    out.update(frames=frames, success=ret > 0, steps=len(frames) - 1)
    return out


# ------------------------------------------------------------------ drawing
def _panel(frame, label, sub, step, total, success, done):
    """One captioned panel: header (label + instruction), render, footer."""
    img = Image.new("RGB", (PANEL, HEAD + PANEL + FOOT), "white")
    d = ImageDraw.Draw(img)
    d.text((PANEL // 2, 13), label, font=fit(label, PANEL - 10),
           fill="#1a1a1a", anchor="mm")
    sub = f'"{sub}"'
    d.text((PANEL // 2, 36), sub, font=fit(sub, PANEL - 10, bold=False, size=13),
           fill="#4878a8", anchor="mm")
    img.paste(Image.fromarray(frame).resize((PANEL, PANEL), Image.NEAREST), (0, HEAD))
    y = HEAD + PANEL + FOOT // 2
    d.text((10, y), f"step {step}/{total}", font=F_SMALL, fill="#777", anchor="lm")
    if done:
        ok = bool(success)
        d.text((PANEL - 10, y), "reached the target" if ok else "did not reach it",
               font=F_SMALL, fill="#2e7d32" if ok else "#b85450", anchor="rm")
    return img


def write_gif(path, left, right, title, note):
    """Two rollouts side by side. The shorter one freezes on its last frame."""
    n = max(len(left["frames"]), len(right["frames"]))
    TITLE, NOTE = 40, 30
    W = PAD * 3 + PANEL * 2
    H = TITLE + HEAD + PANEL + FOOT + NOTE
    out = []
    for i in range(n + HOLD_END):
        k = min(i, n - 1)
        canvas = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(canvas)
        d.text((W // 2, TITLE // 2), title, font=fit(title, W - 20),
               fill="#1a1a1a", anchor="mm")
        for side, r in ((0, left), (1, right)):
            j = min(k, len(r["frames"]) - 1)
            canvas.paste(
                _panel(r["frames"][j], r["label"], r["seen"], j, r["steps"],
                       r["success"], j >= len(r["frames"]) - 1),
                (PAD + side * (PANEL + PAD), TITLE))
        d.text((W // 2, H - NOTE // 2), note, font=fit(note, W - 20, bold=False, size=13),
               fill="#777", anchor="mm")
        out.append(canvas)
    out[0].save(path, save_all=True, append_images=out[1:],
                duration=MS_PER_FRAME, loop=0, optimize=True)
    print(f"  wrote {path}  ({len(out)} frames)")


# ------------------------------------------------------------- comparisons
def find_seed(test, lo=30_000, hi=30_200, forced=None):
    if forced is not None:
        return forced
    with quiet():
        for s in range(lo, hi):
            if test(s):
                return s
    return None


def cmp_training(cfg, vocab, pool, inv, net, n_actions, forced=None):
    """Before vs after training. 'Before' is a randomly initialised network."""
    raw = ActorCritic(len(vocab), n_actions,
                      fusion=cfg.get("fusion", "film"),
                      lang_encoder=cfg.get("lang_encoder", "gru"))
    raw.eval()
    e = single_env(cfg, vocab, pool, render=False)
    seed = find_seed(lambda s: rollout(e, net, s, inv, False)["success"]
                     and not rollout(e, raw, s, inv, False)["success"], forced=forced)
    e.close()
    seed = seed if seed is not None else 30_000
    with quiet():
        ev = single_env(cfg, vocab, pool)
        a = rollout(ev, raw, seed, inv); ev.close()
        ev = single_env(cfg, vocab, pool)
        b = rollout(ev, net, seed, inv); ev.close()
    a["label"] = "before training (0 steps)"
    b["label"] = f"after training ({cfg['total_steps']//1000}k steps)"
    write_gif(OUT / "demo_before_after_training.gif", a, b,
              f'goal: "{b["true"]}"   —   same room, seed {seed}',
              "untrained policy spins and wanders; trained policy heads for an object")


def cmp_swap(cfg, vocab, pool, inv, net, forced=None):
    """Same trained policy, real instruction vs a swapped one."""
    en = single_env(cfg, vocab, pool, "normal", render=False)
    es = single_env(cfg, vocab, pool, "random", render=False)
    seed = find_seed(lambda s: rollout(en, net, s, inv, False)["success"]
                     and not rollout(es, net, s, inv, False)["success"], forced=forced)
    en.close(); es.close()
    seed = seed if seed is not None else 30_000
    with quiet():
        ev = single_env(cfg, vocab, pool, "normal"); a = rollout(ev, net, seed, inv); ev.close()
        ev = single_env(cfg, vocab, pool, "random"); b = rollout(ev, net, seed, inv); ev.close()
    a["label"] = "real instruction"
    b["label"] = "instruction swapped"
    write_gif(OUT / "demo_instruction_swap.gif", a, b,
              f'goal: "{a["true"]}"   —   policy frozen, only the instruction differs',
              "one episode, selected to illustrate; across episodes the swap costs 0.149 success")


def cmp_budget(vocab_ref, inv, forced=None):
    """Intervention 1: the loose-budget agent vs the tight-budget agent, both
    given a SWAPPED instruction. The tight-budget agent reads harder, so the
    swap is likelier to pull it off course."""
    paths = {b: pathlib.Path(f"runs/b{b}/final.pt") for b in (40, 10)}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        print(f"  skipping budget comparison, missing: {', '.join(missing)}")
        return
    nets, cfgs = {}, {}
    for b, p in paths.items():
        nets[b], _, cfgs[b] = load(p)
    # Evaluate both at the SAME budget so the episode lengths are comparable;
    # what differs is the budget each was TRAINED under.
    budget = 20
    with quiet():
        pools = {b: build_vocab(cfgs[b]["env_id"], seed=cfgs[b]["seed"])[1] for b in paths}
    envs_s = {b: single_env(cfgs[b], vocab_ref, pools[b], "random", False, budget) for b in paths}
    seed = find_seed(lambda s: not rollout(envs_s[10], nets[10], s, inv, False)["success"]
                     and rollout(envs_s[40], nets[40], s, inv, False)["success"], forced=forced)
    for e in envs_s.values():
        e.close()
    seed = seed if seed is not None else 30_000
    out = {}
    with quiet():
        for b in (40, 10):
            ev = single_env(cfgs[b], vocab_ref, pools[b], "random", True, budget)
            out[b] = rollout(ev, nets[b], seed, inv); ev.close()
    out[40]["label"] = "trained at 40 steps (LR 0.133)"
    out[10]["label"] = "trained at 10 steps (LR 0.204)"
    write_gif(OUT / "demo_intervention1.gif", out[40], out[10],
              f'both given a SWAPPED instruction, evaluated at {budget} steps, seed {seed}',
              "the tight-budget agent relies on the instruction more, so a wrong one hurts it more")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["training", "swap", "budget"])
    ap.add_argument("--seed", type=int, default=None,
                    help="force a specific episode seed instead of searching "
                         "for one where the comparison is visible")
    args = ap.parse_args()

    ckpt = pathlib.Path("runs/main/final.pt")
    assert ckpt.exists(), f"missing {ckpt} -- train the baseline first"
    OUT.mkdir(parents=True, exist_ok=True)

    net, vocab, cfg = load(ckpt)
    with quiet():
        _, pool = build_vocab(cfg["env_id"], seed=cfg["seed"])
    inv = {i: w for w, i in vocab.items()}
    n_actions = net.actor.bias.shape[0]

    if args.only in (None, "training"):
        print("before vs after training")
        cmp_training(cfg, vocab, pool, inv, net, n_actions, args.seed)
    if args.only in (None, "swap"):
        print("real vs swapped instruction")
        cmp_swap(cfg, vocab, pool, inv, net, args.seed)
    if args.only in (None, "budget"):
        print("intervention 1: loose vs tight training budget")
        cmp_budget(vocab, inv, args.seed)


if __name__ == "__main__":
    main()
