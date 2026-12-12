# probe.py — how does YOUR trained policy behave near wrong objects?
import gymnasium as gym, numpy as np, torch
from modality.envs import build_vocab, make_env
from modality.evaluate import load

net, vocab, cfg = load("runs/main/final.pt")
_, pool = build_vocab(cfg["env_id"], seed=cfg["seed"])
env = make_env(cfg["env_id"], vocab, pool, cfg["max_len"],
               step_budget=cfg.get("step_budget"))()
facing = bumping = eps = 0
for ep in range(100):
    obs, _ = env.reset(seed=20000 + ep); u = env.unwrapped
    while True:
        d = u.instrs.desc
        cell = u.grid.get(*u.front_pos)
        wrong = (cell is not None and cell.type in ("ball", "box", "key")
                 and not (cell.type == d.type
                          and (d.color is None or cell.color == d.color)))
        with torch.no_grad():
            a, *_ = net.act(torch.as_tensor(obs["image"])[None].long(),
                            torch.as_tensor(obs["tokens"])[None].long())
        a = int(a)
        if wrong:
            facing += 1
            if a == 2: bumping += 1
        obs, r, te, tr, _ = env.step(a)
        if te or tr: break
    eps += 1
print(f"per episode: facing a wrong object {facing/eps:.2f}, "
      f"walking into one {bumping/eps:.2f}")