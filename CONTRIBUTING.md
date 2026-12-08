# Working on this repo together

Two people, four weeks, one shared training loop. The whole point of these
conventions is that neither of us ends up resolving merge conflicts in
`ppo.py` at 2am.

## The one rule that matters

**Interventions go behind flags on `Config`. Never as edits to the training
loop.**

Both tracks need to change training behaviour, and if we both edit
`modality/ppo.py` directly we will collide on every pull. So:

```python
# in Config
strict_goto: bool = False       # end the episode on a wrong object
strict_penalty: float = 0.0     # reward given when that happens
aux_align_coef: float = 0.0     # weight on the alignment loss (0 = off)
```

A new intervention adds a field with a default that reproduces the current
baseline exactly. Setting the default must never change existing results.

## Branches

- `main` — always runnable. Never commit directly.
- `measure/<thing>` — measurement track
- `intervene/<thing>` — intervention track

Open a PR into `main`, have the other person skim it, merge. For a project
this size review is about staying aware of what changed, not gatekeeping.

## What gets committed

| Commit it | Leave it out |
|---|---|
| Code | `*.pt` checkpoints (~3.5 MB each) |
| `runs/<name>/history.json` | `figures/*.png` — regenerate from JSON |
| `runs/<name>/diagnostic.json` | Anything in a virtualenv |

Results are JSON and small. Weights are large and reproducible from a seed
plus a config, so they stay out of git. The `.gitignore` enforces this —
if you find yourself typing `git add -f` on a `.pt` file, stop and ask why.

## Recording an experiment

A run is only useful if someone else can rerun it. Every result directory
should carry the config that produced it, which `train()` already writes
into the checkpoint. When you report a number in an issue or the report,
say which `runs/<name>` it came from.

Seeds: at least 3 per configuration before any claim. RL variance across
seeds is large enough that a single-seed difference means nothing.

## Who owns what

Keep this updated — the course requires each of us to point at our own code
in the progress and final reports.

| Area | Owner |
|---|---|
| `modality/envs.py` — ablation wrappers, step budget | *Jieun* |
| `modality/model.py` — encoders, fusion | *shared* |
| `modality/ppo.py` — trainer | *shared* |
| `modality/evaluate.py` — reliance metrics | *Jieun* |
| `level_audit.py` — chance baselines | *Jieun* |
| Interventions — strict GoTo, alignment loss | *Jieun, Amy* |
| Compositional split and its evaluation | *Jieun, Amy* |
| Multi-seed driver and plotting | *Jieun, Amy* |
