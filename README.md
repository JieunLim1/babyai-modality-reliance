# Modality Reliance in Instruction-Following RL

**Does a PPO agent trained on BabyAI actually read the instruction, or does it
learn a vision-only shortcut that collects most of the reward anyway?**

RL rewards outcomes, not reasoning. If "walk toward whatever object you can
see" collects most of the reward, PPO has little pressure to discover the
harder policy that parses the instruction — and a reported success rate cannot
tell the two apart. This repo measures the difference.

CS 175 project · two people · four weeks · runs on a laptop CPU.

---

## The metrics

Evaluated after training, with episode seeds held identical across conditions
so a drop reflects the ablation and not an easier draw of rooms:

```
Language Reliance  LR = success(normal) − success(instruction replaced)
Vision   Reliance  VR = success(normal) − success(observation destroyed)
```

**Read LR against the level's measured chance baseline, never against 1/N.**
That is not a stylistic preference — it is the mistake we actually made, and
`level_audit.py` exists because of it.

## Install

```bash
pip install -r requirements.txt
```

CPU only. No GPU, no pretrained model, no dataset to download — BabyAI
generates every episode procedurally.

## Run this first

```bash
python level_audit.py
```

Reports the success rate of a **uniform-random** policy on each level. A level
is only useful here if ignoring the instruction is actually costly. Measured
values:

| level | budget | chance |
|---|---|---|
| GoToLocalS6N3 | default | **0.497** ← our first choice; unusable |
| GoToLocalS8N7 | default | 0.440 |
| GoToLocal | default | 0.420 |
| GoToObjMaze | default | 0.107 |
| GoToLocalS8N7 | 32 | 0.293 |
| **GoToLocalS8N7** | **20** | **0.200** ← what we use |
| GoToLocalS8N7 | 10 | 0.113 |

Two findings fall out. The whole `GoToLocal` family is a poor diagnostic level
at default settings — ignoring the instruction already wins ~45% of episodes.
And **the step budget, not the object count, is the difficulty knob**: adding
distractors moves chance only 0.50 → 0.44, while shortening the episode moves
it 0.44 → 0.11. The shortcut is "wander until you bump into something," and
that is cheap only when there is time to wander.

## Run the diagnostic

```bash
python run_diagnostic.py --name main --steps 500000
```

Trains, evaluates under six ablation conditions, measures reliance at every
checkpoint, and writes `runs/main/diagnostic.json` plus
`figures/main_diagnostic.png`. About 10 minutes on a laptop CPU.

### The experiments that matter

```bash
# vision-only ceiling: how good can a policy get with no language at all?
python run_diagnostic.py --name nolang --train-lang blank

# negative control: the mission never varies, so LR MUST come out ~0.
# if it doesn't, the measurement is broken, not the finding interesting.
python run_diagnostic.py --name redball --env BabyAI-GoToRedBall-v0

# H3: does pricing out the shortcut raise language reliance?
for B in 40 30 20 14 10; do
  python run_diagnostic.py --name b$B --budget $B
done

# is the GRU's word order doing anything? the pilot says no — shuffling
# costs 0.027, inside one standard error. this makes that structural.
python run_diagnostic.py --name meanenc --lang-encoder mean

# does identity-initialised FiLM explain the low early LR?
python run_diagnostic.py --name filmrand --film-random-init
```

Add `--skip-train` to re-evaluate an existing run without retraining.

## Ablation conditions

| condition | what it does | what it isolates |
|---|---|---|
| `normal` | untouched | the reference |
| `lang_random` | swap in a different **real** mission | **primary metric** — token statistics fixed, only content changes |
| `lang_blank` | all-PAD tokens | instruction removed entirely |
| `lang_shuffled` | same words, scrambled order | bag-of-words vs. syntax |
| `vis_random` | random grid, per-channel bounds | structure, input shape fixed |
| `vis_blank` | zeroed observation | vision removed entirely |

Report `lang_random` as primary. Blanking an input produces something the
policy never saw during training, so a drop there mixes lost information with
distribution shift. On the vision side this is demonstrated — `vis_blank`
0.010 vs `vis_random` 0.230 — and on the language side it is a conservative
assumption rather than a measured effect (0.587 vs 0.557 is inside the error).

## Pilot results

`GoToLocalS8N7`, 20-step budget, 500k steps, **one seed**, 400 episodes per
condition. Measured chance **0.200**.

| condition | success | ± SE |
|---|---|---|
| normal | 0.710 | 0.026 |
| lang_shuffled | 0.683 | 0.027 |
| lang_blank | 0.587 | 0.028 |
| lang_random | 0.557 | 0.029 |
| vis_random | 0.230 | 0.024 |
| vis_blank | 0.010 | 0.006 |

The agent beats chance by 0.510, of which language contributes **LR = 0.153**,
roughly 30%. The rest is available without the instruction: stripped of
language the policy still scores 0.587, nearly three times chance.

Reliance across checkpoints:

| env steps | success | LR | VR |
|---|---|---|---|
| 126k | 0.520 | −0.040 | 0.300 |
| 251k | 0.585 | +0.065 | 0.480 |
| 376k | 0.620 | +0.120 | 0.570 |

Vision reliance rises first and four times as far; language reliance only
crosses zero after 250k steps and is **still climbing when training ends**.
The success curve rises smoothly throughout and hides all of it.

**What this does not show.** LR has not converged, so we have not established
that the agent plateaus at a shortcut. The −0.040 at 126k is inside one
standard error of zero — early language reliance is *indistinguishable from
zero*, not harmful. One seed. The error bars above are within-run binomial
only and say nothing about across-seed variance, which in RL is usually larger.

## Layout

```
modality/envs.py       ablation wrappers, vocab, step budget, action restriction
modality/model.py      CNN + GRU actor-critic; FiLM / concat / none fusion
modality/ppo.py        PPO trainer (hand-written: interventions modify the objective)
modality/evaluate.py   reliance measurement
level_audit.py         chance baselines — run before trusting any number
run_diagnostic.py      train → diagnose → plot
```

Agent: **891,520 parameters**, of which the language pathway is 19,296 (2%).
Vocabulary is **15 tokens** over 35 possible instructions. Trained from
scratch with PPO — there is no pretrained model anywhere in this project,
deliberately: a pretrained encoder would make it impossible to tell whether
grounding came from our training or from its priors.

## Bugs found while validating this

Four, and they are the sort of thing to re-check if you change anything.

1. **Action space.** `GoTo` levels are pure navigation, but the environment
   exposes 7 actions; `pickup/drop/toggle/done` are no-ops there, so 4/7 of
   every exploratory action was wasted. Restricting to 3 took success at 200k
   steps from **0.21 → 0.94**.
2. **Spatial pooling.** The CNN pooled 7×7 down to 2×2, discarding *where* the
   target was — the one thing a GoTo policy needs. Replaced with flatten +
   linear projection.
3. **Evaluation counted phantom failures.** The trainer masked episode
   statistics with `info["_episode"]`; the evaluator did not, so every
   still-running environment contributed a spurious zero each step. This
   reported success as **0.163 when the true value was 0.943**. If training
   and evaluation disagree wildly, suspect this first.
4. **`vis_random` indexed past the embedding tables.** The three observation
   channels have different cardinalities (11 / 6 / 3); sampling uniformly from
   one range crashed the forward pass.

## Known simplifications

- Feedforward policy, no recurrence over timesteps. The agent cannot remember
  where it has already been. Fine for `GoTo` levels in a small room; revisit
  for anything needing memory.
- BabyAI missions are templated synthetic language. A limitation for external
  validity, an advantage for control — it permits exact compositional splits
  that natural language would not.
- **Run at least 3 seeds before reporting anything.**

## Next

The diagnostic stage is complete. The intervention stage makes the shortcut
unprofitable at three levels and tests whether that buys generalization:

1. **Environment** — shorten the step budget (implemented, `--budget`)
2. **Reward** — end the episode when the agent walks into a wrong object
   (not yet implemented; see CONTRIBUTING.md for where it goes)
3. **Loss** — auxiliary instruction–trajectory alignment term (not yet
   implemented)

The claim is not a higher success rate — the baseline already achieves that
via the shortcut. It is: at equal success, higher LR **and** better
generalization to colour×object instruction combinations held out of training.

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions.

## Level 3: instruction-alignment auxiliary loss

`interventions/` adds a small MLP head that classifies whether an instruction
matches the current observation (or episode), computed from the policy's own
fused features, so its gradient reaches the CNN, GRU and FiLM. Negatives are
real instructions with a different (colour, type) target. `lambda_align = 0`
builds no head and reproduces the baseline exactly. The only change to
trainer code is the optional `extra_losses` hook in `modality/ppo.py`
(plus `Config.num_threads`).

```bash
pip install -r requirements.txt

# sweep: 6 conditions x 3 seeds, 3 parallel single-thread processes
python scripts/run_interventions.py --phase sweep --jobs 3
# final: baseline + chosen lambda, 5 seeds (reuses finished sweep seeds 0-2)
python scripts/run_interventions.py --phase final --lambda-final 0.5 --jobs 3
# add --aux-mode trajectory and/or --aux-success-only for the variants
# quick check: --conditions baseline align_lambda_0.5 --seeds 0 --total-steps 100000 --out runs/smoke

python scripts/analyze.py --runs runs/interventions --out figures/interventions
python -m pytest tests
```

Outputs: `runs/interventions/<condition>_s<seed>/{results.csv, config.json,
history.json, *.pt}`, merged into `runs/interventions/all_results.csv`
(run_id, condition, seed, step, eval_condition, success, se, n_episodes).
Interrupted runs restart from scratch; finished runs are skipped.
Analysis writes `reliance_vs_step.png`, `final_bars.png`,
`results_table.{csv,md}` to `figures/interventions/`. LR = normal −
lang_random, VR = normal − vis_blank; differences under 0.05 are flagged †.
The held-out colour×object evaluation is not wired in yet (no split exists).
