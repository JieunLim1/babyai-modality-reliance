import numpy as np
import pytest
import torch

from interventions.aux_alignment import (AlignConfig, AlignmentAux,
                                         build_hook, segment_info)
from interventions.negatives import NegativeSampler, id_to_word, parse_target
from modality.envs import build_vocab, encode
from modality.model import ActorCritic
from modality.ppo import Config, train

ENV = "BabyAI-GoToLocalS8N7-v0"


@pytest.fixture(scope="module")
def vp():
    return build_vocab(ENV, seed=0)


def _batch(vocab, pool, n, rng):
    return torch.as_tensor(np.stack(
        [encode(pool[i], vocab, 12) for i in rng.integers(len(pool), size=n)]))


def test_negatives_never_share_target_and_are_valid(vp):
    vocab, pool = vp
    id2w = id_to_word(vocab)
    valid = {tuple(encode(m, vocab, 12)) for m in pool}
    s = NegativeSampler(vocab, pool, 12, neg_ratio=0.5, seed=1)
    rng = np.random.default_rng(0)
    for n in (2, 3, 8, 64, 256):
        for _ in range(20):
            tok = _batch(vocab, pool, n, rng)
            new, is_neg = s.sample(tok)
            assert int(is_neg.sum()) == int(round(0.5 * n))
            for a, b, neg in zip(tok, new, is_neg):
                assert tuple(b.tolist()) in valid
                if neg:
                    assert parse_target(a, id2w) != parse_target(b, id2w)
                else:
                    assert torch.equal(a, b)


def test_negatives_fall_back_to_pool_when_batch_has_no_alternative(vp):
    vocab, pool = vp
    id2w = id_to_word(vocab)
    tok = torch.as_tensor(np.stack([encode("go to a red ball", vocab, 12)] * 6))
    new, is_neg = NegativeSampler(vocab, pool, 12, 1.0, 0).sample(tok)
    assert is_neg.all()
    for b in new:
        assert parse_target(b, id2w) != ("red", "ball")


def test_segment_info_next_step_autoreset():
    T, E = 6, 1
    done = torch.zeros(T, E); rew = torch.zeros(T, E)
    done[3, 0] = 1; rew[2, 0] = 0.5       # terminal step 2, dummy index 3
    seg, won = segment_info(dict(done=done, rew=rew, n_steps=T, n_envs=E,
                                 next_done=torch.zeros(E)))
    assert list(seg[:4]) == [seg[0]] * 4 and seg[4] != seg[0]
    assert won[:4].all() and not won[4:].any()   # 2nd segment unfinished


def _tiny_cfg(tmp, **kw):
    return Config(total_steps=96, n_envs=2, n_steps=16, n_minibatches=4,
                  epochs=1, out_dir=str(tmp), checkpoint_every=10 ** 9,
                  log_every=1, num_threads=1, **kw)


def _state(tmp, hook_cfg):
    cfg = _tiny_cfg(tmp)
    hook = None
    if hook_cfg is not None:
        hook = (build_hook(hook_cfg, ENV, cfg.seed) if hook_cfg.lambda_align == 0
                else hook_cfg)
    train(cfg, extra_losses=hook)
    return torch.load(f"{tmp}/final.pt", weights_only=False)["model"]


def test_lambda_zero_reproduces_baseline_exactly(tmp_path, vp):
    vocab, pool = vp
    base = _state(tmp_path / "a", None)
    again = _state(tmp_path / "b", None)
    assert all(torch.equal(base[k], again[k]) for k in base)  # determinism
    off = _state(tmp_path / "c", AlignConfig(lambda_align=0.0))
    assert all(torch.equal(base[k], off[k]) for k in base)
    # An explicitly constructed zero-weight hook is a no-op up to float noise
    # (~1e-8, from changed gradient-accumulation order); the runner never uses
    # it -- build_hook returns None for lambda_align = 0, which is exact.
    hook = AlignmentAux(AlignConfig(lambda_align=0.0), vocab, pool, 12, 128, 0)
    train(_tiny_cfg(tmp_path / "d"), extra_losses=hook)
    z = torch.load(f"{tmp_path/'d'}/final.pt", weights_only=False)["model"]
    assert all(torch.allclose(base[k], z[k], atol=1e-6) for k in base)


@pytest.mark.parametrize("mode", ["timestep", "trajectory"])
def test_aux_gradient_reaches_shared_encoders(vp, mode):
    vocab, pool = vp
    torch.manual_seed(0)
    net = ActorCritic(len(vocab), 3, film_identity_init=False)
    hook = AlignmentAux(AlignConfig(lambda_align=0.5, aux_mode=mode),
                        vocab, pool, 12, 128, 0)
    rng = np.random.default_rng(0)
    T, E = 16, 4
    n = T * E
    rollout = dict(
        img=torch.stack([torch.as_tensor(rng.integers(0, c, (7, 7)))
                         for c in (11, 6, 3) for _ in range(1)]).new_zeros(0)
        if False else torch.as_tensor(np.stack(
            [rng.integers(0, c, (n, 7, 7)) for c in (11, 6, 3)], -1)),
        tok=_batch(vocab, pool, n, rng), rew=torch.zeros(T, E),
        done=torch.zeros(T, E), next_done=torch.zeros(E),
        n_steps=T, n_envs=E, update=1)
    loss, log = hook(net, np.arange(n), rollout)
    assert loss.item() > 0 and 0 <= log["aux_accuracy"] <= 1
    loss.backward()
    for name in ("gru.weight_ih_l0", "word.weight", "film1.gamma.weight",
                 "conv1.weight", "vis_proj.weight"):
        g = dict(net.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name
    assert all(p.grad is not None for p in hook.parameters())


def test_runner_resume_skips_completed_runs(tmp_path):
    from scripts import run_interventions as ri
    out = str(tmp_path)
    runs = ri.plan_runs(["baseline", "align_lambda_0.5"], [0, 1], out)
    assert len(runs) == 4
    import os
    os.makedirs(runs[0].dir); open(runs[0].results_path, "w").write("x")
    called = []
    pending = ri.execute(runs, jobs=1,
                         worker=lambda r: (called.append(r.run_id), r.run_id)[1])
    assert runs[0].run_id not in called
    assert sorted(called) == sorted(r.run_id for r in runs[1:])
    assert [r.run_id for r in pending] == called


def test_analyze_flags_small_differences(tmp_path):
    import pandas as pd
    from scripts import analyze
    rows = []
    for cond, lr in (("baseline", .10), ("align", .12), ("big", .30)):
        for seed in range(3):
            for step in (50, 100):
                for ev, v in (("normal", .7), ("lang_random", .7 - lr),
                              ("vis_blank", .1)):
                    rows.append([f"{cond}_s{seed}", cond, seed, step, ev, v,
                                 .02, 400])
    df = pd.DataFrame(rows, columns=["run_id", "condition", "seed", "step",
                                     "eval_condition", "success", "se",
                                     "n_episodes"])
    t = analyze.table(analyze.per_seed(df))
    m = dict(zip(t.condition, t.LR_meaningful))
    assert m == {"baseline": True, "align": False, "big": True}
