"""Tests for Version-4 2-4p Marine Worlds RL stack:
- zero-sum multi-seat terminal outcomes & ties
- per-seat potential-based reward telescoping
- multi_seat_advantages GAE (terminal delivery to all 4 seats + boundary tail masking)
- model_multi.Net forward/backward & privileged_value policy isolation
- end-to-end BC warm-start -> PPO --init -> PPO --resume -> Advisor / LocalNet / evaluate_checkpoint
"""
import random

import numpy as np
import torch

from arknova import engine as G
from arknova.play.ai import LocalNet
from arknova.rl import advisor, encode_multi, match, model_multi as M
from arknova.rl.env import SelfPlayEnv, lead, seat_outcomes
from arknova.rl.league import multi_seat_advantages
from tools.eval_multi import evaluate_checkpoint
from tools.pretrain_bc_multi import run_pretrain
from tools.train_ppo_multi import run_train


def _make_finished_state(scores, projects=None):
    n = len(scores)
    s = G.new_game(n, seed=0, marine_worlds=True, draft_actions=False)
    s.over = True
    for i, sc in enumerate(scores):
        s.players[i].appeal = sc + 100  # target_appeal(0) = 114 -> victory_points scales with appeal
        s.players[i].conservation = 0
        k = projects[i] if projects else 0
        s.players[i].tokens = [False] * k + [True] * (7 - k)
    s.scores = [pl.victory_points for pl in s.players]
    return s


def test_seat_outcomes_zero_sum_and_ties():
    # 2p strict and draw
    o2 = seat_outcomes(_make_finished_state([20, 10]))
    assert o2 == [1.0, -1.0]
    assert seat_outcomes(_make_finished_state([15, 15])) == [0.0, 0.0]

    # 3p strict, 2-way tie for 1st, 3-way tie
    for scores, projs in (
        ([30, 20, 10], None),
        ([30, 30, 10], [2, 2, 1]),
        ([30, 30, 10], [3, 2, 1]),  # tiebreaker breaks 1st
        ([20, 20, 20], [1, 1, 1]),
    ):
        o = seat_outcomes(_make_finished_state(scores, projs))
        assert abs(sum(o)) < 1e-6
        assert all(-1.0 - 1e-6 <= x <= 1.0 + 1e-6 for x in o)

    # 4p strict order, 2-way tie, 4-way tie
    o4 = seat_outcomes(_make_finished_state([40, 30, 20, 10]))
    assert abs(sum(o4)) < 1e-6
    assert abs(o4[0] - 1.0) < 1e-6
    assert o4[0] > o4[1] > o4[2] > o4[3]

    o4_tie = seat_outcomes(_make_finished_state([40, 40, 20, 10], [2, 2, 1, 0]))
    assert abs(sum(o4_tie)) < 1e-6
    assert abs(o4_tie[0] - o4_tie[1]) < 1e-6

    o4_all = seat_outcomes(_make_finished_state([25, 25, 25, 25], [1, 1, 1, 1]))
    assert all(abs(x) < 1e-6 for x in o4_all)


def test_per_seat_rewards_telescoping():
    env = SelfPlayEnv(seed=7, zero_final=True, n_players=4, marine_worlds=True, per_seat_rewards=True)
    rng = random.Random(123)
    init_leads = np.array([lead(env.state, s) for s in range(4)], dtype=np.float64)
    total_r = np.zeros(4, dtype=np.float64)
    info = None
    while True:
        r, done, info = env.step(rng.randrange(len(env.options)), shaping=1.0)
        assert r.shape == (4,)
        total_r += r
        if done:
            break
    expected = np.asarray(info["outcomes"], dtype=np.float64) - init_leads
    assert np.allclose(total_r, expected, atol=1e-4)


def test_multi_seat_advantages_terminal_and_tail_mask():
    # 1 game, 4 seats, 6 steps: seats 0,1,2,3 act at t=0,1,2,3; seat 0 acts at t=4; seat 1 finishes game at t=5
    T_steps, N, n_players = 6, 1, 4
    rewards = np.zeros((T_steps, N, n_players), dtype=np.float32)
    rewards[5, 0] = np.array([1.0, 0.1667, -0.3333, -0.8333], dtype=np.float32)
    values = np.array([[0.2], [0.1], [-0.1], [-0.2], [0.5], [0.0]], dtype=np.float32)
    dones = np.array([[False], [False], [False], [False], [False], [True]])
    players = np.array([[0], [1], [2], [3], [0], [1]], dtype=np.int32)
    adv, valid = multi_seat_advantages(
        rewards, values, dones, players,
        last_value=np.array([0.0], dtype=np.float32),
        last_player=np.array([0], dtype=np.int32),
        n_players=4, gamma=0.99, lam=0.95,
    )
    # Every decision closed because game ended at t=5
    assert valid.all()
    # Seat 2's only decision at t=2 receives its terminal outcome -0.3333 (delivered on t=5!)
    assert np.isclose(adv[2, 0], -0.3333 - (-0.1), atol=1e-5)
    # Seat 3's only decision at t=3 receives its terminal outcome -0.8333
    assert np.isclose(adv[3, 0], -0.8333 - (-0.2), atol=1e-5)
    # Seat 0's final decision at t=4 receives +1.0; t=0 bootstraps from t=4 (same seat 0!), NOT t=1 (seat 1)
    assert np.isclose(adv[4, 0], 1.0 - 0.5, atol=1e-5)
    expected_t0 = (0.0 + 0.99 * 0.5 - 0.2) + 0.99 * 0.95 * (1.0 - 0.5)
    assert np.isclose(adv[0, 0], expected_t0, atol=1e-5)

    # Now test slice cut-off (no done): seats 0,1,2,3 act at t=0,1,2,3 and next player is seat 0
    dones2 = np.zeros((4, 1), dtype=bool)
    players2 = np.array([[0], [1], [2], [3]], dtype=np.int32)
    values2 = np.array([[0.1], [0.2], [0.3], [0.4]], dtype=np.float32)
    rewards2 = np.zeros((4, 1, 4), dtype=np.float32)
    adv2, valid2 = multi_seat_advantages(
        rewards2, values2, dones2, players2,
        last_value=np.array([0.7], dtype=np.float32),
        last_player=np.array([0], dtype=np.int32),
        n_players=4, gamma=0.99, lam=0.95,
    )
    # Seat 0 is closed by last_value (valid=True); seats 1,2,3 are unclosed tail decisions (valid=False)
    assert valid2[0, 0] and not valid2[1, 0] and not valid2[2, 0] and not valid2[3, 0]
    assert np.isclose(adv2[0, 0], 0.99 * 0.7 - 0.1, atol=1e-5)
    assert adv2[1, 0] == 0.0 and adv2[2, 0] == 0.0 and adv2[3, 0] == 0.0


def test_model_multi_v4_and_privileged_isolation():
    torch.manual_seed(0)
    net = M.Net(separate_value=True, input_norm=True, privileged_value=True, set_attention=1,
                trunk_hidden=128, state_dim=64)
    s = G.new_game(4, seed=42, marine_worlds=True, draft_actions=False)
    while not s.over and s.stack[-1].kind != "turn":
        G.step(s, G.legal_options(s)[0])
    obs1 = encode_multi.observe(s, privileged=True)
    obs2 = {k: v.copy() for k, v in obs1.items()}
    # Perturb privileged inputs only
    obs2["priv_sets"] = np.where(obs2["priv_sets"] > 0, 1, 2).astype(np.int16)
    obs2["priv_scalars"] = obs2["priv_scalars"] + 1.0

    b1 = M.to_tensors(encode_multi.collate([obs1]), "cpu")
    b2 = M.to_tensors(encode_multi.collate([obs2]), "cpu")
    net.eval()
    with torch.no_grad():
        logits1, owner1, val1 = net(b1)
        logits2, owner2, val2 = net(b2)
    assert logits1.shape[0] == len(obs1["option_words"])
    assert torch.allclose(logits1, logits2, atol=0.0)
    assert not torch.allclose(val1, val2)

    # Backward pass smoke test
    net.train()
    logits, owner, val = net(b1)
    logp = M.log_probabilities(logits, owner, 1)
    loss = -logp[0] + (val - 0.5).pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_bc_ppo_resume_advisor_end_to_end(tmp_path):
    bc_dir = tmp_path / "bc"
    ppo_dir = tmp_path / "ppo"

    # 1. BC warm-start on 2 4p Marine Worlds games
    bc_ckpt, bc_hist = run_pretrain([
        "--out", str(bc_dir), "--games", "2", "--players", "4", "--marine-worlds",
        "--maps", "map0", "--workers", "1", "--epochs", "2", "--batch-size", "64",
        "--trunk-hidden", "64", "--state-dim", "32", "--set-attention", "0", "--device", "cpu",
    ])
    assert bc_ckpt.is_file() and len(bc_hist) == 2

    # 2. PPO --init from BC checkpoint (2 updates)
    ppo_ckpt = run_train([
        "--out", str(ppo_dir), "--init", str(bc_ckpt), "--players", "4", "--marine-worlds",
        "--maps", "map0", "--workers", "2", "--per-worker", "1", "--steps", "16",
        "--epochs", "1", "--minibatches", "2", "--max-updates", "2", "--eval-every", "0",
        "--pool-fraction", "0.5", "--pool-every", "1", "--device", "cpu",
    ])
    assert ppo_ckpt.is_file()
    saved1 = torch.load(ppo_ckpt, map_location="cpu", weights_only=True)
    assert saved1["version"] == 4 and saved1["update"] == 2

    # 3. PPO --resume for 1 more update
    run_train([
        "--out", str(ppo_dir), "--resume", "--players", "4", "--marine-worlds",
        "--maps", "map0", "--workers", "2", "--per-worker", "1", "--steps", "16",
        "--epochs", "1", "--minibatches", "2", "--max-updates", "1", "--eval-every", "0",
        "--device", "cpu",
    ])
    saved2 = torch.load(ppo_ckpt, map_location="cpu", weights_only=True)
    assert saved2["update"] == 3 and saved2["decisions"] > saved1["decisions"]

    # 4. Load via match.load, LocalNet, Advisor, and evaluate_checkpoint
    net, enc = match.load(ppo_ckpt, "cpu")
    assert enc is encode_multi and isinstance(net, M.Net)
    ln = LocalNet(ppo_ckpt, device="cpu")
    assert ln.version == 4
    adv_client = advisor.Advisor(ppo_ckpt, device="cpu")
    assert adv_client.version == 4

    s = G.new_game(4, seed=99, marine_worlds=True, draft_actions=False)
    while not s.over and s.stack[-1].kind != "turn":
        G.step(s, G.legal_options(s)[0])
    res = adv_client.advise(s, top_k=3)
    assert 0 <= res["best_index"] < len(G.legal_options(s))
    assert abs(sum(res["probs"]) - 1.0) < 1e-2

    ev = evaluate_checkpoint(ppo_ckpt, games=2, n_players=4, marine_worlds=True, opponent="greedy", seed=500)
    assert ev["games"] == 2 and ev["players"] == 4
