"""Behavior Cloning (imitation warm-start) for Version-4 2-4p Marine Worlds RL checkpoints.

Generates multi-player Marine Worlds trajectories using GreedyBot or LookaheadBot and trains
`arknova.rl.model_multi.Net` with cross-entropy policy loss + MSE value loss on exact per-seat
terminal outcomes, producing a Version-4 checkpoint ready for `tools/train_ppo_multi.py --init`.

Usage:
    python tools/pretrain_bc_multi.py --out experiments/ppo/mw4p_bc --games 64 --players 4 --workers 6
"""
import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import arknova  # noqa: E402,F401
from arknova import bot, engine as G  # noqa: E402
from arknova.rl import encode_multi, model_multi as M  # noqa: E402
from arknova.rl.env import MAX_DECISIONS, seat_outcomes  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="BC warm-start for v4 2-4p Marine Worlds checkpoints.")
    parser.add_argument("--out", default="experiments/ppo/mw4p_bc")
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--players", type=int, default=4, choices=(2, 3, 4))
    parser.add_argument("--marine-worlds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--maps", default="all", help="comma-separated maps or 'all'")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bot", choices=("greedy", "beam_1x2"), default="greedy")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--separate-value", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--input-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--privileged-value", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--set-attention", type=int, default=1)
    parser.add_argument("--trunk-hidden", type=int, default=512)
    parser.add_argument("--state-dim", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def train_maps(maps_arg):
    return tuple(encode_multi.MAP_NAMES) if maps_arg == "all" else tuple(maps_arg.split(","))


def net_config(args):
    return {
        "separate_value": args.separate_value,
        "input_norm": args.input_norm,
        "privileged_value": args.privileged_value,
        "set_attention": args.set_attention,
        "trunk_hidden": args.trunk_hidden,
        "state_dim": args.state_dim,
    }


def _collect_game(task):
    seed, n_players, marine_worlds, map_name, bot_kind, temperature, privileged = task
    rng = random.Random(seed)
    state = G.new_game(n_players, seed=seed, map_name=map_name, marine_worlds=marine_worlds)
    state.log = None
    state.cache_options = True
    if bot_kind == "beam_1x2":
        bots = [bot.LookaheadBot(depth=1, width=2, variants=4, follow=4) for _ in range(n_players)]
    else:
        bots = [bot.GreedyBot(temperature=temperature) for _ in range(n_players)]

    obs_list, chosen_list, seat_list = [], [], []
    decisions = 0
    while not state.over and decisions < MAX_DECISIONS:
        options = G.legal_options(state)
        if len(options) == 1:
            G.step(state, options[0])
            continue
        p = state.stack[-1].player
        chosen_opt = bots[p].choose(state, rng)
        chosen_idx = next((i for i, o in enumerate(options) if o.key == chosen_opt.key), 0)
        obs_list.append(encode_multi.observe(state, options, lookahead=False, privileged=privileged))
        chosen_list.append(chosen_idx)
        seat_list.append(p)
        G.step(state, options[chosen_idx])
        decisions += 1

    outcomes = seat_outcomes(state)
    targets = [outcomes[p] for p in seat_list]
    scores = [pl.victory_points for pl in state.players]
    return obs_list, chosen_list, targets, state.over, scores


def run_pretrain(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    maps = train_maps(args.maps)
    t0 = time.time()

    tasks = [
        (args.seed * 10000 + g, args.players, args.marine_worlds, maps[g % len(maps)],
         args.bot, args.temperature, args.privileged_value)
        for g in range(args.games)
    ]
    if args.workers > 1 and len(tasks) > 1:
        with Pool(min(args.workers, len(tasks))) as pool:
            results = pool.map(_collect_game, tasks)
    else:
        results = [_collect_game(t) for t in tasks]

    all_obs, all_chosen, all_targets = [], [], []
    finished = 0
    all_scores = []
    for obs_list, chosen_list, targets, done, scores in results:
        all_obs.extend(obs_list)
        all_chosen.extend(chosen_list)
        all_targets.extend(targets)
        finished += int(done)
        all_scores.extend(scores)

    n_decisions = len(all_obs)
    if n_decisions == 0:
        raise RuntimeError("No decisions collected during BC pretraining.")
    print(f"collected {n_decisions:,} decisions from {args.games} games ({finished} finished, "
          f"mean score {np.mean(all_scores):.1f}) in {time.time() - t0:.1f}s", flush=True)

    net = M.Net(**net_config(args)).to(device)
    net.lookahead = False
    optimiser = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)

    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "bc.log"

    chosen_arr = np.asarray(all_chosen, dtype=np.int64)
    target_arr = np.asarray(all_targets, dtype=np.float32)

    history = []
    for epoch in range(1, args.epochs + 1):
        perm = np.random.permutation(n_decisions)
        p_losses, v_losses, accs = [], [], []
        net.train()
        for start in range(0, n_decisions, args.batch_size):
            idx = perm[start:start + args.batch_size]
            batch_np = encode_multi.collate([all_obs[i] for i in idx])
            batch = M.to_tensors(batch_np, device)
            counts = batch["counts"]
            starts = counts.cumsum(0) - counts
            picked_local = torch.as_tensor(chosen_arr[idx], device=device, dtype=torch.long)
            picked = starts + picked_local
            targets = torch.as_tensor(target_arr[idx], device=device, dtype=torch.float32)

            logits, owner, value = net(batch)
            logp = M.log_probabilities(logits, owner, len(idx))
            policy_loss = -logp[picked].mean()
            value_loss = 0.5 * F.mse_loss(value, targets)
            loss = policy_loss + value_loss

            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()

            with torch.no_grad():
                correct = 0
                for j, part in enumerate(torch.split(logits, counts.tolist())):
                    if int(part.argmax()) == int(picked_local[j]):
                        correct += 1
                accs.append(correct / len(idx))
            p_losses.append(float(policy_loss.item()))
            v_losses.append(float(value_loss.item()))

        row = {
            "epoch": epoch,
            "decisions": n_decisions,
            "policy_loss": round(float(np.mean(p_losses)), 4),
            "top1_acc": round(float(np.mean(accs)), 4),
            "value_loss": round(float(np.mean(v_losses)), 4),
        }
        history.append(row)
        line = json.dumps(row)
        print(line, flush=True)
        with log_path.open("a") as f:
            f.write(line + "\n")

    checkpoint = {
        "model": net.state_dict(),
        "update": 0,
        "decisions": n_decisions,
        "args": vars(args),
        "version": M.VERSION,
        "net": net_config(args),
        "lookahead": False,
    }
    tmp_path = out_dir / "model.tmp"
    final_path = out_dir / "model.pt"
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(final_path)
    return final_path, history


if __name__ == "__main__":
    run_pretrain()
