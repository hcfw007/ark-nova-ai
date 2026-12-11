"""Evaluate a Version-4 checkpoint in 2-4 player Marine Worlds games against GreedyBot,
LookaheadBot, or another checkpoint.

Usage:
    python tools/eval_multi.py experiments/ppo/mw4p_gen1/model.pt --games 16 --players 4 --marine-worlds
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import arknova  # noqa: E402,F401
from arknova import bot, engine as G  # noqa: E402
from arknova.rl import encode_multi, match, model as model_v3  # noqa: E402
from arknova.rl.env import MAX_DECISIONS, seat_outcomes  # noqa: E402


def _net_choose(net, encoder, state, options, device):
    extra = {"lookahead": True} if getattr(net, "lookahead", False) else {}
    batch = model_v3.to_tensors(encoder.collate([encoder.observe(state, options, privileged=False, **extra)]), device)
    with torch.no_grad():
        logits, _, _ = net(batch)
    return int(logits.argmax())


def evaluate_checkpoint(checkpoint_or_pair, games=16, n_players=4, marine_worlds=True,
                        opponent="greedy", maps=("map0",), device="cpu", seed=1000):
    """Play `games` rotated-seat games against `n_players - 1` opponents.

    Returns summary dict with win_rate (1st place share), avg_rank (1..n_players),
    avg_score, margin_vs_best_opp, outcomes_mean, and finished count.
    """
    dev = torch.device(device)
    if isinstance(checkpoint_or_pair, tuple):
        net, encoder = checkpoint_or_pair
    else:
        net, encoder = match.load(checkpoint_or_pair, dev)
    net.eval()

    opp_net_pair = None
    if opponent not in ("greedy", "beam_1x2"):
        opp_net_pair = match.load(opponent, dev)
        opp_net_pair[0].eval()

    wins, ranks, my_scores, margins, my_outcomes = [], [], [], [], []
    finished = 0
    for g in range(games):
        seat = g % n_players
        deal_seed = seed + g // n_players
        map_name = maps[(g // n_players) % len(maps)]
        rng = random.Random(deal_seed * 997 + g)
        state = G.new_game(n_players, seed=deal_seed, map_name=map_name, marine_worlds=marine_worlds)
        state.log = None
        state.cache_options = True

        if opp_net_pair is None:
            opp_bots = {
                q: (bot.LookaheadBot(depth=1, width=2, variants=4, follow=4)
                    if opponent == "beam_1x2" else bot.GreedyBot())
                for q in range(n_players) if q != seat
            }
        else:
            opp_bots = None

        decisions = 0
        while not state.over and decisions < MAX_DECISIONS:
            options = G.legal_options(state)
            if len(options) == 1:
                G.step(state, options[0])
                continue
            p = state.stack[-1].player
            if p == seat:
                idx = _net_choose(net, encoder, state, options, dev)
                G.step(state, options[idx])
            elif opp_net_pair is not None:
                idx = _net_choose(opp_net_pair[0], opp_net_pair[1], state, options, dev)
                G.step(state, options[idx])
            else:
                opt = opp_bots[p].choose(state, rng)
                G.step(state, opt)
            decisions += 1

        if state.over:
            finished += 1
            scores = [pl.victory_points for pl in state.players]
            outcomes = seat_outcomes(state)
            winners = G.winners(state)
            wins.append(1.0 / len(winners) if seat in winners else 0.0)
            keys = [(pl.victory_points, pl.projects_supported) for pl in state.players]
            better = sum(1 for q in range(n_players) if q != seat and keys[q] > keys[seat])
            tied = sum(1 for q in range(n_players) if q != seat and keys[q] == keys[seat])
            ranks.append(1.0 + better + 0.5 * tied)
            my_scores.append(scores[seat])
            best_other = max(scores[q] for q in range(n_players) if q != seat)
            margins.append(scores[seat] - best_other)
            my_outcomes.append(outcomes[seat])
        else:
            wins.append(0.0)
            ranks.append((n_players + 1) / 2.0)
            my_scores.append(state.players[seat].victory_points)
            margins.append(0.0)
            my_outcomes.append(0.0)

    return {
        "games": games,
        "finished": finished,
        "players": n_players,
        "marine_worlds": marine_worlds,
        "opponent": str(opponent),
        "win_rate": round(float(np.mean(wins)), 3),
        "avg_rank": round(float(np.mean(ranks)), 2),
        "avg_score": round(float(np.mean(my_scores)), 1),
        "margin_vs_best_opp": round(float(np.mean(margins)), 1),
        "outcomes_mean": round(float(np.mean(my_outcomes)), 3),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a v4 checkpoint in 2-4p Marine Worlds.")
    parser.add_argument("checkpoint")
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--players", type=int, default=4, choices=(2, 3, 4))
    parser.add_argument("--marine-worlds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--opponent", default="greedy", help="greedy, beam_1x2, or another checkpoint path")
    parser.add_argument("--maps", default="map0", help="comma-separated maps or 'all'")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args(argv)
    maps = tuple(encode_multi.MAP_NAMES) if args.maps == "all" else tuple(args.maps.split(","))
    t0 = time.time()
    summary = evaluate_checkpoint(
        args.checkpoint, games=args.games, n_players=args.players, marine_worlds=args.marine_worlds,
        opponent=args.opponent, maps=maps, device=args.device, seed=args.seed,
    )
    summary["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
