"""Local Python & CLI inference advisor for trained Ark Nova RL checkpoints (including v4 2-4p Marine Worlds).

Usage:
    python -m arknova.rl.advisor --checkpoint experiments/ppo/mw4p_gen1/model.pt --players 4 --marine-worlds
"""
import argparse
import json
import math
import random

import torch

from .. import engine as G
from . import match, model as model_v3


class Advisor:
    """Scores every legal option of an Ark Nova state using a trained checkpoint."""

    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        self.net, self.encoder = match.load(checkpoint, self.device)
        self.version = getattr(self.encoder, "VERSION", 3)

    def advise(self, state, options=None, top_k=5):
        if options is None:
            options = G.legal_options(state)
        extra = {"lookahead": True} if getattr(self.net, "lookahead", False) else {}
        obs = self.encoder.observe(state, options, privileged=False, **extra)
        batch = model_v3.to_tensors(self.encoder.collate([obs]), self.device)
        with torch.no_grad():
            logits, _, value = self.net(batch)
        probs = torch.softmax(logits, 0).cpu().tolist()
        val = float(value.flatten()[0])
        if not math.isfinite(val):
            val = 0.0
        order = sorted(range(len(probs)), key=lambda i: -probs[i])
        best = order[0]
        frame = state.stack[-1]
        return {
            "player": frame.player,
            "frame": frame.kind,
            "value": round(val, 4),
            "win_score": round(max(0.0, min(1.0, (val + 1.0) / 2.0)), 4),
            "best_index": best,
            "best_key": options[best].key,
            "best_label": options[best].label,
            "probs": [round(p, 4) for p in probs],
            "top": [
                {
                    "index": i,
                    "key": options[i].key,
                    "label": options[i].label,
                    "prob": round(probs[i], 4),
                }
                for i in order[:top_k]
            ],
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score legal moves with a trained Ark Nova RL checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--players", type=int, default=4, choices=(2, 3, 4))
    parser.add_argument("--marine-worlds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--map", default="map0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15, help="roll out N decisions before advising on a turn")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    advisor = Advisor(args.checkpoint, device=args.device)
    state = G.new_game(args.players, seed=args.seed, map_name=args.map, marine_worlds=args.marine_worlds)
    rng = random.Random(args.seed)
    taken = 0
    while not state.over and (taken < args.steps or state.stack[-1].kind != "turn"):
        opts = G.legal_options(state)
        if len(opts) == 1:
            G.step(state, opts[0])
        else:
            res = advisor.advise(state, opts, top_k=1)
            G.step(state, opts[res["best_index"]])
            taken += 1
    if state.over:
        print(json.dumps({"over": True, "scores": state.scores}))
        return
    res = advisor.advise(state, top_k=args.top_k)
    res["best_key"] = list(res["best_key"])
    for item in res["top"]:
        item["key"] = list(item["key"])
    print(json.dumps({"version": advisor.version, "players": args.players, "marine_worlds": args.marine_worlds,
                      "player": res["player"], "frame": res["frame"], "value": res["value"],
                      "win_score": res["win_score"], "top": res["top"]}, indent=2))


if __name__ == "__main__":
    main()
