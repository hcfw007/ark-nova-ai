"""Multi-player (2-4p) Marine Worlds self-play PPO trainer using Version-4 encoder/network.

Key differences from 2-player `tools/train_ppo.py`:
- Uses `encode_multi` + `model_multi` (Version 4) with fixed 3 turn-relative opponent slots and
  full Marine Worlds features (aquariums, wave, marks, reefs, special universities, action variants).
- Uses `per_seat_rewards=True` in `VecEnv` and per-seat `multi_seat_advantages(...)` GAE so all
  4 seats receive exact same-seat value bootstrapping and exact terminal rank outcomes without
  2-player zero-sum sign flipping.
- Supports BC warm-start (`--init`), seamless periodic continuation (`--resume`), EMA weights,
  historical opponent pool (`--pool-fraction`), and periodic 4-player evaluation against GreedyBot.

Usage:
    python tools/train_ppo_multi.py --out experiments/ppo/mw4p_gen1 --players 4 --marine-worlds \
        --init experiments/ppo/mw4p_bc/model.pt --minutes 60 --workers 8
    python tools/train_ppo_multi.py --out experiments/ppo/mw4p_gen1 --resume --minutes 120 --workers 8
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import arknova  # noqa: E402,F401
from arknova import tables as T  # noqa: E402
from arknova.rl import encode_multi, model_multi as M  # noqa: E402
from arknova.rl.env import VecEnv  # noqa: E402
from arknova.rl.league import multi_seat_advantages  # noqa: E402
from tools.eval_multi import evaluate_checkpoint  # noqa: E402

OPTION_KEYS = encode_multi.OPTION_KEYS
STATE_KEYS = encode_multi.STATE_KEYS
FLAT_KEYS = (*STATE_KEYS, *OPTION_KEYS, "counts", "logp")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Multi-player Marine Worlds self-play PPO trainer (v4).")
    parser.add_argument("--out", default="experiments/ppo/mw4p_v1")
    parser.add_argument("--players", type=int, default=4, choices=(2, 3, 4))
    parser.add_argument("--marine-worlds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--maps", default="all", help="comma-separated maps or 'all'")
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--max-decisions", type=int, default=0)
    parser.add_argument("--max-updates", type=int, default=0, help="stop after N updates if > 0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--per-worker", type=int, default=4)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--steps", type=int, default=128, help="decisions per game per update")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--lr-decay-start", type=float, default=0.7)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--lam", type=float, default=0.97)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--dual-clip", type=float, default=3.0)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--entropy-final", type=float, default=None)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--shaping", type=float, default=1.0)
    parser.add_argument("--zero-final-potential", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema", type=float, default=0.995)
    parser.add_argument("--pool-fraction", type=float, default=0.25)
    parser.add_argument("--pool-every", type=int, default=15)
    parser.add_argument("--pool-size", type=int, default=16)
    parser.add_argument("--separate-value", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--input-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--small-policy-init", action="store_true")
    parser.add_argument("--policy-layers", type=int, default=1)
    parser.add_argument("--set-attention", type=int, default=1)
    parser.add_argument("--privileged-value", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lookahead", action="store_true")
    parser.add_argument("--trunk-hidden", type=int, default=512)
    parser.add_argument("--state-dim", type=int, default=256)
    parser.add_argument("--init", default=None, help="initial checkpoint weights (e.g. BC warm-start)")
    parser.add_argument("--resume", action="store_true", help="resume from OUT/model.pt")
    parser.add_argument("--eval-every", type=int, default=25, help="updates between GreedyBot evals (0 disables)")
    parser.add_argument("--eval-games", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="cpu, auto, cuda, or mps")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def resolve_device(spec):
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no CUDA GPU visible to PyTorch; pass --device cpu")
    if spec == "mps" and not torch.backends.mps.is_available():
        sys.exit("MPS not available in this process; pass --device cpu")
    return torch.device(spec)


def train_maps(maps_arg):
    return tuple(encode_multi.MAP_NAMES) if maps_arg == "all" else tuple(maps_arg.split(","))


def net_config(args):
    return {
        "separate_value": args.separate_value,
        "input_norm": args.input_norm,
        "small_policy_init": args.small_policy_init,
        "policy_layers": args.policy_layers,
        "set_attention": args.set_attention,
        "privileged_value": args.privileged_value,
        "trunk_hidden": args.trunk_hidden,
        "state_dim": args.state_dim,
    }


def subset(batch, chosen):
    counts = batch["counts"]
    starts = counts.cumsum(0) - counts
    c = counts[chosen]
    first = c.cumsum(0) - c
    rows = torch.repeat_interleave(starts[chosen] - first, c) + torch.arange(int(c.sum()), device=counts.device)
    out = {k: batch[k][chosen] for k in STATE_KEYS}
    out.update({k: batch[k][rows] for k in OPTION_KEYS})
    out["counts"] = c
    return out


def action_shares(games):
    totals = dict.fromkeys(T.ACTIONS, 0)
    for g in games:
        for name, n in g.get("actions", {}).items():
            totals[name] = totals.get(name, 0) + n
    count = sum(totals.values())
    return {f"share_{name}": round(n / count, 3) for name, n in totals.items()} if count else {}


def _load_path(p):
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def run_train(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = _load_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(out_dir / "train.log", "a", buffering=1)

    def say(msg):
        log_file.write(msg + "\n")
        print(msg, flush=True)

    # Restore architecture config automatically if resuming or initializing from an existing v4 checkpoint
    init_ckpt = None
    resuming = bool(args.resume and (out_dir / "model.pt").exists())
    if resuming:
        init_ckpt = torch.load(out_dir / "model.pt", map_location=device, weights_only=True)
    elif args.init:
        init_ckpt = torch.load(_load_path(args.init), map_location=device, weights_only=True)

    cfg = dict(init_ckpt["net"]) if (init_ckpt is not None and "net" in init_ckpt) else net_config(args)
    privileged = bool(cfg.get("privileged_value", False))
    net = M.Net(**cfg).to(device)
    net.lookahead = args.lookahead
    optimiser = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    ema = copy.deepcopy(net).eval().requires_grad_(False) if args.ema else None

    update_count, total_decisions = 0, 0
    if resuming:
        net.load_state_dict(init_ckpt["model"])
        if ema is not None:
            ema.load_state_dict(init_ckpt.get("ema", init_ckpt["model"]))
        if "optimiser" in init_ckpt:
            optimiser.load_state_dict(init_ckpt["optimiser"])
        update_count = int(init_ckpt.get("update", 0))
        total_decisions = int(init_ckpt.get("decisions", 0))
        say(json.dumps({"event": "resume", "update": update_count, "decisions": total_decisions}))
    elif init_ckpt is not None:
        net.load_state_dict(init_ckpt["model"])
        if ema is not None:
            ema.load_state_dict(net.state_dict())
        say(json.dumps({"event": "init", "from": str(args.init)}))

    maps = train_maps(args.maps)
    envs = VecEnv(
        args.workers, args.per_worker, seed=args.seed, groups=args.groups, lookahead=args.lookahead,
        privileged=privileged, zero_final=args.zero_final_potential, aux=False, maps=maps,
        n_players=args.players, marine_worlds=args.marine_worlds, per_seat_rewards=True,
    )
    n = envs.n_group
    say(f"start v4 PPO: players={args.players}, marine_worlds={args.marine_worlds}, device={device}, "
        f"games={envs.n}, params={sum(p.numel() for p in net.parameters()):,}")

    pool = []
    pool_net = M.Net(**cfg).to(device).eval()
    pool_games = np.arange(n) < round(args.pool_fraction * n)
    hero_seat = np.arange(n) % args.players  # in pooled games, all seats != hero_seat use a past snapshot

    observed = [envs.observe(g) for g in range(args.groups)]
    obs, players = [o for o, _ in observed], [p for _, p in observed]
    recent = []
    started = time.time()
    session_updates = 0

    try:
        while True:
            if args.minutes > 0 and time.time() - started >= args.minutes * 60:
                break
            if args.max_decisions and total_decisions >= args.max_decisions:
                break
            if args.max_updates and session_updates >= args.max_updates:
                break

            session_updates += 1
            update_count += 1
            t_batch_start = time.time()

            if args.max_updates:
                progress = min(1.0, session_updates / args.max_updates)
            elif args.max_decisions:
                progress = min(1.0, total_decisions / args.max_decisions)
            else:
                progress = min(1.0, (time.time() - started) / max(args.minutes * 60, 1e-6))

            start_frac = args.lr_decay_start
            lr_factor = 1.0 if progress <= start_frac or start_frac >= 1 else max(0.0, (1 - progress) / (1 - start_frac))
            for pg in optimiser.param_groups:
                pg["lr"] = args.lr * lr_factor
            entropy_weight = (args.entropy if args.entropy_final is None
                              else args.entropy + (args.entropy_final - args.entropy) * progress)

            if pool_games.any() and update_count % args.pool_every == 1:
                pool.append(copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()}))
                del pool[:-args.pool_size]
            use_pool = bool(pool_games.any() and len(pool) > 0)
            if use_pool:
                pool_net.load_state_dict(pool[np.random.randint(len(pool))])

            stores = [{k: [] for k in (*FLAT_KEYS, "picked", "value", "reward", "done", "player", "trainable")}
                      for _ in range(args.groups)]
            offsets = [0] * args.groups
            all_infos = []
            t_act, t_env = 0.0, 0.0
            net.eval()

            def act(g):
                nonlocal t_act
                tick = time.time()
                store = stores[g]
                batch = M.to_tensors(obs[g], device)
                with torch.no_grad():
                    logits, owner, value = net(batch)
                    logp = M.log_probabilities(logits, owner, n)
                    action, picked = M.sample(logp, owner, batch["counts"])
                actions = action.cpu().numpy()
                trainable = np.ones(n, dtype=bool)
                if use_pool:
                    theirs = np.flatnonzero(pool_games & (players[g] != hero_seat))
                    if len(theirs):
                        with torch.no_grad():
                            sub = subset(batch, torch.as_tensor(theirs, device=device))
                            sub_logits, sub_owner, _ = pool_net(sub)
                            sub_logp = M.log_probabilities(sub_logits, sub_owner, len(theirs))
                            actions[theirs] = M.sample(sub_logp, sub_owner, sub["counts"])[0].cpu().numpy()
                        trainable[theirs] = False
                store["trainable"].append(trainable)
                for k in (*STATE_KEYS, *OPTION_KEYS, "counts"):
                    store[k].append(batch[k])
                store["picked"].append(picked + offsets[g])
                store["logp"].append(logp[picked])
                store["value"].append(value.cpu().numpy())
                store["player"].append(players[g])
                offsets[g] += int(obs[g]["counts"].sum())
                envs.send_step(g, actions, args.shaping)
                t_act += time.time() - tick

            def receive(g):
                nonlocal t_env
                tick = time.time()
                obs[g], players[g], reward, done, infos = envs.recv_step()
                stores[g]["reward"].append(reward)
                stores[g]["done"].append(done)
                all_infos.extend(infos)
                t_env += time.time() - tick

            for g in range(args.groups):
                act(g)
            for _ in range(args.steps - 1):
                for g in range(args.groups):
                    receive(g)
                    act(g)
            for g in range(args.groups):
                receive(g)

            # Compute per-seat multi-player GAE and build flat training batch
            all_values, all_adv, all_valid, all_trainable = [], [], [], []
            parts, rows_before = [], 0
            for g in range(args.groups):
                store = stores[g]
                with torch.no_grad():
                    last_value = net(M.to_tensors(obs[g], device))[2].cpu().numpy()
                rewards_arr = np.stack(store["reward"])  # [T, n, n_players]
                values_arr = np.stack(store["value"])    # [T, n]
                dones_arr = np.stack(store["done"])      # [T, n]
                players_arr = np.stack(store["player"])  # [T, n]
                adv_arr, valid_arr = multi_seat_advantages(
                    rewards_arr, values_arr, dones_arr, players_arr,
                    last_value, players[g], args.players, args.gamma, args.lam,
                )
                all_values.append(values_arr.reshape(-1))
                all_adv.append(adv_arr.reshape(-1))
                all_valid.append(valid_arr.reshape(-1))
                all_trainable.append(np.concatenate(store["trainable"]))

                part = {k: torch.cat(store[k]) for k in FLAT_KEYS}
                part["picked"] = torch.cat(store["picked"]) + rows_before
                rows_before += int(part["counts"].sum())
                parts.append(part)

            flat = {k: torch.cat([p[k] for p in parts]) for k in (*FLAT_KEYS, "picked")}
            values_np = np.concatenate(all_values)
            adv_np = np.concatenate(all_adv)
            valid_np = np.concatenate(all_valid)
            trainable_np = np.concatenate(all_trainable)
            returns_np = adv_np + values_np

            all_returns = torch.as_tensor(returns_np, device=device, dtype=torch.float32)
            all_adv_t = torch.as_tensor(adv_np, device=device, dtype=torch.float32)
            all_valid_t = torch.as_tensor(valid_np, device=device, dtype=torch.float32)
            all_policy_mask = torch.as_tensor(valid_np & trainable_np, device=device, dtype=torch.float32)

            counts = flat["counts"]
            starts = counts.cumsum(0) - counts
            decisions = len(counts)
            total_decisions += decisions

            t_learn_start = time.time()
            net.train()
            minibatches = max(1, min(args.minibatches, decisions // 128))
            stats = []
            for _ in range(args.epochs):
                order = torch.randperm(decisions, device=device)
                for chunk in order.tensor_split(minibatches):
                    c = counts[chunk]
                    first = c.cumsum(0) - c
                    rows = torch.repeat_interleave(starts[chunk] - first, c) + torch.arange(int(c.sum()), device=device)
                    batch = {k: flat[k][chunk] for k in STATE_KEYS}
                    batch.update({k: flat[k][rows] for k in OPTION_KEYS})
                    batch["counts"] = c
                    picked = first + (flat["picked"][chunk] - starts[chunk])
                    old_logp = flat["logp"][chunk]
                    target = all_returns[chunk]
                    vm = all_valid_t[chunk]
                    pm = all_policy_mask[chunk]
                    a = all_adv_t[chunk]
                    pm_count = pm.sum()
                    if pm_count > 1:
                        a_mean = (a * pm).sum() / pm_count
                        a_var = ((a - a_mean).pow(2) * pm).sum() / pm_count
                        a = (a - a_mean) / (a_var.sqrt() + 1e-8)

                    logits, owner, value = net(batch)
                    logp = M.log_probabilities(logits, owner, len(chunk))
                    ratio = (logp[picked] - old_logp).exp()
                    surrogate = torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
                    if args.dual_clip:
                        surrogate = torch.where(a < 0, torch.max(surrogate, args.dual_clip * a), surrogate)
                    policy_loss = -(surrogate * pm).sum() / pm_count.clamp(min=1)
                    value_loss = 0.5 * ((value - target).pow(2) * vm).sum() / vm.sum().clamp(min=1)
                    ent = (M.entropy(logp, owner, len(chunk)) * pm).sum() / pm_count.clamp(min=1)
                    loss = policy_loss + args.value_weight * value_loss - entropy_weight * ent
                    if not torch.isfinite(loss):
                        say(json.dumps({"event": "skipped_minibatch", "update": update_count}))
                        continue
                    optimiser.zero_grad()
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimiser.step()
                    with torch.no_grad():
                        log_ratio = logp[picked] - old_logp
                        approx_kl = (((ratio - 1) - log_ratio) * pm).sum().item() / max(float(pm_count.item()), 1.0)
                        clip_frac = ((((ratio - 1).abs() > args.clip).float()) * pm).sum().item() / max(float(pm_count.item()), 1.0)
                    stats.append((policy_loss.item(), value_loss.item(), ent.item(), approx_kl, clip_frac, float(grad_norm)))

            if ema is not None:
                decay = min(args.ema, (1 + update_count) / (10 + update_count))
                with torch.no_grad():
                    for avg, now in zip(ema.state_dict().values(), net.state_dict().values()):
                        if avg.dtype.is_floating_point:
                            avg.lerp_(now, 1 - decay)
                        else:
                            avg.copy_(now)

            t_learn = time.time() - t_learn_start
            wall = time.time() - t_batch_start
            recent = (recent + all_infos)[-200:]
            mean = np.mean(stats, axis=0) if stats else [float("nan")] * 6
            valid_idx = valid_np
            explained = (1.0 - np.var(returns_np[valid_idx] - values_np[valid_idx]) / (np.var(returns_np[valid_idx]) + 1e-8)
                         if valid_idx.any() else 0.0)
            row = {
                "update": update_count,
                "decisions": total_decisions,
                "seconds": round(time.time() - started, 1),
                "per_second": round(decisions / max(wall, 1e-6)),
                "valid_frac": round(float(valid_np.mean()), 3),
                "time_env": round(t_env, 2),
                "time_act": round(t_act, 2),
                "time_learn": round(t_learn, 2),
                "policy_loss": round(float(mean[0]), 4),
                "value_loss": round(float(mean[1]), 4),
                "entropy": round(float(mean[2]), 3),
                "explained": round(float(explained), 3),
                "approx_kl": round(float(mean[3]), 5),
                "clip_frac": round(float(mean[4]), 4),
                "grad_norm": round(float(mean[5]), 3),
                "lr": optimiser.param_groups[0]["lr"],
                "pool": len(pool) if use_pool else 0,
            }
            if recent:
                row.update(
                    games=len(recent),
                    finished=round(float(np.mean([g["finished"] for g in recent])), 2),
                    score=round(float(np.mean([np.mean(g["scores"]) for g in recent])), 1),
                    best_score=round(float(np.mean([max(g["scores"]) for g in recent])), 1),
                )
                row.update(action_shares(recent))

            do_eval = bool(args.eval_every and update_count % args.eval_every == 0)
            if do_eval:
                eval_net = ema if ema is not None else net
                eval_net.lookahead = args.lookahead
                ev = evaluate_checkpoint(
                    (eval_net, encode_multi), games=args.eval_games, n_players=args.players,
                    marine_worlds=args.marine_worlds, opponent="greedy", maps=maps,
                    device=str(device), seed=1000 + update_count,
                )
                row.update(
                    eval_win_rate=ev["win_rate"],
                    eval_avg_rank=ev["avg_rank"],
                    eval_avg_score=ev["avg_score"],
                    eval_margin=ev["margin_vs_best_opp"],
                )

            line = json.dumps(row)
            say(line)
            with (out_dir / "history.jsonl").open("a") as hf:
                hf.write(line + "\n")

            checkpoint = {
                "model": net.state_dict(),
                "update": update_count,
                "decisions": total_decisions,
                "args": vars(args),
                "version": M.VERSION,
                "net": cfg,
                "lookahead": args.lookahead,
            }
            if do_eval:
                tag = f"{total_decisions // 1_000_000}M" if total_decisions >= 1_000_000 else f"{total_decisions // 1000}K"
                torch.save(checkpoint, out_dir / f"model_{tag}.pt")
                if ema is not None:
                    torch.save({**checkpoint, "model": ema.state_dict(), "ema_of": "model"}, out_dir / f"ema_{tag}.pt")
            if ema is not None:
                checkpoint["ema"] = ema.state_dict()
            checkpoint["optimiser"] = optimiser.state_dict()
            tmp_path = out_dir / "model.tmp"
            torch.save(checkpoint, tmp_path)
            tmp_path.replace(out_dir / "model.pt")
    finally:
        envs.close()
        say(f"done: updates={update_count}, decisions={total_decisions:,} in {time.time() - started:.1f}s")
        log_file.close()

    return out_dir / "model.pt"


if __name__ == "__main__":
    run_train()
