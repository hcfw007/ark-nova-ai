# Ark Nova AI

A rules engine for the board game **Ark Nova** and an AI that learns to play it by reinforcement learning
(PPO self-play), with a browser board to play against it.

**Demo: [collinfeng.com/ark-nova-ai](https://collinfeng.com/ark-nova-ai/)**: play against the AI in the
browser (guest play, no account needed when the server has a free place).

- **Engine** (`arknova/`): the base game for 2 players, all base maps (Map 0, maps 1-8 and A) with their
  special rules, cards, sponsors, conservation projects and final scoring. Two map tokens are not
  certain: Map 3's rotate-card token is read as an upgrade (not confirmed by a written source), and Map 7's
  animal-silhouette token with a 2 has an unknown meaning and no effect for now. Every decision is a list of legal
  options, so bots, networks and people play through the same interface.
- **Bots** (`arknova/bot.py`): a greedy bot and a look-ahead (beam) bot, used as baselines.
- **Reinforcement learning** (`arknova/rl/`, `tools/train_ppo.py`): an observation encoder, a policy/value
  network that scores each legal option, and asynchronous PPO self-play on many CPU workers and one GPU;
  multi-map training, weight averaging, benchmarks against fixed opponents.
- **Board** (`web/`, `arknova/play/`): React front end and FastAPI server. Play against a trained network
  or a bot, with the network's hints and move analysis; English and Simplified Chinese interface.

Unofficial fan project, not affiliated with the designer (Mathias Wigge) or the publishers (Feuerland Spiele,
Capstone Games). Buy the game, or play it on [Board Game Arena](https://boardgamearena.com/gamepanel?game=arknova).

## What is new here, and what is not

This is an engineering project: it applies established reinforcement-learning methods to Ark Nova. No
new algorithm is claimed. What it contributes is a complete, tested engine for the base game, an encoder
and training setup that make the game learnable on one PC (about 40,000 decisions per second), a board to
play against the result, and measurements of what helped and what did not for this game.

The methods come from:

- **PPO** (Schulman et al., 2017), run **asynchronously**: workers play while a separate learner trains on
  slightly older games, as in IMPALA (Espeholt et al., 2018) and Sample Factory (Petrenko et al., 2020).
- **Self-play** with a zero-sum two-player return, as in TD-Gammon and AlphaZero.
- **Potential-based reward shaping** (Ng, Harada & Russell, 1999), set up so that a game's return is the
  win or loss alone.
- **Scoring each legal option** with one network, the usual approach for large, changing action sets
  (action embeddings, e.g. Dulac-Arnold et al., 2015).
- A **league** of agents and exploiters, after AlphaStar (Vinyals et al., 2019); tried and set aside here.
- **Weight averaging** (an exponential moving average of the weights; Polyak averaging).
- One network trained on **several maps** (multi-task training).

Results are empirical findings about this game (for example, how much training on other maps transfers to a
given map), not general claims.

## Setup

Python 3.11+ and [PyTorch](https://pytorch.org) (install it for your platform first), then:

```bash
pip install -r requirements.txt
```

### Card data

The card data is the game's content, so it is not in this repository. Two scripts rebuild it locally from
the fan-made card list by [Ender-Wiggin2019](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards):

```bash
python tools/fetch_data.py     # downloads its card sources (pinned commit) to data/raw/ (git-ignored)
python tools/build_cards.py    # writes data/cards.json, data/cards_base.json, and data/action_variants.json
```

`build_cards.py` also reads `data/overrides.json`, values taken from the printed cards that the text
source lacks (building shapes, project slot sizes, a few sponsor effects).

## Marine Worlds & 3–4 Player Support

This fork extends the engine, bots, RL environment/encoder, and play layer with the **Marine Worlds**
expansion and **3–4 player** games (while keeping the base 2-player game as the default):

- **Engine** (`arknova/engine.py`): `new_game(n_players=3, seed=0, marine_worlds=True, action_variants=None, draft_actions=True)`
  supports 2–4 players and full *Marine Worlds* rules: Small/Large Aquariums, Wave display flushing,
  Mark tokens, Reef Dweller ripple triggers, 6 Special Search Universities, Reputation-15 & 6 new bonus
  tiles, 32 Sea/MW animals, 16 sponsors (`265`–`280`), 7 projects (`133`–`139` including Management Plans),
  6 new + 6 revised final scoring cards, and all 20 asymmetric action variants (with initial draft).
- **Bots & Benchmarks** (`arknova/bot.py`, `tools/compare_bots.py`): `play_game(..., marine_worlds=True)` and
  `python tools/compare_bots.py default default --players 3 --marine-worlds --seeds 6`.
- **RL** (`arknova/rl/encode_multi.py`, `arknova/rl/model_multi.py`, `arknova/rl/env.py`, `arknova/rl/advisor.py`):
  Version-4 fixed-width 2–4 player + *Marine Worlds* encoder/network with per-seat GAE (`multi_seat_advantages`)
  and zero-sum multi-player rank outcomes. Base 2-player v3 encoding (`arknova/rl/encode.py`) remains
  untouched for backward compatibility.
- **Play layer** (`arknova/play/`): `Game(..., n_players=3, marine_worlds=True)` and `/api/new` accept
  `n_players` (`2..4`) and `marine_worlds` (`bool`), and automatically load Version-4 checkpoints.

### 4-Player Marine Worlds Self-Play Training & Inference

```bash
# 1. Behavior Cloning warm-start from GreedyBot trajectories
python tools/pretrain_bc_multi.py --out experiments/ppo/mw4p_bc --games 64 --players 4 --workers 6

# 2. 4-player Marine Worlds self-play PPO (supports periodic --resume continuation)
python tools/train_ppo_multi.py --out experiments/ppo/mw4p_gen1 --init experiments/ppo/mw4p_bc/model.pt \
    --players 4 --marine-worlds --minutes 60 --workers 8
python tools/train_ppo_multi.py --out experiments/ppo/mw4p_gen1 --resume --minutes 120 --workers 8

# 3. Evaluate against 3 GreedyBots and score moves via local Advisor
python tools/eval_multi.py experiments/ppo/mw4p_gen1/model.pt --games 16 --players 4 --marine-worlds
python -m arknova.rl.advisor --checkpoint experiments/ppo/mw4p_gen1/model.pt --players 4 --marine-worlds
```

## Tests

```bash
python -m pytest -q            # fast tests (about 30 s)
python -m pytest -q -m ""      # everything, including whole-game tests
```

## Training

```bash
python tools/train_ppo.py --out experiments/ppo/run1 --max-decisions 1000000000 --minutes 600 \
    --lr 2.6e-4 --bench ""
```

`--maps all` trains one network on every map. `python tools/train_ppo.py --help` lists every option
(network size, value targets, learning-rate schedule, weight averaging, benchmarks). A run writes its log
(`history.jsonl`), checkpoints (`model_<N>M.pt`) and weight averages (`ema_<N>M.pt`) to its folder;
`tools/plot_runs.py` plots the curves and `tools/rl_panel.py` plays checkpoints and bots against each other.

Training is CPU-bound in the game engine: about 40,000 decisions per second with 32 worker processes and
one GPU, so a billion decisions takes 7-9 hours.

## Playing on the board

```bash
python -m arknova.play.server --checkpoint experiments/ppo/run1/model.pt   # game server on :8765
cd web && pnpm install && pnpm dev                                          # board on http://localhost:5173
```

Without a trained network, `--checkpoint greedy` (or `beam_2x3`, `beam_3x8`) plays against a built-in bot.
Trained networks are not distributed; train one as above.

See [web/README.md](web/README.md).

## Notes

Some code comments refer to design notes under `docs/`; those notes are not part of this repository.

## License

MIT for the code in this repository ([LICENSE](LICENSE)). Ark Nova itself, its card texts and artwork belong
to their owners and are not covered by this license. `data/maps/*.json` (map layouts) and
`data/overrides.json` (values read from the printed cards) are our own transcriptions of game components,
included only so that the engine can run; the rights to the game's content stay with its owners.
