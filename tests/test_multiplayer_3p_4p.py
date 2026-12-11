"""Tests for 3-player and 4-player Marine Worlds gameplay across engine, bot, RL (encode_multi
& SelfPlayEnv), play (Game & view), and BGA 3-player Marine Worlds pilot scenario parity."""
import random

import numpy as np

from arknova import bot, cards, effects as E, engine as G, state as S, tables as T
from arknova.play.ai import HeuristicAI
from arknova.play.game import Game
from arknova.play import view
from arknova.rl import encode_multi
from arknova.rl.env import SelfPlayEnv


def test_3p_and_4p_marine_worlds_random_and_bot_playouts():
    for n in (3, 4):
        s = G.new_game(n, seed=42 + n, marine_worlds=True)
        assert s.n == n
        assert T.BREAK_TRACK[n] == (12 if n == 3 else 15)
        assert len(s.base_projects) == T.BASE_PROJECTS[n]
        # 3p/4p have NO blocked slots on base projects (only 2p blocks slots)
        for cid in s.base_projects:
            assert "blocked" not in s.project_tokens[cid].values()

        # GreedyBot full playout
        bots = [bot.GreedyBot() for _ in range(n)]
        st, reason = bot.play_game(bots, seed=7 + n, max_turns_each=60, marine_worlds=True)
        assert st.n == n
        assert len(bot.profile(st)) == n
        assert reason == "finished" or st.over or "stopped" in reason

        # LookaheadBot depth=1 playout
        lbots = [bot.LookaheadBot(depth=1, width=2, variants=4, follow=4) for _ in range(n)]
        st2, reason2 = bot.play_game(lbots, seed=17 + n, max_turns_each=45, marine_worlds=True)
        assert st2.n == n
        assert reason2 == "finished" or st2.over or "stopped" in reason2


def test_encode_multi_shapes_collate_and_hidden_info_isolation():
    expected = encode_multi.sizes()
    obs_list = []
    for n in (2, 3, 4):
        s = G.new_game(n, seed=100 + n, marine_worlds=True, draft_actions=False)
        while not s.over and s.stack[-1].kind != "turn":
            G.step(s, G.legal_options(s)[0])
        o = encode_multi.observe(s, lookahead=True, privileged=False)
        assert len(o["scalars"]) == expected["scalars"]
        assert len(o["maps"]) == expected["maps"]
        assert len(o["sets"]) == expected["sets"]
        assert o["option_effects"].shape[1] == expected["option_effects"]
        # Unprivileged observations must zero all privileged tensors
        assert not np.any(o["priv_sets"])
        assert not np.any(o["priv_positions"])
        assert not np.any(o["priv_scalars"])
        obs_list.append(o)

    batch = encode_multi.collate(obs_list)
    assert batch["scalars"].shape == (3, expected["scalars"])
    assert batch["maps"].shape == (3, expected["maps"])
    assert int(batch["counts"].sum()) == len(batch["option_words"])

    # Hidden info isolation: mutating opponents' hands, final cards, and deck order must NOT change
    # unprivileged observe(..., lookahead=False, privileged=False)
    s3 = G.new_game(3, seed=55, marine_worlds=True, draft_actions=False)
    while not s3.over and s3.stack[-1].kind != "turn":
        G.step(s3, G.legal_options(s3)[0])
    p = s3.stack[-1].player
    o_before = encode_multi.observe(s3, lookahead=False, privileged=False)

    s3_mod = S.clone(s3)
    rng = random.Random(999)
    rng.shuffle(s3_mod.deck)
    for pl in s3_mod.players:
        if pl.idx != p:
            pl.hand = list(reversed(pl.hand))
            pl.final_cards = list(reversed(pl.final_cards))
    o_after = encode_multi.observe(s3_mod, lookahead=False, privileged=False)
    for k in encode_multi.STATE_KEYS + encode_multi.OPTION_KEYS:
        assert np.array_equal(o_before[k], o_after[k]), f"Hidden info leaked into key {k}"

    # Privileged mode DOES populate priv_sets
    o_priv = encode_multi.observe(s3, lookahead=False, privileged=True)
    assert np.any(o_priv["priv_sets"])


def test_selfplay_env_3p_and_4p_marine_worlds():
    for n in (3, 4):
        env = SelfPlayEnv(seed=10 + n, n_players=n, marine_worlds=True)
        assert env.encoder is encode_multi
        rng = random.Random(20 + n)
        for _ in range(40):
            obs = env.observe(lookahead=False, privileged=False)
            assert len(obs["option_words"]) == len(env.options)
            _, done, info = env.step(rng.randrange(len(env.options)), shaping=0.5)
            if done:
                assert len(info["scores"]) == n
                break


def test_play_game_and_view_3p_and_4p_marine_worlds():
    for n in (3, 4):
        ai = HeuristicAI("greedy")
        game = Game(ai, seed=30 + n, human=0, map_name="map0", n_players=n, marine_worlds=True)
        b0 = view.board(game)
        assert b0["n_players"] == n
        assert b0["marine_worlds"] is True
        assert len(b0["players"]) == n
        # Play through setup + at least one human turn
        steps = 0
        while not game.state.over and steps < 12:
            if game.turn_done:
                game.end_turn()
            else:
                game.play(0)
            steps += 1
        # Undo & redo work cleanly
        assert game.undo()
        assert game.redo()
        # Save & resume preserve n_players and marine_worlds
        saved = game.to_json()
        assert saved["n_players"] == n and saved["marine_worlds"] is True
        resumed = Game.resume(ai, saved)
        assert resumed.n_players == n and resumed.marine_worlds is True
        assert resumed.state.n == n and resumed.state.marine_worlds is True
        # No opponent setup_keep or setup_action_draft leaks in board log
        b1 = view.board(resumed)
        for line in b1["log"]:
            for q in range(1, n):
                assert not line.startswith(f"P{q} setup_keep")
                assert not line.startswith(f"P{q} setup_action_draft")


def test_bga_3p_marine_worlds_pilot_mechanics():
    """Verify exact 3p Marine Worlds rules observed in BGA pilot cases (922428658, 946444422, 933021303):
    - Break track limit is 12 in 3p; triggering break sets next player after breaker to move first.
    - Reputation is capped at 9 without Cards II (even on Animals II strength 5).
    - Build Variant 1 Side II allows building Petting Zoo + size-1 enclosure + extra pavilion.
    """
    # Case 1 (table 922428658): 3p break track = 12, break rotates first_after_break to (breaker+1)%3
    s = G.new_game(3, seed=922, marine_worlds=True, draft_actions=False)
    while not s.over and s.stack[-1].kind != "turn":
        G.step(s, G.legal_options(s)[0])
    assert T.BREAK_TRACK[s.n] == 12
    s.break_pos = 11
    s.players[0].slots = ["animals", "cards", "build", "association", "sponsors"]
    G.step(s, next(o for o in G.legal_options(s) if o.key == ("act", "sponsors", 0)))
    G.step(s, next(o for o in G.legal_options(s) if o.key[0] == "break"))
    while not s.over and s.stack[-1].kind != "turn":
        G.step(s, G.legal_options(s)[0])
    assert s.break_pos == 0
    assert s.stack[-1].player == 1  # player immediately after breaker (seat 0 -> seat 1)

    # Case 2 (table 946444422): Reputation capped at 9 without Cards II
    s2 = G.new_game(3, seed=946, marine_worlds=True, draft_actions=False)
    while not s2.over and s2.stack[-1].kind != "turn":
        G.step(s2, G.legal_options(s2)[0])
    p0 = s2.players[0]
    p0.reputation = 9
    p0.upgraded.discard("cards")
    E.gain(s2, 0, "reputation", 1)
    assert p0.reputation == 9  # cannot exceed 9 without Cards II

    # Case 3 (table 933021303): Build Variant 1 Side II in 3p
    s3 = G.new_game(3, seed=933, marine_worlds=True, action_variants={0: {"build": 1}}, draft_actions=False)
    while not s3.over and s3.stack[-1].kind != "turn":
        G.step(s3, G.legal_options(s3)[0])
    p0 = s3.players[0]
    p0.upgraded.add("build")
    p0.money = 30
    p0.slots = ["animals", "cards", "association", "sponsors", "build"]
    G.step(s3, next(o for o in G.legal_options(s3) if o.key == ("act", "build", 0)))
    pz = next(o for o in G.legal_options(s3) if o.key[:3] == ("build", "petting_zoo", 3))
    G.step(s3, pz)
    assert any(o.key[:3] == ("build", "enclosure", 1) for o in G.legal_options(s3))
    assert any(o.key[0] == "extra_build" and o.key[1] == "pavilion" for o in G.legal_options(s3))
