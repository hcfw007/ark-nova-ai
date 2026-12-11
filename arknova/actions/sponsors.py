"""Sponsors action: play sponsor cards, or advance the break and take money.

`play_sponsor` is the one way a sponsor enters play (this action, the bonus tile, Okapi
Stable): printed points, unique building, immediate effect and icon triggers. The effects
themselves are registered by card id in sponsor_effects.py and sponsor_rules.py.
"""
from .. import cards, effects as E, sponsor_rules as SR, tables as T
from ..state import Option, pop, push, register_action, register_choice


def _budget(state, p, strength):
    return strength + 1 if E.is_upgraded(state, p, "sponsors") else strength


def building_spots(state, p, card_id):
    """Legal positions for the card's unique building ([] if none); None if the card has no building."""
    spec = cards.card(card_id).get("building")
    if not spec:
        return None
    player = state.players[p]
    return player.zoo.legal_placements(
        "unique", spec["size"], build2="build" in player.upgraded, shape=[tuple(c) for c in spec["shape"]],
        need_rock=spec["rock"], need_water=spec["water"], min_border=spec["min_border"],
        adjacent=spec["needs_adjacency"], any_terrain="219" in player.zoo_cards,
        on_water=bool(spec.get("on_water")))


def can_play(state, p, card_id):
    """Conditions and (for unique buildings) room on the map; level and money are checked by the caller."""
    return (cards.card(card_id)["type"] == "sponsor"
            and cards.unmet_requirements(state.players[p], card_id) == 0
            and building_spots(state, p, card_id) != [])


def play_sponsor(state, p, card_id):
    """Put a sponsor card into play: printed points, unique building, immediate effect, icon triggers.
    The caller has already paid and removed the card from where it came from."""
    player = state.players[p]
    c = cards.card(card_id)
    icons_before = cards.icons(player)
    player.zoo_cards.append(card_id)
    # Icon triggers and the immediate effect run now; the building frame is pushed last so
    # that it is the first choice the player makes.
    E.icons_played(state, p, cards.icons_of(card_id), icons_before)
    if card_id in E.IMMEDIATE:
        E.IMMEDIATE[card_id](state, p)
    for kind in ("reputation", "conservation", "appeal"):
        E.gain(state, p, kind, c[kind])
    if c.get("building"):
        push(state, "sponsor_building", p, card=card_id)


def _level(state, p, card_id):
    return SR.sponsor_level(state, p, card_id)


def _playable(state, p, budget, level_discount=0):
    """(source, card id, extra cost) for sponsor cards the player could play within the level budget."""
    player = state.players[p]
    found = [("hand", c, 0) for c in player.hand]
    if E.is_upgraded(state, p, "sponsors"):
        found += [(("display", i), state.display[i], i + 1) for i in E.cards_in_range(state, p)]
    return [(src, c, extra) for src, c, extra in found
            if cards.card(c)["type"] == "sponsor" and max(0, _level(state, p, c) - level_discount) <= budget
            and player.money >= extra and can_play(state, p, c)]


def feasible(state, p, strength):
    return True  # the break option is always available


def start(state, p, strength):
    v = E.action_variant(state, p, "sponsors")
    upgraded = E.is_upgraded(state, p, "sponsors")
    if v == 2:
        state.turn["sponsors_money_bonus"] = (p, 5 if upgraded else 3)
    push(state, "act_sponsors", p, strength=strength, budget=_budget(state, p, strength), played=0,
         variant=v, upgraded=upgraded, extra_used=False, level_discount=0)


def _v1_options(state, p, upgraded):
    player = state.players[p]
    opts = []
    if player.xtokens >= 1:
        opts.append(Option(("v1_x_to_m",), "Sponsors 1: trade 1 X-token for 5 money"))
        if upgraded:
            opts.append(Option(("v1_x_to_rep",), "Sponsors 1 II: pay 1 X-token for +1 Reputation"))
    if player.money >= 5:
        if player.xtokens < T.MAX_XTOKENS:
            opts.append(Option(("v1_m_to_x",), "Sponsors 1: trade 5 money for 1 X-token"))
        if upgraded:
            opts.append(Option(("v1_m_to_rep",), "Sponsors 1 II: pay 5 money for +1 Reputation"))
    return opts


def _apply_v1(state, p, kind):
    player = state.players[p]
    if kind == "v1_x_to_m":
        player.xtokens -= 1
        E.gain(state, p, "money", 5)
    elif kind == "v1_m_to_x":
        player.money -= 5
        E.gain(state, p, "xtoken", 1)
    elif kind == "v1_x_to_rep":
        player.xtokens -= 1
        E.gain(state, p, "reputation", 1)
    elif kind == "v1_m_to_rep":
        player.money -= 5
        E.gain(state, p, "reputation", 1)


def _v3_sell_options(state, p, upgraded):
    player = state.players[p]
    return [Option(("v3_sell", c), f"Sponsors 3: discard {cards.card(c)['name']} for +4 money")
            for c in sorted(set(player.hand)) if upgraded or cards.card(c)["type"] == "sponsor"]


def _v4_snap_options(state, p):
    player = state.players[p]
    hand_sp = [c for c in sorted(set(player.hand)) if cards.card(c)["type"] == "sponsor"]
    disp_sp = [i for i, c in enumerate(state.display) if c is not None and cards.card(c)["type"] == "sponsor"]
    return [Option(("v4_snap", hc, di),
                   f"Sponsors 4: discard {cards.card(hc)['name']} to take {cards.card(state.display[di])['name']}")
            for hc in hand_sp for di in disp_sp]


def _options(state, frame):
    d = frame.data
    p = frame.player
    player = state.players[p]
    v, upgraded = d.get("variant", 0), d.get("upgraded", False)
    options = []
    if d["played"] == 0:
        options.append(Option(("break",), f"Break {d['strength']} and take money"))
    for src, card_id, extra in _playable(state, p, d["budget"], d.get("level_discount", 0)):
        key = ("play", card_id) if src == "hand" else ("play_display", src[1])
        options.append(Option(key, f"Play {cards.card(card_id)['name']}"))
    if not d.get("extra_used"):
        if v == 1:
            options += _v1_options(state, p, upgraded)
        elif v == 3:
            options += _v3_sell_options(state, p, upgraded)
            if upgraded and player.hand:
                options += [Option(("v3_disc_lv2", c),
                                   f"Sponsors 3 II: discard {cards.card(c)['name']} for -2 sponsor level")
                            for c in sorted(set(player.hand))]
        elif v == 4 and not upgraded:
            options += _v4_snap_options(state, p)
    if d["played"]:
        options.append(Option(("done",), "Finish"))
    return options


def _maybe_push_after(state, p, d):
    if d.get("extra_used"):
        return
    v, upgraded = d.get("variant", 0), d.get("upgraded", False)
    if v == 1 and _v1_options(state, p, upgraded):
        push(state, "sponsors_v1_after", p, upgraded=upgraded)
    elif v == 3 and _v3_sell_options(state, p, upgraded):
        push(state, "sponsors_v3_after", p, upgraded=upgraded)
    elif v == 4 and not upgraded and _v4_snap_options(state, p):
        push(state, "sponsors_v4_after", p)


def _apply(state, frame, option):
    d = frame.data
    p = frame.player
    player = state.players[p]
    kind = option.key[0]
    v, upgraded = d.get("variant", 0), d.get("upgraded", False)

    if kind in ("v1_x_to_m", "v1_m_to_x", "v1_x_to_rep", "v1_m_to_rep"):
        d["extra_used"] = True
        _apply_v1(state, p, kind)
        return
    if kind == "v3_sell":
        d["extra_used"] = True
        player.hand.remove(option.key[1])
        state.discard.append(option.key[1])
        E.gain(state, p, "money", 4)
        return
    if kind == "v3_disc_lv2":
        d["extra_used"] = True
        player.hand.remove(option.key[1])
        state.discard.append(option.key[1])
        d["level_discount"] = 2
        return
    if kind == "v4_snap":
        d["extra_used"] = True
        player.hand.remove(option.key[1])
        state.discard.append(option.key[1])
        E.to_hand(state, p, E.take_from_display(state, option.key[2]), True)
        return

    if kind in ("break", "done"):
        pop(state, frame)
        if kind == "break":
            E.gain(state, p, "money", d["strength"] * (2 if upgraded else 1))
            E.advance_break(state, p, d["strength"])
            if v == 4 and upgraded and player.hand:
                push(state, "sponsors_v4_break_play", p)
            else:
                _maybe_push_after(state, p, d)
        else:
            _maybe_push_after(state, p, d)
        return

    if kind == "play":
        card_id = option.key[1]
        player.hand.remove(card_id)
    else:
        player.money -= option.key[1] + 1
        card_id = E.take_from_display(state, option.key[1])
    lv = max(0, _level(state, p, card_id) - d.get("level_discount", 0))
    d["level_discount"] = 0
    d["budget"] -= lv
    d["played"] += 1
    if not upgraded:
        pop(state, frame)
        _maybe_push_after(state, p, d)
    play_sponsor(state, p, card_id)


def _v1_after_options(state, frame):
    return _v1_options(state, frame.player, frame.data["upgraded"]) + [E.SKIP]


def _v1_after_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] != "skip":
        _apply_v1(state, frame.player, option.key[0])


def _v3_after_options(state, frame):
    return _v3_sell_options(state, frame.player, frame.data["upgraded"]) + [E.SKIP]


def _v3_after_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "v3_sell":
        player = state.players[frame.player]
        player.hand.remove(option.key[1])
        state.discard.append(option.key[1])
        E.gain(state, frame.player, "money", 4)


def _v4_after_options(state, frame):
    return _v4_snap_options(state, frame.player) + [E.SKIP]


def _v4_after_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "v4_snap":
        player = state.players[frame.player]
        player.hand.remove(option.key[1])
        state.discard.append(option.key[1])
        E.to_hand(state, frame.player, E.take_from_display(state, option.key[2]), True)


def _v4_break_play_options(state, frame):
    p = frame.player
    player = state.players[p]
    opts = []
    for disc in sorted(set(player.hand)):
        for sp in sorted(set(player.hand)):
            if sp == disc and player.hand.count(sp) < 2:
                continue
            if can_play(state, p, sp) and player.money >= _level(state, p, sp):
                opts.append(Option(("v4_play", disc, sp),
                                   f"Discard {cards.card(disc)['name']}, play {cards.card(sp)['name']} for {_level(state, p, sp)} money"))
    return opts + [E.SKIP]


def _v4_break_play_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "v4_play":
        p = frame.player
        player = state.players[p]
        _, disc, sp = option.key
        player.hand.remove(disc)
        state.discard.append(disc)
        player.money -= _level(state, p, sp)
        player.hand.remove(sp)
        play_sponsor(state, p, sp)


def _building_options(state, frame):
    spots = building_spots(state, frame.player, frame.data["card"]) or []
    return [Option(("place", E.cells_key(c)), f"Place the building at {E.cells_key(c)}") for c in spots] or [E.SKIP]


def _building_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "place":
        c = cards.card(frame.data["card"])
        E.place_building(state, frame.player, "unique", c["building"]["size"], frozenset(option.key[1]),
                         name=frame.data["card"])


def _paid_options(state, frame):
    """Play one sponsor card from hand by paying its level in money (bonus tile, Okapi Stable)."""
    player = state.players[frame.player]
    return [Option(("play", c), f"Play {cards.card(c)['name']} for {_level(state, frame.player, c)} money")
            for c in player.hand
            if can_play(state, frame.player, c) and player.money >= _level(state, frame.player, c)] + [E.SKIP]


def _paid_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "play":
        player = state.players[frame.player]
        player.money -= _level(state, frame.player, option.key[1])
        player.hand.remove(option.key[1])
        play_sponsor(state, frame.player, option.key[1])


register_action("sponsors", feasible, start)
register_choice("act_sponsors", _options, _apply)
register_choice("sponsors_v1_after", _v1_after_options, _v1_after_apply)
register_choice("sponsors_v3_after", _v3_after_options, _v3_after_apply)
register_choice("sponsors_v4_after", _v4_after_options, _v4_after_apply)
register_choice("sponsors_v4_break_play", _v4_break_play_options, _v4_break_play_apply)
register_choice("sponsor_building", _building_options, _building_apply)
register_choice("paid_sponsor", _paid_options, _paid_apply)
