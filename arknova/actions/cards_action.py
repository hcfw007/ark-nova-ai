"""Cards action: advance the break 2, then draw (deck, or display in range on side II) or snap."""
from .. import abilities, effects as E
from .. import tables as T
from ..state import Option, pop, push, register_action, register_choice


def _row(state, p, strength):
    upgraded = E.is_upgraded(state, p, "cards")
    v = E.action_variant(state, p, "cards")
    draw, discard, may_snap = T.CARDS_TABLE[upgraded][min(strength, 5) - 1]
    snap_count = 1
    if v == 1:
        discard = 0
    elif v == 3:
        if not upgraded:
            may_snap = strength >= 3
        else:
            may_snap = strength >= 2
            if strength >= 5:
                snap_count = 2
    return upgraded, v, (draw, discard, may_snap, snap_count)


def feasible(state, p, strength):
    return True


def start(state, p, strength):
    upgraded, v, (draw, discard, may_snap, snap_count) = _row(state, p, strength)
    push(state, "act_cards", p, draw=draw, discard=discard, may_snap=may_snap,
         snap_count=snap_count, snapped=0, upgraded=upgraded, drawn=0)
    if v == 2:
        push(state, "ab_dig", p, left=2 if upgraded else 1)
    if v == 4:
        if upgraded:
            abilities.after_finishing(state, "clever", p)
        else:
            abilities.after_finishing(state, "cards_v4_clever", p)
    E.advance_break(state, p, 2)


def _options(state, frame):
    d = frame.data
    options = []
    if d.get("snapped", 0) > 0:
        options += [Option(("snap", i), f"Snap folder {i + 1}")
                    for i, c in enumerate(state.display) if c is not None]
        return options + [Option(("done",), "Finish snapping")]
    if state.deck or state.discard:
        options.append(Option(("deck",), "Draw from the deck"))
    if d["upgraded"]:
        options += [Option(("display", i), f"Take folder {i + 1}") for i in E.cards_in_range(state, frame.player)]
    if d["may_snap"] and d["drawn"] == 0:
        options += [Option(("snap", i), f"Snap folder {i + 1}")
                    for i, c in enumerate(state.display) if c is not None]
    return options or [E.SKIP]


def _apply(state, frame, option):
    d = frame.data
    player = state.players[frame.player]
    kind = option.key[0]
    if kind in ("skip", "done"):
        pop(state, frame)
        return
    if kind == "snap":
        E.to_hand(state, frame.player, E.take_from_display(state, option.key[1]), True)  # snap from display
        d["snapped"] = d.get("snapped", 0) + 1
        if d["snapped"] >= d.get("snap_count", 1) or not any(c is not None for c in state.display):
            pop(state, frame)
        return
    if kind == "deck" and not d["upgraded"]:
        # Side I draws only from the deck, so there is nothing further to choose.
        for _ in range(d["draw"]):
            card_id = E.draw_from_deck(state)
            if card_id is not None:
                E.to_hand(state, frame.player, card_id, False)  # deck draw
        d["drawn"] = d["draw"]
    else:
        if kind == "deck":
            E.to_hand(state, frame.player, E.draw_from_deck(state), False)
        else:
            E.to_hand(state, frame.player, E.take_from_display(state, option.key[1]), True)  # display
        d["drawn"] += 1
    if d["drawn"] >= d["draw"]:
        pop(state, frame)
        if d["discard"] and player.hand:
            push(state, "discard_hand", frame.player, count=d["discard"])


def _v4_clever_options(state, frame):
    player = state.players[frame.player]
    if player.money < 2:
        return [E.SKIP]
    return [Option(("clever_pay", a), f"Pay 2 money: move {a} to slot 1") for a in player.slots[1:]] + [E.SKIP]


def _v4_clever_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "clever_pay":
        player = state.players[frame.player]
        player.money -= 2
        player.slots.remove(option.key[1])
        player.slots.insert(0, option.key[1])


register_action("cards", feasible, start)
register_choice("act_cards", _options, _apply)
register_choice("cards_v4_clever", _v4_clever_options, _v4_clever_apply)
