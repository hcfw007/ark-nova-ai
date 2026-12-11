"""Moving animals into a newly built Reptile House, Large Bird Aviary, or first Aquarium."""
from .. import cards, effects as E
from ..state import Option, pop, push, register_choice
from . import animals


def _movable(state, p, building):
    """[(card id, spaces)] for animals that can relocate into the newly built special enclosure."""
    player = state.players[p]
    allowed_from = ("enclosure", "reptile_house") if building.kind == "aquarium" else ("enclosure",)
    found = []
    for card_id, entry in player.housing.items():
        pairs = animals.housing_pairs(entry)
        if len(pairs) != 1:
            continue
        home, _ = pairs[0]
        if player.zoo.buildings[home].kind not in allowed_from:
            continue
        enc = cards.card(card_id)["enclosure"]
        for spec in enc.get("special", []):
            if (animals.SPECIAL_KINDS.get(spec["type"]) == building.kind
                    and building.size - building.used >= spec["size"]
                    and animals._terrain_ok(player, building, enc)):
                found.append((card_id, spec["size"]))
    return found


def after_special_built(state, p, building):
    is_first_aq = building.kind == "aquarium" and state.players[p].zoo.count("aquarium") == 1
    if (building.kind in ("reptile_house", "aviary") or is_first_aq) and _movable(state, p, building):
        push(state, "move_animals", p, building=building.id)


def _options(state, frame):
    building = state.players[frame.player].zoo.buildings[frame.data["building"]]
    return [Option(("move", c), f"Move {cards.card(c)['name']} into the new {building.kind}")
            for c, _ in _movable(state, frame.player, building)] + [Option(("done",), "Finish moving animals")]


def _apply(state, frame, option):
    if option.key[0] == "done":
        pop(state, frame)
        return
    player = state.players[frame.player]
    building = player.zoo.buildings[frame.data["building"]]
    card_id = option.key[1]
    spaces = dict(_movable(state, frame.player, building))[card_id]
    old_bid, old_spaces = animals.housing_pairs(player.housing[card_id])[0]
    old_b = player.zoo.buildings[old_bid]
    if old_b.kind == "enclosure":
        old_b.occupied = any(
            other != card_id and any(bid == old_bid for bid, _ in animals.housing_pairs(ent))
            for other, ent in player.housing.items()
        )
    else:
        old_b.used -= old_spaces
    building.used += spaces
    player.housing[card_id] = (building.id, spaces)
    if not _movable(state, frame.player, building):
        pop(state, frame)


E.AFTER_BUILD_HOOKS.append(after_special_built)
register_choice("move_animals", _options, _apply)
