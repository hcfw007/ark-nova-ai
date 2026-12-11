"""Animals action: play animal cards from hand (or from the display on side II) into enclosures."""
from .. import abilities, abilities_basic as AB, cards, effects as E, sponsor_rules as SR, tables as T
from ..state import Option, pop, push, register_action, register_choice

ON_ANIMAL_PLAYED = []  # fn(state, player_idx, card_id), called after an animal is fully played
ON_ENCLOSURE_FILLED = []  # fn(state, player_idx, building): an empty standard enclosure received an animal

SPECIAL_KINDS = {
    "Reptile House": "reptile_house",
    "Large Bird Aviary": "aviary",
    "Petting Zoo": "petting_zoo",
    "Aquarium": "aquarium",
}


def housing_pairs(entry):
    """Normalize a `player.housing[cid]` entry into a tuple of (building_id, spaces) pairs."""
    return (entry,) if isinstance(entry[0], int) else entry


def _count(state, p, strength):
    return T.ANIMALS_TABLE[E.is_upgraded(state, p, "animals")][min(strength, 5) - 1]


def _num(v):
    return v if isinstance(v, int) else 0


def _cost(player, card_id):
    c = cards.card(card_id)
    discount = T.PARTNER_ZOO_DISCOUNT * sum(player.partner_zoos.count(k) for k in cards.animal_continents(card_id))
    return max(0, c["cost"] - discount - SR.animal_cost_reduction(player, card_id))


def _terrain_ok(player, building, enc):
    return SR.ignores_terrain(player) or (player.zoo.adjacent_terrain(building.cells, "rock") >= _num(enc.get("rock"))
            and player.zoo.adjacent_terrain(building.cells, "water") >= _num(enc.get("water")))


def enclosure_capacity(player, b):
    """Effective capacity of a standard enclosure (accounts for Map 2 outdoor area and 272 Expansion Area)."""
    if (b.kind == "enclosure" and b.size == 3 and "272" in player.zoo_cards
            and any(player.zoo.mapdef.is_border(c) for c in b.cells)):
        return max(b.size, 5) + b.extra_size
    return b.capacity


def housings(player, card_id):
    """[(housing_spec, spaces_used)] where the animal could live.

    Single-building placements return `(building_id, spaces)` (spaces=0 for standard enclosure);
    split aquarium placements return `(((b1_id, s1), (b2_id, s2)), total_spaces)`.
    """
    enc = cards.card(card_id)["enclosure"]
    found = []
    size = enc.get("standard_size")
    if size is not None:
        for b in player.zoo.buildings:
            if b.kind == "enclosure" and not b.occupied and enclosure_capacity(player, b) >= size and _terrain_ok(player, b, enc):
                found.append((b.id, 0))
        # Flock Animal X: may instead join a herbivore in an occupied enclosure of size X or more.
        flock = next((a["value"] for a in cards.card(card_id)["abilities"] if a["keyword"] == "FLOCK_ANIMAL"), None)
        if flock is not None:
            for b in player.zoo.buildings:
                if (b.kind == "enclosure" and b.occupied and enclosure_capacity(player, b) >= flock and _terrain_ok(player, b, enc)
                        and any(any(home == b.id for home, _ in housing_pairs(ent)) and "herbivore" in cards.card(other)["tags"]
                                for other, ent in player.housing.items())):
                    found.append((b.id, 0))
    for entry in enc.get("special", []):
        kind = SPECIAL_KINDS.get(entry["type"])
        req = entry["size"]
        if kind == "aquarium":
            aq_buildings = [b for b in player.zoo.buildings
                            if (b.kind == "aquarium" or (b.kind == "unique" and b.name == "279"))
                            and _terrain_ok(player, b, enc)]
            for b in aq_buildings:
                if b.size - b.used >= req:
                    found.append((b.id, req))
            if req >= 2 and len(aq_buildings) >= 2:
                for i in range(len(aq_buildings)):
                    b1 = aq_buildings[i]
                    a1 = b1.size - b1.used
                    if a1 <= 0:
                        continue
                    for j in range(i + 1, len(aq_buildings)):
                        b2 = aq_buildings[j]
                        a2 = b2.size - b2.used
                        if a2 <= 0 or a1 + a2 < req:
                            continue
                        lo = max(1, req - a2)
                        hi = min(req - 1, a1)
                        for s1 in range(lo, hi + 1):
                            found.append((((b1.id, s1), (b2.id, req - s1)), req))
        else:
            for b in player.zoo.buildings:
                if b.kind == kind and b.size - b.used >= req and _terrain_ok(player, b, enc):
                    found.append((b.id, req))
    return found


def _plays(state, p, small_only=False, discount=0, extra_allowance=0):
    """[(key, card id, housing_spec, spaces, total cost)] for every play available now."""
    player = state.players[p]
    sources = [(("play", c), c, 0) for c in player.hand]
    if E.is_upgraded(state, p, "animals"):
        sources += [(("play_display", i), state.display[i], i + 1) for i in E.cards_in_range(state, p)]
    plays = []
    for key, c, extra in sources:
        if cards.card(c)["type"] != "animal" or not SR.requirements_ok(player, c, state, extra_allowance=extra_allowance) \
                or not SR.animal_allowed(player, c) or (small_only and not cards.is_small(c)):
            continue
        cost = max(0, _cost(player, c) - discount) + extra
        if cost > player.money:
            continue
        for hspec, spaces in housings(player, c):
            plays.append(((key[0], key[1], hspec), c, hspec, spaces, cost))
    return plays


def feasible(state, p, strength):
    cnt = _count(state, p, strength)
    if cnt <= 0:
        return False
    v = E.action_variant(state, p, "animals")
    upgraded = E.is_upgraded(state, p, "animals")
    discount = 2 if v == 3 and not upgraded else 0
    extra_allow = 1 if v == 1 and cnt >= 2 else 0
    return bool(_plays(state, p, discount=discount, extra_allowance=extra_allow))


def start(state, p, strength):
    v = E.action_variant(state, p, "animals")
    upgraded = E.is_upgraded(state, p, "animals")
    cnt = _count(state, p, strength)
    push(state, "act_animals", p, remaining=cnt, init_count=cnt, played=0, phase="play",
         all_small=True, variant=v, upgraded=upgraded)
    if v == 4:
        abilities.after_finishing(state, "ab_mark", p, optional=False)
    if upgraded and strength >= T.ANIMALS_II_REPUTATION_STRENGTH:
        E.gain(state, p, "reputation", 1)


def _small_in_display(state, p):
    return [i for i in E.cards_in_range(state, p)
            if cards.card(state.display[i])["type"] == "animal" and cards.is_small(state.display[i])]


def _frame_params(d):
    discount = 2 if d.get("variant") == 3 and not d.get("upgraded") and d["played"] == 0 and d["phase"] == "play" else 0
    extra_allow = 1 if d.get("variant") == 1 and d.get("init_count", 0) >= 2 and d["played"] == 0 and d["phase"] == "play" else 0
    return discount, extra_allow


def _finish_frame(state, frame):
    p = frame.player
    d = frame.data
    pop(state, frame)
    if d.get("variant") == 2:
        if not any(cards.card(c)["type"] == "animal" for c in state.players[p].hand):
            AB.hunter(state, p, "animals_v2", 6 if d.get("upgraded") else 4)


def _advance(state, frame):
    """The current phase is over: go on to the next one, or leave the action.

    Phases: "play" (the action's own animals), then, with Waza Small Animals Program after only
    small animals, "bonus" (one further small animal) and "take" (one small animal from the display).
    """
    d = frame.data
    p = frame.player
    if d["phase"] == "play":
        if not (d["played"] and d["all_small"] and SR.has_small_program(state.players[p])):
            _finish_frame(state, frame)
            return
        d["phase"] = "bonus"
        if _plays(state, p, small_only=True):
            return
    if d["phase"] == "bonus":
        d["phase"] = "take"
        if _small_in_display(state, p):
            return
    _finish_frame(state, frame)


def _options(state, frame):
    d = frame.data
    p = frame.player
    if d["phase"] == "take":
        return [Option(("take_small", i), f"Take {cards.card(state.display[i])['name']} from folder {i + 1}")
                for i in _small_in_display(state, p)] or [Option(("done",), "Finish")]
    discount, extra_allow = _frame_params(d)
    options = []
    for key, c, hspec, spaces, cost in _plays(state, p, small_only=d["phase"] == "bonus",
                                              discount=discount, extra_allowance=extra_allow):
        label = f"Play {cards.card(c)['name']} into building {hspec} for {cost}"
        options.append(Option(key, label))
    if d["played"] or not options or d["phase"] == "bonus":
        options.append(Option(("done",), "Finish"))
    return options


def _apply(state, frame, option):
    p = frame.player
    player = state.players[p]
    d = frame.data
    if option.key[0] == "done":
        if d["phase"] == "take":
            _finish_frame(state, frame)
        else:
            _advance(state, frame)
        return
    if option.key[0] == "take_small":
        _finish_frame(state, frame)
        E.to_hand(state, p, E.take_from_display(state, option.key[1]), True)  # display
        return
    discount, extra_allow = _frame_params(d)
    match = next(m for m in _plays(state, p, small_only=d["phase"] == "bonus",
                                   discount=discount, extra_allowance=extra_allow) if m[0] == option.key)
    _, card_id, hspec, spaces, cost = match

    # Consume one-shot condition allowances if needed (Camouflage -> Animals v1 -> ignore3 bonus tile).
    unmet = cards.unmet_requirements(player, card_id)
    deficit = max(0, unmet - SR.condition_allowance(player, card_id, state))
    used_v1_ignore = False
    if deficit > 0 and state.turn.get("camouflage", 0) > 0:
        state.turn["camouflage"] -= 1
        deficit -= 1
    if deficit > 0 and extra_allow > 0:
        used_v1_ignore = True
        deficit -= 1
    if deficit > 0 and "ignore3" in player.saved_bonuses:
        player.saved_bonuses.remove("ignore3")

    player.money -= cost
    was_marked_display = False
    if option.key[0] == "play":
        player.hand.remove(card_id)
    else:
        was_marked_display = card_id in state.display_marks
        E.take_from_display(state, option.key[1])

    filled_building = None
    if isinstance(hspec, int):
        building = player.zoo.buildings[hspec]
        if building.kind == "enclosure":
            if not building.occupied:
                filled_building = building
            building.occupied = True
        else:
            building.used += spaces
        player.housing[card_id] = (hspec, spaces)
    else:
        for bid, sp in hspec:
            player.zoo.buildings[bid].used += sp
        player.housing[card_id] = hspec

    icons_before = cards.icons(player)
    player.zoo_cards.append(card_id)
    d["remaining"] = 0 if used_v1_ignore else d["remaining"] - 1
    d["played"] += 1
    in_play_phase = d["phase"] == "play"
    d["all_small"] = d["all_small"] and cards.is_small(card_id)
    if not in_play_phase or d["remaining"] <= 0 or not _plays(state, p):
        _advance(state, frame)
    c = cards.card(card_id)
    for kind in ("appeal", "conservation", "reputation"):
        E.gain(state, p, kind, c[kind])
    if d.get("variant") == 4 and d.get("upgraded") and was_marked_display:
        E.gain(state, p, "reputation", 1)
    if d.get("variant") == 3 and d.get("upgraded") and player.money >= 2:
        push(state, "animals_v3_appeal", p)
    SR.on_animal_played(state, p, card_id)
    for hook in ON_ANIMAL_PLAYED:
        hook(state, p, card_id)
    if filled_building is not None:
        for hook in ON_ENCLOSURE_FILLED:
            hook(state, p, filled_building)
    abilities.resolve(state, p, card_id)
    E.icons_played(state, p, cards.icons_of(card_id), icons_before)


def _v3_appeal_options(state, frame):
    opts = []
    if state.players[frame.player].money >= 2:
        opts.append(Option(("pay_appeal",), "Animals 3 II: pay 2 money for +1 Appeal"))
    return opts + [E.SKIP]


def _v3_appeal_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "pay_appeal":
        state.players[frame.player].money -= 2
        E.gain(state, frame.player, "appeal", 1)


def release_animal(state, p, card_id):
    player = state.players[p]
    player.zoo_cards.remove(card_id)
    entry = player.housing.pop(card_id)
    player.appeal = max(0, player.appeal - cards.card(card_id)["appeal"])
    for building_id, spaces in housing_pairs(entry):
        building = player.zoo.buildings[building_id]
        if building.kind == "enclosure":
            building.occupied = any(
                any(home == building_id for home, _ in housing_pairs(ent))
                for ent in player.housing.values()
            )
        else:
            building.used -= spaces
    state.discard.append(card_id)


register_action("animals", feasible, start)
register_choice("act_animals", _options, _apply)
register_choice("animals_v3_appeal", _v3_appeal_options, _v3_appeal_apply)
