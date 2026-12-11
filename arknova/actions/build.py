"""Build action: side I builds one building (size <= strength); side II several different ones
(total size <= strength). Each space costs tables.BUILD_COST_PER_SPACE."""
from .. import effects as E
from .. import sponsor_rules as SR
from .. import tables as T
from ..state import Option, pop, push, register_action, register_choice

SIDE_I = [("kiosk", 1), ("pavilion", 1)] + [("enclosure", s) for s in range(1, 6)] + [("petting_zoo", 3)]
MW_SIDE_I_EXTRA = [("aquarium", 2), ("aquarium", 5)]
SIDE_II_EXTRA = [("reptile_house", 5), ("aviary", 5)]


def _kinds_for(state, upgraded):
    return SIDE_I + (MW_SIDE_I_EXTRA if state.marine_worlds else []) + (SIDE_II_EXTRA if upgraded else [])


def _candidates(state, p, budget, built, variant=0):
    """Yield (kind, size, placements) for every normal building that can be built right now."""
    player = state.players[p]
    upgraded = E.is_upgraded(state, p, "build")
    for kind, size in _kinds_for(state, upgraded):
        if size > budget:
            continue
        if (kind, size) in built and not (variant == 3 and upgraded and kind == "enclosure"):
            continue
        if T.BUILD_COST_PER_SPACE * size > player.money:
            continue
        placements = player.zoo.legal_placements(kind, size, build2=upgraded, any_terrain=SR.ignores_terrain(player))
        if placements:
            yield kind, size, placements


def _terrain_candidates(state, p, budget, built):
    """Build Variant 4: placements covering exactly 1 rock/water cell."""
    player = state.players[p]
    if SR.ignores_terrain(player):
        return
    upgraded = E.is_upgraded(state, p, "build")
    extra_cost = 0 if upgraded else 2
    for kind, size in _kinds_for(state, upgraded):
        if size > budget or (kind, size) in built:
            continue
        if T.BUILD_COST_PER_SPACE * size + extra_cost > player.money:
            continue
        all_spots = player.zoo.legal_placements(kind, size, build2=upgraded, max_terrain=1)
        terrain_only = [fs for fs in all_spots if any(player.zoo.mapdef.cells[c].terrain != "plain" for c in fs)]
        if terrain_only:
            yield kind, size, terrain_only


def _extra_v12_candidates(state, p, variant, extra_used):
    """Build Variant 1 (Pavilion) / Variant 2 (Kiosk): 1 additional building ignoring budget/duplicate."""
    if variant not in (1, 2) or extra_used:
        return None
    upgraded = E.is_upgraded(state, p, "build")
    kind = "pavilion" if variant == 1 else "kiosk"
    cost = 2 if upgraded else 3
    player = state.players[p]
    if player.money < cost:
        return None
    spots = player.zoo.legal_placements(kind, 1, build2=upgraded, any_terrain=SR.ignores_terrain(player))
    return (kind, cost, spots) if spots else None


def feasible(state, p, strength):
    v = E.action_variant(state, p, "build")
    budget = strength + 1 if v == 3 else strength
    if any(True for _ in _candidates(state, p, budget, (), variant=v)):
        return True
    if v == 4 and any(True for _ in _terrain_candidates(state, p, budget, ())):
        return True
    if v in (1, 2) and _extra_v12_candidates(state, p, v, False):
        return True
    return False


def start(state, p, strength):
    v = E.action_variant(state, p, "build")
    budget = strength + 1 if v == 3 else strength
    push(state, "act_build", p, budget=budget, built=[], variant=v,
         normal_done=False, engineer_used=False, extra_used=False, terrain_used=False)


def _normal_open(state, p, d):
    """Whether the action's own building budget still allows another building."""
    if d["normal_done"] or d["budget"] <= 0:
        return False
    if any(True for _ in _candidates(state, p, d["budget"], d["built"], variant=d["variant"])):
        return True
    if d["variant"] == 4 and not d["terrain_used"]:
        return any(True for _ in _terrain_candidates(state, p, d["budget"], d["built"]))
    return False


def _engineer_candidates(state, p, d):
    """Engineer: once per action, one more building of the kind and size just built (no special
    enclosures), at the normal cost, regardless of the budget or the no-identical rule."""
    player = state.players[p]
    if d["engineer_used"] or not SR.has_engineer(player):
        return
    upgraded = E.is_upgraded(state, p, "build")
    for kind, size in d["built"]:
        if kind not in SR.ENGINEER_KINDS or T.BUILD_COST_PER_SPACE * size > player.money:
            continue
        placements = player.zoo.legal_placements(kind, size, build2=upgraded,
                                                 any_terrain=SR.ignores_terrain(player))
        if placements:
            yield kind, size, placements


def _options(state, frame):
    d = frame.data
    p = frame.player
    upgraded = E.is_upgraded(state, p, "build")
    options = []
    if not d["normal_done"]:
        for kind, size, placements in _candidates(state, p, d["budget"], d["built"], variant=d["variant"]):
            cost = T.BUILD_COST_PER_SPACE * size
            for cells in placements:
                key = E.cells_key(cells)
                options.append(Option(("build", kind, size, key), f"Build {kind} {size} at {key} for {cost}"))
        if d["variant"] == 4 and not d["terrain_used"]:
            extra_cost = 0 if upgraded else 2
            for kind, size, placements in _terrain_candidates(state, p, d["budget"], d["built"]):
                cost = T.BUILD_COST_PER_SPACE * size + extra_cost
                for cells in placements:
                    key = E.cells_key(cells)
                    options.append(Option(("terrain_build", kind, size, key),
                                          f"Terrain build {kind} {size} at {key} for {cost}"))
    ex = _extra_v12_candidates(state, p, d["variant"], d["extra_used"])
    if ex is not None:
        kind, cost, placements = ex
        for cells in placements:
            key = E.cells_key(cells)
            options.append(Option(("extra_build", kind, 1, key), f"Build extra {kind} at {key} for {cost}"))
    for kind, size, placements in _engineer_candidates(state, p, d):
        cost = T.BUILD_COST_PER_SPACE * size
        for cells in placements:
            key = E.cells_key(cells)
            options.append(Option(("engineer", kind, size, key),
                                  f"Engineer: build another {kind} {size} at {key} for {cost}"))
    if d["built"] or d["extra_used"]:
        options.append(Option(("done",), "Done building"))
    elif not options:
        options.append(E.SKIP)  # defensive: not reachable when start() follows feasible()
    return options


def _anything_left(state, p, d):
    return (_normal_open(state, p, d)
            or any(True for _ in _engineer_candidates(state, p, d))
            or _extra_v12_candidates(state, p, d["variant"], d["extra_used"]) is not None)


def _apply(state, frame, option):
    if option.key[0] not in ("build", "engineer", "extra_build", "terrain_build"):
        pop(state, frame)
        return
    kind_of_build, kind, size, cells = option.key
    d = frame.data
    p = frame.player
    player = state.players[p]
    upgraded = E.is_upgraded(state, p, "build")
    gain_terrain_money = False
    if kind_of_build == "extra_build":
        player.money -= 2 if upgraded else 3
        d["extra_used"] = True
    elif kind_of_build == "engineer":
        player.money -= T.BUILD_COST_PER_SPACE * size
        d["engineer_used"] = True
    elif kind_of_build == "terrain_build":
        player.money -= T.BUILD_COST_PER_SPACE * size + (0 if upgraded else 2)
        gain_terrain_money = bool(upgraded)
        d["terrain_used"] = True
        d["budget"] -= size
        d["built"].append((kind, size))
        if not upgraded or d["budget"] <= 0:
            d["normal_done"] = True
    else:
        player.money -= T.BUILD_COST_PER_SPACE * size
        d["budget"] -= size
        d["built"].append((kind, size))
        if not upgraded or d["budget"] <= 0:
            d["normal_done"] = True

    # Leave early only if no further normal, engineer, or extra build could possibly follow.
    maybe_more = (not d["normal_done"]
                  or (SR.has_engineer(player) and not d["engineer_used"])
                  or (d["variant"] in (1, 2) and not d["extra_used"]))
    if not maybe_more:
        pop(state, frame)
    E.place_building(state, p, kind, size, frozenset(cells))
    if gain_terrain_money:
        E.gain(state, p, "money", 2)
    if maybe_more and state.stack and state.stack[-1] is frame and not _anything_left(state, p, d):
        pop(state, frame)


register_action("build", feasible, start)
register_choice("act_build", _options, _apply)
