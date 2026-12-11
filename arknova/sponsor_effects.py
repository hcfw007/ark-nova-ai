"""Sponsor card effects: passives (icon triggers, build hooks), immediate, income and endgame effects.

Cards are registered in the effects.py tables by card id. Cards whose rules change other
parts of the engine (action costs, projects, unique building placement, ...) live elsewhere.
Cards 205, 223, 255 and 256 only have printed points and icons and register nothing here.
"""
from . import abilities_basic as AB, cards, effects as E, mapinfo, tables as T
from .abilities import after_finishing
from .hexmap import SHAPES, _shape_positions, neighbors
from .state import Option, pop, push, register_auto, register_choice

CATEGORY_CARD = {"231": "primate", "232": "reptile", "233": "bird", "234": "predator", "235": "herbivore"}
MONEY_ANY_ZOO = {"236": "primate", "237": "reptile", "238": "bird", "239": "predator", "240": "herbivore"}
APPEAL_OWN_ZOO = {"243": "herbivore", "244": "bird", "245": "water", "246": "rock", "247": "primate"}
INCOME_THRESHOLDS = [(5, 9), (3, 6), (1, 3)]  # (icons needed, money), best first
EXPLORER_ICONS = set(T.CONTINENTS) | set(T.ANIMAL_CATEGORIES)


def _icons(state, p):
    return cards.icons(state.players[p])


def _distinct(state, p, kinds):
    have = _icons(state, p)
    return sum(1 for k in kinds if have.get(k, 0) > 0)


def _others(state, p):
    return [q for q in range(state.n) if q != p]


def _give_others_money(state, p, conservation, amount=2):
    for q in _others(state, p):
        E.gain(state, q, "money", amount * conservation)


# ---- icon triggers: own zoo --------------------------------------------------

def _own_icon_gain(card_ids_to_icon, kind, amount):
    def make(icon):
        def trigger(state, owner, player, icons, new_icons):
            if player == owner:
                E.gain(state, owner, kind, amount * icons.get(icon, 0))
        return trigger
    for card_id, icon in card_ids_to_icon.items():
        E.ICON_TRIGGERS[card_id] = make(icon)


_own_icon_gain({"202": "science"}, "reputation", 1)
_own_icon_gain({"204": "science"}, "conservation", 1)
_own_icon_gain(APPEAL_OWN_ZOO, "appeal", 2)
_own_icon_gain({"248": "primate"}, "xtoken", 1)


def _free_build_trigger(card_id, icon, kind, size):
    def trigger(state, owner, player, icons, new_icons):
        if player != owner:
            return
        zoo = state.players[owner].zoo
        for _ in range(icons.get(icon, 0)):
            if zoo.legal_placements(kind, size, build2="build" in state.players[owner].upgraded,
                                    any_terrain="219" in state.players[owner].zoo_cards):  # Diversity Researcher
                push(state, "free_build", owner, kinds=[(kind, size)])
    E.ICON_TRIGGERS[card_id] = trigger


_free_build_trigger("210", "americas", "kiosk", 1)
_free_build_trigger("211", "europe", "enclosure", 1)
_free_build_trigger("213", "asia", "pavilion", 1)


@E.register(E.ICON_TRIGGERS, "212")
def expert_australia(state, owner, player, icons, new_icons):
    if player == owner:
        for _ in range(icons.get("australia", 0)):
            if state.players[owner].hand:
                push(state, "ab_pouch", owner, left=1)


@E.register(E.ICON_TRIGGERS, "214")
def expert_africa(state, owner, player, icons, new_icons):
    if player == owner:
        for _ in range(icons.get("africa", 0)):
            push(state, "clever", owner)


@E.register(E.ICON_TRIGGERS, "249")
def barred_owl_hut(state, owner, player, icons, new_icons):
    """Perception 2 per bird icon: draw 2, keep 1."""
    if player == owner:
        for _ in range(icons.get("bird", 0)):
            AB._offer_pick(state, owner, [E.draw_from_deck(state) for _ in range(2)], 1)


@E.register(E.ICON_TRIGGERS, "250")
def sea_turtle_tank(state, owner, player, icons, new_icons):
    """Sunbathing 2 per reptile icon."""
    if player == owner:
        for _ in range(icons.get("reptile", 0)):
            if state.players[owner].hand:
                push(state, "ab_sun", owner, left=2)


@E.register(E.ICON_TRIGGERS, "252")
def hyena_compound(state, owner, player, icons, new_icons):
    """Hunter X per predator icon, X = predator icons in the owner's zoo."""
    if player != owner:
        return
    for _ in range(icons.get("predator", 0)):
        x = _icons(state, owner).get("predator", 0)
        AB.hunter(state, owner, "252", x)


@E.register(E.ICON_TRIGGERS, "262")
def explorer(state, owner, player, icons, new_icons):
    if player == owner:
        allowed = set(T.CONTINENTS) | set(T.animal_categories(state.marine_worlds))
        n = sum(1 for i in new_icons if i in allowed)
        E.gain(state, owner, "appeal", n)
        E.gain(state, owner, "money", 2 * n)


# ---- icon triggers: any zoo (the owner gains) ----------------------------------

def _any_icon_gain(card_ids_to_icon, kind, amount):
    def make(icon):
        def trigger(state, owner, player, icons, new_icons):
            E.gain(state, owner, kind, amount * icons.get(icon, 0))
        return trigger
    for card_id, icon in card_ids_to_icon.items():
        E.ICON_TRIGGERS[card_id] = make(icon)


_any_icon_gain({"208": "science"}, "money", 2)
_any_icon_gain(MONEY_ANY_ZOO, "money", 3)
_any_icon_gain({"251": "bear"}, "appeal", 2)
_any_icon_gain({"266": "seaAnimal"}, "money", 3)
_any_icon_gain({"275": "pet"}, "money", 2)


# ---- immediate -----------------------------------------------------------------

@E.register(E.IMMEDIATE, "201", "254")
def take_card(state, p):
    E.gain(state, p, "card", 1)


@E.register(E.IMMEDIATE, "216")
def talented_communicator(state, p):
    E.gain(state, p, "worker", 1)


@E.register(E.IMMEDIATE, "207")
def basic_research(state, p):
    n = _distinct(state, p, T.CONTINENTS + T.animal_categories(state.marine_worlds)) // 2
    _give_others_money(state, p, n)
    E.gain(state, p, "conservation", n)


@E.register(E.IMMEDIATE, "222")
def release_of_patents(state, p):
    n = min(3, _icons(state, p).get("science", 0))
    _give_others_money(state, p, n)
    E.gain(state, p, "conservation", n)


def _appeal_per_icon(card_ids_to_icon):
    def make(icon):
        return lambda state, p: E.gain(state, p, "appeal", _icons(state, p).get(icon, 0))
    for card_id, icon in card_ids_to_icon.items():
        E.IMMEDIATE[card_id] = make(icon)


_appeal_per_icon({"208": "science", "241": "water", **{c: i for c, i in CATEGORY_CARD.items()}})


@E.register(E.IMMEDIATE, "242")
def geologist_immediate(state, p):
    E.gain(state, p, "appeal", 3 * (_icons(state, p).get("rock", 0) // 2))


@E.register(E.IMMEDIATE, "258")
def native_seabirds_immediate(state, p):
    E.gain(state, p, "appeal", mapinfo.connected_terrain(state.players[p].zoo, "water")[0])


@E.register(E.IMMEDIATE, "259")
def native_lizards_immediate(state, p):
    E.gain(state, p, "appeal", mapinfo.connected_terrain(state.players[p].zoo, "rock")[0])


@E.register(E.IMMEDIATE, "260")
def native_farm_animals_immediate(state, p):
    E.gain(state, p, "appeal", mapinfo.connected_empty_border(state.players[p].zoo))


@E.register(E.IMMEDIATE, "264")
def new_world_monkeys_immediate(state, p):
    E.gain(state, p, "appeal", mapinfo.bonus_spaces(state.players[p].zoo)[0])


@E.register(E.IMMEDIATE, "262")
def explorer_immediate(state, p):
    E.gain(state, p, "money", 2 * _distinct(state, p, T.CONTINENTS + T.animal_categories(state.marine_worlds)))


# ---- income ----------------------------------------------------------------------

@E.register(E.INCOME, "201")
def science_lab_income(state, p):
    E.gain(state, p, "card", 1)


@E.register(E.INCOME, "206")
def medical_breakthrough_income(state, p):
    E.gain(state, p, "conservation", 1)


@E.register(E.INCOME, "209")
def technology_institute_income(state, p):
    E.gain(state, p, "xtoken", 1)


@E.register(E.INCOME, "220")
def federal_grants_income(state, p):
    E.gain(state, p, "money", 3)


def _sponsorship_income(icon):
    def income(state, p):
        n = _icons(state, p).get(icon, 0)
        E.gain(state, p, "money", next((money for need, money in INCOME_THRESHOLDS if n >= need), 0))
    return income


for _card_id, _icon in CATEGORY_CARD.items():
    E.INCOME[_card_id] = _sponsorship_income(_icon)


@E.register(E.INCOME, "257")
def side_entrance_income(state, p):
    zoo = state.players[p].zoo
    entrance = next((b for b in zoo.buildings if b.name == "257"), None)
    if entrance is None:
        return
    n = sum(1 for b in zoo.adjacent_buildings(entrance) if not (b.kind == "enclosure" and not b.occupied))
    E.gain(state, p, "money", 2 * n)


# ---- build hooks ---------------------------------------------------------------------

def _covered_next_to(zoo, building, terrain):
    return sum(1 for c in building.cells
               if any(n in zoo.mapdef.cells and zoo.mapdef.cells[n].terrain == terrain for n in neighbors(c)))


def _terrain_build_hook(state, p, building):
    player = state.players[p]
    for card_id, terrain in (("241", "water"), ("242", "rock")):
        if card_id in player.zoo_cards:
            E.gain(state, p, "money", _covered_next_to(player.zoo, building, terrain))
    _excavation_site_hook(state, p, building)
    _landscape_gardener_hook(state, p, building)


if _terrain_build_hook not in E.AFTER_BUILD_HOOKS:
    E.AFTER_BUILD_HOOKS.append(_terrain_build_hook)


# ---- endgame ---------------------------------------------------------------------------

def _score_threshold(icon, steps):
    """steps: [(icons needed, conservation)] best first; the best one reached counts."""
    def endgame(state, p):
        n = _icons(state, p).get(icon, 0)
        E.score(state, p, "conservation", next((c for need, c in steps if n >= need), 0))
    return endgame


E.ENDGAME["201"] = _score_threshold("science", [(6, 2), (3, 1)])
E.ENDGAME["251"] = _score_threshold("bear", [(6, 2), (3, 1)])
for _card_id, _icon in APPEAL_OWN_ZOO.items():
    E.ENDGAME[_card_id] = _score_threshold(_icon, [(6, 1)])


@E.register(E.ENDGAME, "208", "261")
def five_categories(state, p):
    if _distinct(state, p, T.animal_categories(state.marine_worlds)) >= 5:
        E.score(state, p, "conservation", 1)


@E.register(E.ENDGAME, "225", "226")
def five_continents(state, p):
    if _distinct(state, p, T.CONTINENTS) >= 5:
        E.score(state, p, "conservation", 1)


@E.register(E.ENDGAME, "241")
def hydrologist_endgame(state, p):
    if mapinfo.connected_terrain(state.players[p].zoo, "water")[1] == 0:
        E.score(state, p, "conservation", 1)


@E.register(E.ENDGAME, "242")
def geologist_endgame(state, p):
    if mapinfo.connected_terrain(state.players[p].zoo, "rock")[1] == 0:
        E.score(state, p, "conservation", 1)


@E.register(E.ENDGAME, "257")
def side_entrance_endgame(state, p):
    if state.players[p].zoo.is_fully_covered():
        E.score(state, p, "appeal", 5)


@E.register(E.ENDGAME, "258")
def native_seabirds_endgame(state, p):
    E.score(state, p, "conservation", mapinfo.connected_terrain(state.players[p].zoo, "water")[1] // 2)


@E.register(E.ENDGAME, "259")
def native_lizards_endgame(state, p):
    E.score(state, p, "conservation", mapinfo.connected_terrain(state.players[p].zoo, "rock")[1] // 2)


@E.register(E.ENDGAME, "260")
def native_farm_animals_endgame(state, p):
    E.score(state, p, "conservation", len(mapinfo.empty_spaces(state.players[p].zoo)) // 6)


@E.register(E.ENDGAME, "264")
def new_world_monkeys_endgame(state, p):
    E.score(state, p, "conservation", mapinfo.bonus_spaces(state.players[p].zoo)[1] // 2)


# ---- Marine Worlds sponsors 265..280 --------------------------------------

@E.register(E.IMMEDIATE, "265")
def franchise_business_immediate(state, p):
    E.gain(state, p, "kiosk", 1)


@E.register(E.INCOME, "265")
def franchise_business_income(state, p):
    n = sum(state.players[q].zoo.count("kiosk") for q in _others(state, p))
    E.gain(state, p, "money", n)


@E.register(E.ENDGAME, "265")
def franchise_business_endgame(state, p):
    if state.players[p].zoo.count("kiosk") >= 5:
        E.score(state, p, "conservation", 1)


@E.register(E.IMMEDIATE, "267")
def farm_cat_immediate(state, p):
    zoo = state.players[p].zoo
    n = zoo.count("kiosk") + zoo.count("pavilion")
    gain = 5 if n >= 7 else 3 if n >= 4 else 1 if n >= 1 else 0
    E.gain(state, p, "appeal", gain)


@E.register(E.ENDGAME, "267")
def farm_cat_endgame(state, p):
    zoo = state.players[p].zoo
    empty = set(mapinfo.empty_spaces(zoo))
    qualifying = 0
    for b in zoo.buildings:
        if b.kind != "kiosk":
            continue
        adj_empty = sum(1 for c in b.cells for n in neighbors(c) if n in empty)
        if adj_empty >= 3:
            qualifying += 1
    E.score(state, p, "conservation", min(3, qualifying))


@E.register(E.IMMEDIATE, "268")
def conference_europe_immediate(state, p):
    n = _icons(state, p).get("europe", 0)
    money = 10 if n >= 5 else 5 if n >= 3 else 2 if n >= 1 else 0
    E.gain(state, p, "money", money)


@E.register(E.ICON_TRIGGERS, "268")
def conference_europe_trigger(state, owner, player, icons, new_icons):
    if player == owner:
        for _ in range(icons.get("europe", 0)):
            if state.turn:
                after_finishing(state, "ab_mark", owner, optional=True)
            else:
                push(state, "ab_mark", owner, optional=True)


@E.register(E.ENDGAME, "268")
def conference_europe_endgame(state, p):
    if state.players[p].donations_made >= 3:
        E.score(state, p, "conservation", 1)


def _enclosure_expansions(state, p):
    """[(building_id, new_cells_key, added_cell)] for Conference on Australia (269)."""
    player = state.players[p]
    zoo = player.zoo
    build2 = "build" in player.upgraded
    any_terrain = "219" in player.zoo_cards
    out = []
    for b in zoo.buildings:
        if b.kind != "enclosure" or b.size >= 5:
            continue
        base = SHAPES[("enclosure", b.size + 1)]
        seen_add = set()
        for placed, fs, non_plain, _, has_build2, _, _, _ in _shape_positions(zoo.mapdef, base):
            if not (b.cells < fs):
                continue
            added = next(iter(fs - b.cells))
            if added in seen_add or added in zoo.cell_owner:
                continue
            if zoo.mapdef.cells[added].terrain != "plain" and not any_terrain:
                continue
            if has_build2 and not build2:
                continue
            seen_add.add(added)
            out.append((b.id, E.cells_key(fs), added))
    return out


def _conf_aus_options(state, frame):
    opts = [Option(("expand", bid, added), f"Expand enclosure {bid} onto {added}")
            for bid, _, added in _enclosure_expansions(state, frame.player)]
    return opts + [E.SKIP]


def _conf_aus_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] != "expand":
        return
    p = frame.player
    player = state.players[p]
    zoo = player.zoo
    bid, added = option.key[1], option.key[2]
    b = zoo.buildings[bid]
    b.size += 1
    b.cells = b.cells | {added}
    zoo.cell_owner[added] = b.id
    zoo._placements.clear()
    if b.occupied:
        E.gain(state, p, "appeal", 2)
    if not player.full_cover_scored and zoo.is_fully_covered():
        player.full_cover_scored = True
        E.gain(state, p, "appeal", T.FULL_COVER_APPEAL)
    if "280" not in player.zoo_cards:
        bonus = zoo.mapdef.cells[added].bonus
        if bonus:
            E.apply_effects(state, p, T.PLACEMENT_BONUS[bonus])
            if "221" in player.zoo_cards and zoo.mapdef.is_border(added):
                E.apply_effects(state, p, T.PLACEMENT_BONUS[bonus])


@E.register(E.ICON_TRIGGERS, "269")
def conference_australia_trigger(state, owner, player, icons, new_icons):
    if player == owner:
        for _ in range(icons.get("australia", 0)):
            if _enclosure_expansions(state, owner):
                push(state, "conf_aus_269", owner)


@E.register(E.ENDGAME, "269")
def conference_australia_endgame(state, p):
    E.score(state, p, "appeal", min(5, len(state.players[p].tucked)))


def _mre_options(state, frame):
    player = state.players[frame.player]
    opts = [Option(("expedition", cid), f"Expedition: discard {cards.card(cid)['name']} for +1 CP")
            for cid in player.zoo_cards
            if cards.card(cid)["type"] == "sponsor" and cards.card(cid).get("human")]
    opts.append(Option(("scuba",), "Scuba Dive 3"))
    return opts


def _mre_apply(state, frame, option):
    pop(state, frame)
    p = frame.player
    if option.key[0] == "expedition":
        cid = option.key[1]
        player = state.players[p]
        player.zoo_cards.remove(cid)
        state.discard.append(cid)
        player._icons = None
        E.gain(state, p, "conservation", 1)
    else:
        AB.scuba_dive(state, p, "270", 3)


@E.register(E.ICON_TRIGGERS, "270")
def marine_research_expedition_trigger(state, owner, player, icons, new_icons):
    if player == owner:
        for _ in range(icons.get("seaAnimal", 0)):
            push(state, "mre_270", owner)


def _excavation_site_hook(state, p, building):
    player = state.players[p]
    if building.name != "271" or "280" in player.zoo_cards:
        return
    for c in sorted(building.cells):
        bonus = player.zoo.mapdef.cells[c].bonus
        if bonus:
            E.apply_effects(state, p, T.PLACEMENT_BONUS[bonus])


@E.register(E.ENDGAME, "271")
def excavation_site_endgame(state, p):
    if sum(mapinfo.bonus_spaces(state.players[p].zoo)) == 0:
        E.score(state, p, "conservation", 1)


@E.register(E.IMMEDIATE, "272")
def expansion_area_immediate(state, p):
    push(state, "free_build", p, kinds=[("enclosure", 3)])


@E.register(E.ENDGAME, "272")
def expansion_area_endgame(state, p):
    if not mapinfo.empty_border_spaces(state.players[p].zoo):
        E.score(state, p, "conservation", 1)


def _pub_donate_options(state, frame):
    from .actions import association as ASSOC
    cost = ASSOC._donation_cost_for(state, frame.player)
    opts = []
    if state.players[frame.player].money >= cost:
        opts.append(Option(("donate",), f"Publications: donate {cost} money for +1 CP"))
    return opts + [E.SKIP]


def _pub_donate_apply(state, frame, option):
    from .actions import association as ASSOC
    pop(state, frame)
    if option.key[0] == "donate":
        p = frame.player
        cost = ASSOC._donation_cost_for(state, p)
        state.players[p].money -= cost
        state.donations += 1
        state.players[p].donations_made += 1
        E.gain(state, p, "conservation", 1)


@E.register(E.IMMEDIATE, "273")
def publications_immediate(state, p):
    from .actions import association as ASSOC
    if state.players[p].money >= ASSOC._donation_cost_for(state, p):
        push(state, "pub_donate", p)


@E.register(E.INCOME, "274")
def mascot_statue_income(state, p):
    E.gain(state, p, "appeal", 1)


@E.register(E.ENDGAME_LAST, "274")
def mascot_statue_endgame(state, p, appeals):
    mine = appeals[p]
    higher = sum(1 for q, a in enumerate(appeals) if q != p and a > mine)
    E.score(state, p, "appeal", 2 * higher)


def _hw_options(state, frame):
    pets = sorted({c for c in state.discard
                   if cards.card(c)["type"] == "animal" and "pet" in cards.card(c).get("tags", [])})
    return [Option(("take", c), f"Take {cards.card(c)['name']} from discard") for c in pets] or [E.SKIP]


def _hw_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "take":
        state.discard.remove(option.key[1])
        E.to_hand(state, frame.player, option.key[1], True)


@E.register(E.IMMEDIATE, "275")
def horse_whisperer_immediate(state, p):
    if any(cards.card(c)["type"] == "animal" and "pet" in cards.card(c).get("tags", []) for c in state.discard):
        push(state, "hw_discard_pick", p)


def _lg_appeal_auto(state, frame):
    pop(state, frame)
    E.gain(state, frame.player, "appeal", state.players[frame.player].zoo.count("pavilion"))


@E.register(E.IMMEDIATE, "276")
def landscape_gardener_immediate(state, p):
    push(state, "lg_276_appeal", p)
    push(state, "free_build", p, kinds=[("pavilion", 1)])


def _landscape_gardener_hook(state, p, building):
    player = state.players[p]
    if building.kind == "pavilion" and "276" in player.zoo_cards and not state.turn.get("lg_276_xtoken"):
        state.turn["lg_276_xtoken"] = True
        E.gain(state, p, "xtoken", 1)


@E.register(E.ENDGAME, "279")
def underwater_tunnel_endgame(state, p):
    zoo = state.players[p].zoo
    tunnel = next((b for b in zoo.buildings if b.name == "279" and b.cells), None)
    if tunnel is None:
        return
    adj_aq = sum(1 for a in zoo.adjacent_buildings(tunnel) if a.kind == "aquarium")
    E.score(state, p, "appeal", 5 if adj_aq >= 2 else 3 if adj_aq == 1 else 0)


def _recon_destinations(state, p, building):
    """Legal cells where `building` could be repositioned by 280 Reconstruction."""
    from .actions import animals as AN
    player = state.players[p]
    zoo = player.zoo
    old_cells = building.cells
    # Temporarily free this building's cells to compute legal destinations.
    for c in old_cells:
        zoo.cell_owner.pop(c, None)
    zoo._placements.clear()
    try:
        spec = cards.card(building.name).get("building") if building.kind == "unique" and building.name else None
        shape = [tuple(pt) for pt in spec["shape"]] if spec else None
        need_rock = spec["rock"] if spec else 0
        need_water = spec["water"] if spec else 0
        min_border = spec["min_border"] if spec else 0
        adjacent = spec["needs_adjacency"] if spec else True
        on_water = bool(spec.get("on_water")) if spec else False
        # Temporarily hide building kind so max-1 special checks do not block moving the same building.
        saved_kind = building.kind
        building.kind = "moving"
        try:
            spots = zoo.legal_placements(
                saved_kind, building.size, build2="build" in player.upgraded, shape=shape,
                need_rock=need_rock, need_water=need_water, min_border=min_border,
                adjacent=adjacent, any_terrain="219" in player.zoo_cards, on_water=on_water,
            )
        finally:
            building.kind = saved_kind
        # Housed animals must still satisfy rock/water adjacency on the new cells.
        housed = [cid for cid, ent in player.housing.items()
                  if any(bid == building.id for bid, _ in AN.housing_pairs(ent))]
        valid = []
        for fs in spots:
            if fs == old_cells:
                continue
            if housed and not ("219" in player.zoo_cards):
                ok = True
                for cid in housed:
                    enc = cards.card(cid)["enclosure"]
                    if (zoo.adjacent_terrain(fs, "rock") < AN._num(enc.get("rock"))
                            or zoo.adjacent_terrain(fs, "water") < AN._num(enc.get("water"))):
                        ok = False
                        break
                if not ok:
                    continue
            valid.append(fs)
        return valid
    finally:
        for c in old_cells:
            zoo.cell_owner[c] = building.id
        zoo._placements.clear()


def _recon_options(state, frame):
    d = frame.data
    p = frame.player
    zoo = state.players[p].zoo
    if d.get("picked") is not None:
        b = zoo.buildings[d["picked"]]
        spots = _recon_destinations(state, p, b)
        return [Option(("place_recon", b.id, E.cells_key(fs)), f"Move building {b.id} to {E.cells_key(fs)}")
                for fs in spots] + [Option(("cancel_recon",), "Pick another building")]
    opts = []
    for b in zoo.buildings:
        if b.cells and b.id not in d["moved"] and _recon_destinations(state, p, b):
            opts.append(Option(("pick_recon", b.id), f"Reposition {b.kind} (id {b.id})"))
    return opts + [Option(("done",), "Finish repositioning")]


def _recon_apply(state, frame, option):
    d = frame.data
    p = frame.player
    kind = option.key[0]
    if kind == "done":
        pop(state, frame)
        return
    if kind == "cancel_recon":
        d["picked"] = None
        return
    if kind == "pick_recon":
        d["picked"] = option.key[1]
        return
    _, bid, cells_k = option.key
    zoo = state.players[p].zoo
    b = zoo.buildings[bid]
    for c in b.cells:
        zoo.cell_owner.pop(c, None)
    b.cells = frozenset(cells_k)
    for c in b.cells:
        zoo.cell_owner[c] = b.id
    zoo._placements.clear()
    d["moved"].append(bid)
    d["picked"] = None
    d["left"] -= 1
    if d["left"] <= 0:
        pop(state, frame)


@E.register(E.IMMEDIATE, "280")
def reconstruction_immediate(state, p):
    push(state, "free_build", p, kinds=[("kiosk", 1)])
    push(state, "free_build", p, kinds=[("pavilion", 1)])
    if any(b.cells for b in state.players[p].zoo.buildings):
        push(state, "recon_280", p, left=3, moved=[], picked=None)


@E.register(E.ENDGAME, "280")
def reconstruction_endgame(state, p):
    if state.players[p].zoo.is_fully_covered():
        E.score(state, p, "appeal", 5)


register_choice("conf_aus_269", _conf_aus_options, _conf_aus_apply)
register_choice("mre_270", _mre_options, _mre_apply)
register_choice("pub_donate", _pub_donate_options, _pub_donate_apply)
register_choice("hw_discard_pick", _hw_options, _hw_apply)
register_auto("lg_276_appeal", _lg_appeal_auto)
register_choice("recon_280", _recon_options, _recon_apply)
