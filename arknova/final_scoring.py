"""Final scoring (conservation points) for the 11 base-game endgame cards "001" to "011".

Each card registers one function in `effects.ENDGAME`. The function adds its points
through `effects.score`, and never more than MAX_POINTS per card.

Importing this module registers the cards (`arknova/__init__.py` does).
"""
from . import cards, effects as E, mapinfo, tables as T
from .hexmap import orientations

MAX_POINTS = 4


def threshold_points(card_id, count, marine_worlds=False):
    """Conservation points for `count` on a threshold card.

    When `marine_worlds=True`, uses the card's `scoring_marine_worlds_revision` table if present.
    """
    c = cards.card(card_id)
    tiers = c.get("scoring_marine_worlds_revision", c["scoring"]) if marine_worlds else c["scoring"]
    points = 0
    for tier in sorted(tiers, key=lambda t: t["threshold"]):
        if count >= tier["threshold"]:
            points = tier["conservation"]
    return min(points, MAX_POINTS)


def _award(state, p, points):
    if points > 0:
        E.score(state, p, "conservation", min(points, MAX_POINTS))


def _threshold(state, p, card_id, count):
    _award(state, p, threshold_points(card_id, count, marine_worlds=state.marine_worlds))


@E.register(E.ENDGAME, "001")
def large_animal_zoo(state, p):
    player = state.players[p]
    large = sum(1 for c in player.zoo_cards if cards.is_large(c))
    _threshold(state, p, "001", large)


@E.register(E.ENDGAME, "002")
def small_animal_zoo(state, p):
    player = state.players[p]
    small = sum(1 for c in player.zoo_cards if cards.is_small(c))
    _threshold(state, p, "002", small)


@E.register(E.ENDGAME, "003")
def research_zoo(state, p):
    player = state.players[p]
    _threshold(state, p, "003", cards.icons(player).get("science", 0))


@E.register(E.ENDGAME, "004")
def architectural_zoo(state, p):
    zoo = state.players[p].zoo
    conditions = [
        mapinfo.connected_terrain(zoo, "water")[1] == 0,
        mapinfo.connected_terrain(zoo, "rock")[1] == 0,
        mapinfo.all_border_connected(zoo),
        zoo.is_fully_covered(),
    ]
    _award(state, p, sum(conditions))


@E.register(E.ENDGAME, "005")
def conservation_zoo(state, p):
    _threshold(state, p, "005", state.players[p].projects_supported)


@E.register(E.ENDGAME, "006")
def naturalists_zoo(state, p):
    _threshold(state, p, "006", len(mapinfo.empty_spaces(state.players[p].zoo)))


@E.register(E.ENDGAME, "007")
def favorite_zoo(state, p):
    _threshold(state, p, "007", state.players[p].reputation)


@E.register(E.ENDGAME, "008")
def sponsored_zoo(state, p):
    player = state.players[p]
    sponsors = sum(1 for c in player.zoo_cards if cards.card(c)["type"] == "sponsor")
    _threshold(state, p, "008", sponsors)


@E.register(E.ENDGAME, "009")
def diverse_species_zoo(state, p):
    player = state.players[p]
    right = state.players[(p - 1) % state.n]
    mine = cards.icons(player)
    theirs = cards.icons(right)
    cats = T.animal_categories(state.marine_worlds)
    more = sum(1 for cat in cats if mine.get(cat, 0) > theirs.get(cat, 0))
    _award(state, p, min(more, MAX_POINTS))


@E.register(E.ENDGAME, "010")
def climbing_park(state, p):
    _threshold(state, p, "010", cards.icons(state.players[p]).get("rock", 0))


@E.register(E.ENDGAME, "011")
def aquatic_park(state, p):
    _threshold(state, p, "011", cards.icons(state.players[p]).get("water", 0))


# ---- Marine Worlds final scoring cards 012..017 ----------------------------

@E.register(E.ENDGAME, "012")
def designer_zoo(state, p):
    shapes = {min(orientations(b.cells)) for b in state.players[p].zoo.buildings if b.cells}
    _threshold(state, p, "012", len(shapes))


@E.register(E.ENDGAME, "013")
def specialized_habitat_zoo(state, p):
    player = state.players[p]
    have = cards.icons(player)
    eligible = [c for c in T.CONTINENTS if c not in player.supported_base_icons]
    best = max((have.get(c, 0) for c in eligible), default=0)
    _threshold(state, p, "013", best)


@E.register(E.ENDGAME, "014")
def specialized_species_zoo(state, p):
    player = state.players[p]
    have = cards.icons(player)
    eligible = [c for c in T.animal_categories(state.marine_worlds) if c not in player.supported_base_icons]
    best = max((have.get(c, 0) for c in eligible), default=0)
    _threshold(state, p, "014", best)


@E.register(E.ENDGAME, "015")
def catered_picnic_areas(state, p):
    zoo = state.players[p].zoo
    _threshold(state, p, "015", min(zoo.count("kiosk"), zoo.count("pavilion")))


@E.register(E.ENDGAME, "016")
def accessible_zoo(state, p):
    conds = sum(len(cards.card(cid).get("requirements", [])) for cid in state.players[p].zoo_cards)
    _threshold(state, p, "016", conds)


@E.register(E.ENDGAME, "017")
def international_zoo(state, p):
    player = state.players[p]
    right = state.players[(p - 1) % state.n]
    mine = cards.icons(player)
    theirs = cards.icons(right)
    more = sum(1 for c in T.CONTINENTS if mine.get(c, 0) + player.partner_zoos.count(c) > theirs.get(c, 0))
    _award(state, p, min(more, MAX_POINTS))
