"""Card data access. Game state stores card ids only; card facts are looked up here."""
import json
from functools import lru_cache
from pathlib import Path

from . import tables as T
from .tables import CONTINENTS

DATA = Path(__file__).resolve().parent.parent / "data" / "cards.json"


@lru_cache(maxsize=None)
def _loaded_cards():
    """All cards compiled in data/cards.json, indexed by id."""
    cards = json.loads(DATA.read_text())["cards"]
    return {c["id"]: c for c in cards}


@lru_cache(maxsize=None)
def all_cards(marine_worlds=False):
    """Cards by id: base-game only by default, or base + Marine Worlds when marine_worlds=True."""
    loaded = _loaded_cards()
    if marine_worlds:
        return {cid: c for cid, c in loaded.items() if c["source"] in ("base", "marine_world")}
    return {cid: c for cid, c in loaded.items() if c["base_game"]}


def card(card_id):
    return _loaded_cards()[card_id]


def ids_of(card_type, marine_worlds=False, **where):
    return sorted(c["id"] for c in all_cards(marine_worlds).values()
                  if c["type"] == card_type and all(c.get(k) == v for k, v in where.items()))


def zoo_deck_ids(marine_worlds=False):
    """Animals, sponsors and non-base conservation projects: the zoo card deck."""
    return sorted(c["id"] for c in all_cards(marine_worlds).values()
                  if c["type"] in ("animal", "sponsor")
                  or (c["type"] == "project" and c["category"] != "base"))


def icons_of(card_id):
    """Icons one card adds to a zoo: its tags plus its rock/water requirement icons."""
    c = card(card_id)
    counts = {}
    for tag in c.get("tags", []):
        counts[tag] = counts.get(tag, 0) + 1
    enclosure = c.get("enclosure") or {}
    for terrain in ("rock", "water"):
        n = enclosure.get(terrain)
        if isinstance(n, int) and n and terrain not in c.get("tags", []):
            counts[terrain] = counts.get(terrain, 0) + n
    return counts


def is_small(card_id):
    return card(card_id)["type"] == "animal" and card(card_id)["size"] <= 2


def is_large(card_id):
    return card(card_id)["type"] == "animal" and card(card_id)["size"] >= 4


def icons(player):
    """Icon counts in a zoo: card tags (incl. rock/water requirements), partner zoos, universities, aquariums."""
    n_aquariums = player.zoo.count("aquarium")
    key = (tuple(player.zoo_cards), tuple(player.partner_zoos), tuple(player.universities), n_aquariums)
    cached = getattr(player, "_icons", None)
    if cached is not None and cached[0] == key:
        return dict(cached[1])
    counts = {}

    def add(icon, n=1):
        counts[icon] = counts.get(icon, 0) + n

    for cid in player.zoo_cards:
        c = card(cid)
        for tag in c.get("tags", []):
            add(tag)
        enclosure = c.get("enclosure") or {}
        for terrain in ("rock", "water"):
            n = enclosure.get(terrain)
            if isinstance(n, int) and n and terrain not in c.get("tags", []):
                add(terrain, n)
    if n_aquariums:
        add("water", n_aquariums)
    for continent in player.partner_zoos:
        add(continent)
    for university in player.universities:
        if university in T.UNI_CATEGORY:
            add("science", 1)
            add(T.UNI_CATEGORY[university], 1)
        else:
            add("science", {"science2": 2, "science_rep": 1}.get(university, 0))
    counts = {k: v for k, v in counts.items() if v}
    player._icons = (key, counts)
    return dict(counts)


def animal_continents(card_id):
    return [t for t in card(card_id).get("continents", []) if t in CONTINENTS]


def unmet_requirements(player, card_id):
    """Number of play conditions on the card's left side that the player does not meet."""
    c = card(card_id)
    have = icons(player)
    needs = {}
    for r in c.get("requirements", []):
        needs[r] = needs.get(r, 0) + 1
    unmet = 0
    for need, n in needs.items():
        if need in ("animalsII", "sponsorsII"):
            unmet += 0 if need[:-2] in player.upgraded else 1
        elif need == "Partner Zoo":
            continents = animal_continents(card_id)
            owned = [z for z in player.partner_zoos if z in continents] if continents else player.partner_zoos
            need_n = 1 if continents else n
            unmet += max(0, need_n - len(owned))
        elif need == "reputation":
            unmet += 0 if player.reputation >= c["min_reputation"] else 1
        elif need == "reputation_3":
            unmet += 0 if player.reputation >= 3 else 1
        elif need == "appeal":
            unmet += 0 if player.appeal <= c["max_appeal"] else 1
        elif need == "kiosk":
            unmet += max(0, n - player.zoo.count("kiosk"))
        elif need == "university":
            unmet += max(0, n - len(player.universities))
        else:
            unmet += max(0, n - have.get(need, 0))
    return unmet
