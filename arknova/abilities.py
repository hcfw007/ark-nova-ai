"""Animal abilities. Each keyword is one function, resolved when the animal is played.

Register with `@ability("KEYWORD", ...)`; the function gets (state, player_idx, card_id, value)
where value is the number or name printed with the keyword (None if there is none).
Effects worded "after finishing" must queue their choice with `after_finishing(...)` /
`offer_extra_action(...)` instead of pushing a frame directly.
"""
from . import cards
from .state import under

ABILITIES = {}  # keyword -> fn(state, player_idx, card_id, value)
PASSIVE = {"FLOCK_ANIMAL"}  # handled where the rule applies (enclosure choice), nothing to resolve


def ability(*keywords):
    def register(fn):
        for keyword in keywords:
            ABILITIES[keyword] = fn
        return fn
    return register


def after_finishing(state, kind, player, **data):
    """Queue a frame for after the current action (resolved once its action card has moved)."""
    state.turn["after"].append((kind, player, data))


def _resolve_list(state, p, card_id, ability_list):
    for a in reversed(ability_list):  # frames stack, so push the last one first
        if a["keyword"] in PASSIVE:
            continue
        fn = ABILITIES.get(a["keyword"])
        if fn is not None:
            under(state, ("ability", card_id, a["keyword"]), fn, state, p, card_id, a["value"])


def trigger_all_reefs(state, p):
    """Trigger Reef Dweller effects of all Reef Dwellers currently in player p's zoo."""
    player = state.players[p]
    reef_entries = []
    for cid in player.zoo_cards:
        for a in cards.card(cid).get("reef_dweller_abilities") or ():
            reef_entries.append((cid, a))
    for cid, a in reversed(reef_entries):
        if a["keyword"] in PASSIVE:
            continue
        fn = ABILITIES.get(a["keyword"])
        if fn is not None:
            under(state, ("reef", cid, a["keyword"]), fn, state, p, cid, a["value"])


def resolve(state, p, card_id):
    """Resolve the abilities of an animal that was just played, plus Reef Dweller ripple if applicable."""
    c = cards.card(card_id)
    if c.get("reef_dweller_abilities"):
        # Trigger all Reef Dwellers in the zoo (including this card), plus any non-reef abilities on this card.
        reef_kws = {a["keyword"] for a in c["reef_dweller_abilities"]}
        normal_only = [a for a in c.get("abilities", []) if a["keyword"] not in reef_kws]
        trigger_all_reefs(state, p)
        _resolve_list(state, p, card_id, normal_only)
    else:
        _resolve_list(state, p, card_id, c.get("abilities", []))


def missing_keywords(marine_worlds=False):
    used = {a["keyword"] for c in cards.all_cards(marine_worlds).values()
            for a in (c.get("abilities") or []) + (c.get("reef_dweller_abilities") or [])}
    return sorted(used - set(ABILITIES) - PASSIVE)
