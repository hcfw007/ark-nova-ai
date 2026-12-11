"""Basic animal abilities: card draws, display and discard manipulation, and simple icon-count gains."""
from . import cards, effects
from .abilities import ability
from .state import Option, pop, push, register_choice

DONE = Option(("done",), "Done")
SUN_BATHING_PRICE = 4
POUCH_APPEAL = 2


def _draw_into_hand(state, p, n):
    for _ in range(n):
        c = effects.draw_from_deck(state)
        if c is not None:
            effects.to_hand(state, p, c, False)  # drawn face down from the deck


def _icons_everywhere(state, icon):
    return sum(cards.icons(pl).get(icon, 0) for pl in state.players)


# ---- simple gains -----------------------------------------------------------

@ability("SPRINT")
def sprint(state, p, card_id, value):
    _draw_into_hand(state, p, value)


@ability("JUMPING")
def jumping(state, p, card_id, value):
    effects.advance_break(state, p, value)
    effects.gain(state, p, "money", value)


@ability("INVENTIVE")
def inventive(state, p, card_id, value):
    effects.gain(state, p, "xtoken", 1)


@ability("INVENTIVE_BEAR")
def inventive_bear(state, p, card_id, value):
    effects.gain(state, p, "xtoken", min(3, _icons_everywhere(state, "bear")))


@ability("INVENTIVE_PRIMARY")
def inventive_primary(state, p, card_id, value):
    n = cards.icons(state.players[p]).get("primate", 0)
    effects.gain(state, p, "xtoken", 3 if n >= 5 else 2 if n >= 3 else 1 if n >= 1 else 0)


@ability("PACK")
def pack(state, p, card_id, value):
    effects.gain(state, p, "appeal", cards.icons(state.players[p]).get("predator", 0))


@ability("PETTING_ZOO_ANIMAL")
def petting_zoo_animal(state, p, card_id, value):
    effects.gain(state, p, "appeal", 3 * cards.icons(state.players[p]).get("pet", 0))


@ability("ICONIC_ANIMAL")
def iconic_animal(state, p, card_id, value):
    effects.gain(state, p, "appeal", min(8, _icons_everywhere(state, str(value).lower())))


@ability("FULL_THROATED")
def full_throated(state, p, card_id, value):
    effects.gain(state, p, "worker", 1)


# ---- pick N from a revealed set (Perception, Scavenging) ---------------------

def _pick_options(state, frame):
    return [Option(("pick", c), f"Keep {cards.card(c)['name']}") for c in frame.data["cards"]]


def _pick_apply(state, frame, option):
    d = frame.data
    d["cards"].remove(option.key[1])
    # Perception / Scavenging draw cards (not "reveal"): only the owner sees them
    effects.to_hand(state, frame.player, option.key[1], False)
    d["count"] -= 1
    if d["count"] <= 0 or not d["cards"]:
        state.discard.extend(d["cards"])
        pop(state, frame)


def _offer_pick(state, p, revealed, keep):
    revealed = [c for c in revealed if c is not None]
    if len(revealed) <= keep:
        for c in revealed:
            effects.to_hand(state, p, c, False)  # same drawn-not-revealed cards as above
    else:
        push(state, "ab_pick", p, cards=revealed, count=keep)


@ability("PERCEPTION_4")
def perception(state, p, card_id, value):
    _offer_pick(state, p, [effects.draw_from_deck(state) for _ in range(4)], 2)


@ability("SCAVENGING")
def scavenging(state, p, card_id, value):
    state.rng.shuffle(state.discard)
    taken = [state.discard.pop() for _ in range(min(value, len(state.discard)))]
    _offer_pick(state, p, taken, 1)


# ---- Hunter -----------------------------------------------------------------

def _hunter_options(state, frame):
    return [Option(("take", c), f"Take {cards.card(c)['name']}") for c in frame.data["cards"]
            if cards.card(c)["type"] == "animal"] + [effects.SKIP]


def _hunter_apply(state, frame, option):
    pop(state, frame)
    revealed = frame.data["cards"]
    if option.key[0] == "take":
        revealed.remove(option.key[1])
        effects.to_hand(state, frame.player, option.key[1], True)  # Hunter text says "reveal"
    state.discard.extend(revealed)


@ability("HUNTER")
def hunter(state, p, card_id, value):
    revealed = [c for c in (effects.draw_from_deck(state) for _ in range(value)) if c is not None]
    if any(cards.card(c)["type"] == "animal" for c in revealed):
        push(state, "ab_hunter", p, cards=revealed)
    else:
        state.discard.extend(revealed)


# ---- Snapping and Sponsor Magnet ----------------------------------------------

def _snap_options(state, frame):
    options = [Option(("take", i), f"Take display folder {i + 1}")
               for i, c in enumerate(state.display) if c is not None]
    if frame.data["can_replenish"]:
        options.append(Option(("replenish",), "Replenish the display"))
    return options + [effects.SKIP]


def _snap_apply(state, frame, option):
    d = frame.data
    if option.key[0] == "skip":
        pop(state, frame)
    elif option.key[0] == "replenish":
        d["can_replenish"] = False
        effects.refill_display(state)
    else:
        effects.to_hand(state, frame.player, effects.take_from_display(state, option.key[1]), True)  # display
        d["left"] -= 1
        d["can_replenish"] = d["replenish_between"] and d["left"] > 0
        d["replenish_between"] = False
        if d["left"] <= 0:
            pop(state, frame)


def _snapping(state, p, n):
    push(state, "ab_snap", p, left=n, can_replenish=False, replenish_between=n > 1)


@ability("SNAPPING_1")
def snapping_1(state, p, card_id, value):
    _snapping(state, p, 1)


@ability("SNAPPING_2")
def snapping_2(state, p, card_id, value):
    _snapping(state, p, 2)


@ability("SPONSOR_MAGNET")
def sponsor_magnet(state, p, card_id, value):
    for i, c in enumerate(state.display):
        if c is not None and cards.card(c)["type"] == "sponsor":
            effects.to_hand(state, p, effects.take_from_display(state, i), True)  # display


# ---- Sun Bathing, Digging, Pouch -------------------------------------------

def _hand_options(verb):
    return lambda state, frame: [Option((verb, c), f"{verb} {cards.card(c)['name']}")
                                 for c in state.players[frame.player].hand] + [DONE]


def _sun_apply(state, frame, option):
    player = state.players[frame.player]
    frame.data["left"] -= 1
    if option.key[0] == "done" or frame.data["left"] <= 0 or (option.key[0] == "sell" and len(player.hand) <= 1):
        pop(state, frame)
    if option.key[0] == "sell":
        player.hand.remove(option.key[1])
        state.discard.append(option.key[1])
        effects.gain(state, frame.player, "money", SUN_BATHING_PRICE)


@ability("SUN_BATHING")
def sun_bathing(state, p, card_id, value):
    if state.players[p].hand and value > 0:
        push(state, "ab_sun", p, left=value)


def _dig_options(state, frame):
    return ([Option(("discard_display", i), f"Discard display folder {i + 1}")
             for i, c in enumerate(state.display) if c is not None]
            + [Option(("discard_hand", c), f"Discard {cards.card(c)['name']} and draw")
               for c in state.players[frame.player].hand] + [DONE])


def _dig_apply(state, frame, option):
    player = state.players[frame.player]
    frame.data["left"] -= 1
    if option.key[0] == "done" or frame.data["left"] <= 0:
        pop(state, frame)
    if option.key[0] == "discard_display":
        idx = option.key[1]
        card_id = state.display[idx]
        if card_id in state.display_marks:
            owner = state.display_marks.pop(card_id)
            state.display[idx] = None
            effects.refill_display(state)
            effects.to_hand(state, owner, card_id, True)
        else:
            state.display[idx] = None
            effects.refill_display(state)  # refill first so a reshuffle cannot return the discarded card
            if card_id is not None:
                state.discard.append(card_id)
    elif option.key[0] == "discard_hand":
        drawn = effects.draw_from_deck(state)  # draw first so the discarded card cannot be redrawn
        player.hand.remove(option.key[1])
        state.discard.append(option.key[1])
        if drawn is not None:
            effects.to_hand(state, frame.player, drawn, False)  # deck draw


@ability("DIGGING")
def digging(state, p, card_id, value):
    if value > 0:
        push(state, "ab_dig", p, left=value)


def _pouch_apply(state, frame, option):
    player = state.players[frame.player]
    frame.data["left"] -= 1
    if option.key[0] == "done" or frame.data["left"] <= 0 or len(player.hand) <= 1:
        pop(state, frame)
    if option.key[0] == "tuck":
        player.hand.remove(option.key[1])
        player.tucked.append(option.key[1])
        effects.gain(state, frame.player, "appeal", POUCH_APPEAL)


@ability("POUCH")
def pouch(state, p, card_id, value):
    if state.players[p].hand and value > 0:
        push(state, "ab_pouch", p, left=value)


# ---- Resistance, Assertion, Dominance -----------------------------------------

def _resist_options(state, frame):
    return [Option(("keep", c), f"Keep final scoring card {c}") for c in frame.data["cards"]]


def _resist_apply(state, frame, option):
    pop(state, frame)
    kept = option.key[1]
    state.players[frame.player].final_cards.append(kept)
    for c in frame.data["cards"]:
        if c != kept:
            state.final_deck.insert(0, c)


@ability("RESISTANCE")
def resistance(state, p, card_id, value):
    drawn = [state.final_deck.pop() for _ in range(min(2, len(state.final_deck)))]
    if len(drawn) == 1:
        state.players[p].final_cards.append(drawn[0])
    elif drawn:
        push(state, "ab_resist", p, cards=drawn)


def _project_options(state, frame):
    only = frame.data["only"]
    return [Option(("take", c), f"Take base project {cards.card(c)['name']}") for c in state.base_project_deck
            if only is None or c in only] + [effects.SKIP]


def _project_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "take":
        state.base_project_deck.remove(option.key[1])
        effects.to_hand(state, frame.player, option.key[1], True)  # base projects lie face up on the table


@ability("ASSERTION")
def assertion(state, p, card_id, value):
    if state.base_project_deck:
        push(state, "ab_project", p, only=None)


PRIMATES_PROJECT = "108"


@ability("DOMINANCE")
def dominance(state, p, card_id, value):
    if PRIMATES_PROJECT in state.base_project_deck:
        push(state, "ab_project", p, only=[PRIMATES_PROJECT])


# ---- Marine Worlds animal abilities & Reef keywords ------------------------

@ability("HELPFUL")
def helpful(state, p, card_id, value):
    return  # no reef effect of its own; its presence in reef_dweller_abilities triggers all other reefs


@ability("APPEAL")
def reef_appeal(state, p, card_id, value):
    effects.gain(state, p, "appeal", value or 0)


@ability("REEF_MONEY")
def reef_money(state, p, card_id, value):
    effects.gain(state, p, "money", value or 0)


@ability("REPUTATION")
def reef_reputation(state, p, card_id, value):
    effects.gain(state, p, "reputation", value or 0)


@ability("CONSERVATION_POINT")
def reef_conservation(state, p, card_id, value):
    effects.gain(state, p, "conservation", value or 0)


@ability("WATER_AFFINITY")
def water_affinity(state, p, card_id, value):
    player = state.players[p]
    for b in player.zoo.buildings:
        if b.kind == "petting_zoo" and player.zoo.adjacent_terrain(b.cells, "water") > 0:
            effects.gain(state, p, "appeal", value or 0)
            return


@ability("SEA_ANIMAL_MAGNET")
def sea_animal_magnet(state, p, card_id, value):
    for i, c in enumerate(state.display):
        if c is not None and cards.icons_of(c).get("seaAnimal", 0) > 0:
            effects.to_hand(state, p, effects.take_from_display(state, i), True)


@ability("MONKEY_GANG")
def monkey_gang(state, p, card_id, value):
    effects.search_deck_icon(state, p, "primate")


@ability("MARKETING")
def marketing(state, p, card_id, value):
    push(state, "paid_sponsor", p)


@ability("ADAPT")
def adapt(state, p, card_id, value):
    effects.gain(state, p, "adapt", value or 1)


@ability("CAMOUFLAGE")
def camouflage(state, p, card_id, value):
    state.turn["camouflage"] = state.turn.get("camouflage", 0) + 1


# ---- Take Card in Range (Reef: 537 Blackbar Triggerfish) -------------------

def _take_range_options(state, frame):
    opts = [Option(("display", i), f"Take folder {i + 1}") for i in effects.cards_in_range(state, frame.player)]
    return opts or [effects.SKIP]


def _take_range_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "display":
        effects.to_hand(state, frame.player, effects.take_from_display(state, option.key[1]), True)


@ability("TAKE_CARD_IN_RANGE")
def take_card_in_range(state, p, card_id, value):
    if effects.cards_in_range(state, p):
        push(state, "ab_take_range", p)


# ---- Trade (531 Palette Surgeonfish) ---------------------------------------

def _trade_options(state, frame):
    from . import tables as T
    player = state.players[frame.player]
    opts = []
    if player.xtokens >= 1:
        opts.append(Option(("x_to_money",), "Trade 1 X-token for 5 money"))
    if player.money >= 5 and player.xtokens < T.MAX_XTOKENS:
        opts.append(Option(("money_to_x",), "Trade 5 money for 1 X-token"))
    return opts + [effects.SKIP]


def _trade_apply(state, frame, option):
    pop(state, frame)
    player = state.players[frame.player]
    if option.key[0] == "x_to_money":
        player.xtokens -= 1
        effects.gain(state, frame.player, "money", 5)
    elif option.key[0] == "money_to_x":
        player.money -= 5
        effects.gain(state, frame.player, "xtoken", 1)


@ability("TRADE")
def trade(state, p, card_id, value):
    push(state, "ab_trade", p)


# ---- Scuba Dive (551, 552, 270) --------------------------------------------

def _scuba_options(state, frame):
    return [Option(("take", c), f"Take {cards.card(c)['name']}") for c in frame.data["cards"]
            if cards.card(c)["type"] == "sponsor"] + [effects.SKIP]


def _scuba_apply(state, frame, option):
    pop(state, frame)
    revealed = frame.data["cards"]
    if option.key[0] == "take":
        revealed.remove(option.key[1])
        effects.to_hand(state, frame.player, option.key[1], True)
    state.discard.extend(revealed)


@ability("SCUBA_DIVE")
def scuba_dive(state, p, card_id, value):
    if value is None:
        ic = cards.icons(state.players[p])
        x = ic.get("seaAnimal", 0) + ic.get("reptile", 0)
    else:
        x = value
    if x <= 0:
        return
    revealed = [c for c in (effects.draw_from_deck(state) for _ in range(x)) if c is not None]
    if any(cards.card(c)["type"] == "sponsor" for c in revealed):
        push(state, "ab_scuba", p, cards=revealed)
    else:
        state.discard.extend(revealed)


# ---- Shark Attack (544, 546) -----------------------------------------------

def _shark_options(state, frame):
    opts = [Option(("shark", i), f"Shark Attack: discard {cards.card(state.display[i])['name']} (folder {i + 1})")
            for i in effects.cards_in_range(state, frame.player)
            if cards.card(state.display[i])["type"] == "animal"]
    return opts + [DONE]


def _shark_apply(state, frame, option):
    if option.key[0] == "done":
        pop(state, frame)
        return
    idx = option.key[1]
    cid = effects.discard_from_display(state, idx)
    if cid is not None:
        effects.gain(state, frame.player, "appeal", cards.card(cid).get("appeal", 0) // 2)
    frame.data["left"] -= 1
    if frame.data["left"] <= 0 or not any(
        cards.card(state.display[i])["type"] == "animal" for i in effects.cards_in_range(state, frame.player)
    ):
        pop(state, frame)


@ability("SHARK_ATTACK")
def shark_attack(state, p, card_id, value):
    if value and any(cards.card(state.display[i])["type"] == "animal" for i in effects.cards_in_range(state, p)):
        push(state, "ab_shark", p, left=value)


# ---- Glide (543, 550) ------------------------------------------------------

def _glide_discard_options(state, frame):
    return [Option(("discard", c), f"Glide: discard {cards.card(c)['name']}")
            for c in state.players[frame.player].hand] + [DONE]


def _glide_discard_apply(state, frame, option):
    player = state.players[frame.player]
    d = frame.data
    if option.key[0] != "done":
        cid = option.key[1]
        player.hand.remove(cid)
        state.discard.append(cid)
        d["icons"] += cards.icons_of(cid).get("seaAnimal", 0)
        d["left"] -= 1
    if option.key[0] == "done" or d["left"] <= 0 or not player.hand:
        pop(state, frame)
        if d["icons"] > 0:
            push(state, "ab_glide_reward", frame.player, left=d["icons"])


def _glide_reward_options(state, frame):
    opts = [
        Option(("reputation",), "Glide reward: +1 Reputation"),
        Option(("appeal",), "Glide reward: +2 Appeal"),
    ]
    player = state.players[frame.player]
    if player.zoo.legal_placements("kiosk", 1, build2="build" in player.upgraded,
                                   any_terrain="219" in player.zoo_cards):
        opts.append(Option(("kiosk",), "Glide reward: free kiosk"))
    return opts


def _glide_reward_apply(state, frame, option):
    frame.data["left"] -= 1
    if frame.data["left"] <= 0:
        pop(state, frame)
    kind = option.key[0]
    if kind == "reputation":
        effects.gain(state, frame.player, "reputation", 1)
    elif kind == "appeal":
        effects.gain(state, frame.player, "appeal", 2)
    elif kind == "kiosk":
        effects.gain(state, frame.player, "kiosk", 1)


@ability("GLIDE")
def glide(state, p, card_id, value):
    if state.players[p].hand and value:
        push(state, "ab_glide_discard", p, left=value, icons=0)


# ---- Cut Down (545 Longcomb Sawfish) ---------------------------------------

def _cut_down_options(state, frame):
    from . import tables as T
    player = state.players[frame.player]
    opts = [Option(("cut", b.id), f"Remove empty size-{b.size} enclosure (id {b.id}) for +{T.BUILD_COST_PER_SPACE * b.size} money")
            for b in player.zoo.buildings if b.kind == "enclosure" and not b.occupied]
    return opts + [effects.SKIP]


def _cut_down_apply(state, frame, option):
    from . import tables as T
    pop(state, frame)
    if option.key[0] == "cut":
        player = state.players[frame.player]
        b = player.zoo.buildings[option.key[1]]
        refund = T.BUILD_COST_PER_SPACE * b.size
        player.zoo.remove_building(b.id)
        effects.gain(state, frame.player, "money", refund)


@ability("CUT_DOWN")
def cut_down(state, p, card_id, value):
    if any(b.kind == "enclosure" and not b.occupied for b in state.players[p].zoo.buildings):
        push(state, "ab_cut_down", p)


# ---- Symbiosis (535 Sharknose Goby, 547 Mediterranean Rainbow) -------------

def _symbiosis_candidates(state, p, source_card_id):
    from .abilities import ABILITIES, PASSIVE
    player = state.players[p]
    found, seen = [], set()
    for cid in player.zoo_cards:
        if cid == source_card_id:
            continue
        c = cards.card(cid)
        if c["type"] != "animal" or "seaAnimal" not in c.get("tags", []):
            continue
        reef_kws = {a["keyword"] for a in c.get("reef_dweller_abilities") or ()}
        for a in c.get("abilities", []):
            kw = a["keyword"]
            if kw in PASSIVE or kw == "SYMBIOSIS" or kw in reef_kws or kw not in ABILITIES:
                continue
            sig = (cid, kw, a["value"])
            if sig not in seen:
                seen.add(sig)
                found.append(sig)
    return found


def _symbiosis_options(state, frame):
    opts = [Option(("copy", cid, kw, val), f"Symbiosis: use {kw} from {cards.card(cid)['name']}")
            for cid, kw, val in frame.data["choices"]]
    return opts + [effects.SKIP]


def _symbiosis_apply(state, frame, option):
    from .abilities import ABILITIES
    pop(state, frame)
    if option.key[0] == "copy":
        _, cid, kw, val = option.key
        ABILITIES[kw](state, frame.player, cid, val)


@ability("SYMBIOSIS")
def symbiosis(state, p, card_id, value):
    choices = _symbiosis_candidates(state, p, card_id)
    if choices:
        push(state, "ab_symbiosis", p, choices=choices)


register_choice("ab_pick", _pick_options, _pick_apply)
register_choice("ab_hunter", _hunter_options, _hunter_apply)
register_choice("ab_snap", _snap_options, _snap_apply)
register_choice("ab_sun", _hand_options("sell"), _sun_apply)
register_choice("ab_dig", _dig_options, _dig_apply)
register_choice("ab_pouch", _hand_options("tuck"), _pouch_apply)
register_choice("ab_resist", _resist_options, _resist_apply)
register_choice("ab_project", _project_options, _project_apply)
register_choice("ab_take_range", _take_range_options, _take_range_apply)
register_choice("ab_trade", _trade_options, _trade_apply)
register_choice("ab_scuba", _scuba_options, _scuba_apply)
register_choice("ab_shark", _shark_options, _shark_apply)
register_choice("ab_glide_discard", _glide_discard_options, _glide_discard_apply)
register_choice("ab_glide_reward", _glide_reward_options, _glide_reward_apply)
register_choice("ab_cut_down", _cut_down_options, _cut_down_apply)
register_choice("ab_symbiosis", _symbiosis_options, _symbiosis_apply)
