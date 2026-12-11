"""Unit tests for Marine Worlds cards, mechanics, aquariums, reefs, universities,
sponsors 265-280, projects 133-139, and endgame cards 001-017."""
import json
from pathlib import Path

from arknova import abilities, cards, effects as E, engine as G, final_scoring, tables as T
from arknova.actions import animals as AN, association as ASSOC, build as B, sponsors as SP


def _mw_game(n_players=2, seed=0, action_variants=None, draft_actions=False):
    s = G.new_game(n_players, seed=seed, marine_worlds=True,
                   action_variants=action_variants, draft_actions=draft_actions)
    # Skip setup_keep for all players deterministically so tests start on P0's turn
    while not s.over and s.stack[-1].kind != "turn":
        G.step(s, G.legal_options(s)[0])
    return s


def _place_aquarium(state, p, size=5):
    zoo = state.players[p].zoo
    spots = zoo.legal_placements("aquarium", size, build2=True)
    assert spots, f"expected legal placement for aquarium size {size}"
    return E.place_building(state, p, "aquarium", size, spots[0])


def _play_turn_action(state, action_name, x=0):
    opts = G.legal_options(state)
    opt = next(o for o in opts if o.key == ("act", action_name, x))
    G.step(state, opt)


# ---- Data & Registry Integrity --------------------------------------------------------------

def test_marine_worlds_card_counts_and_keywords():
    base = cards.all_cards(False)
    full = cards.all_cards(True)
    assert len(base) == 128 + 64 + 32 + 11  # 235 base cards
    assert len(full) == 235 + 32 + 16 + 7 + 6  # 296 base + Marine Worlds cards
    assert abilities.missing_keywords(False) == []
    assert abilities.missing_keywords(True) == []
    variants_path = Path(__file__).resolve().parent.parent / "data" / "action_variants.json"
    variants = json.loads(variants_path.read_text())
    assert len(variants) == 20


# ---- Wave & Mark Mechanics ------------------------------------------------------------------

def test_wave_flush_and_setup_non_trigger():
    # Setup deals 6 cards directly without triggering wave flush
    s = G.new_game(2, seed=1, marine_worlds=True, draft_actions=False)
    assert len(s.display) == 6
    assert len(s.discard) == 0

    # Refilling display with a wave card triggers flush (discard folder 0 & refill)
    s = _mw_game(seed=2)
    s.discard.clear()
    non_wave = next(cid for cid in cards.zoo_deck_ids(False))
    wave_card = "529"
    s.display = [non_wave, non_wave, non_wave, non_wave, non_wave, None]
    s.deck = [non_wave, non_wave, wave_card]  # pop() draws wave_card first, then non_wave
    E.refill_display(s)
    assert non_wave in s.discard  # flushed folder 0
    assert len(s.display) == 6 and all(c is not None for c in s.display)


def test_wave_flush_terminates_on_all_wave_deck():
    s = _mw_game(seed=3)
    wave_ids = [cid for cid, c in cards.all_cards(True).items() if c.get("wave")][:10]
    s.display = wave_ids[:5] + [None]
    s.deck = wave_ids[5:]
    s.discard = []
    E.refill_display(s)
    assert len(s.display) == 6


def test_display_mark_bonus_and_return_to_hand():
    s = _mw_game(seed=4)
    c0, c1 = s.display[0], s.display[1]
    s.display_marks[c0] = 0
    s.display_marks[c1] = 0
    money_before = s.players[0].money
    # Taking marked card grants marker +2 money
    taken = E.take_from_display(s, 0)
    assert taken == c0
    assert s.players[0].money == money_before + 2
    assert c0 not in s.display_marks

    # Marked card discarded from display returns to marker's hand
    idx = s.display.index(c1)
    E.discard_from_display(s, idx)
    assert c1 in s.players[0].hand
    assert c1 not in s.discard
    assert c1 not in s.display_marks


# ---- Aquariums, Split Housing, Relocation, 0-Space Animals ----------------------------------

def test_aquariums_side_i_water_icon_and_limit():
    s = _mw_game(seed=5)
    p0 = s.players[0]
    p0.money = 30
    p0.slots = ["animals", "cards", "association", "sponsors", "build"]
    assert "build" not in p0.upgraded
    _play_turn_action(s, "build")
    opts = G.legal_options(s)
    aq2 = [o for o in opts if o.key[:3] == ("build", "aquarium", 2)]
    aq5 = [o for o in opts if o.key[:3] == ("build", "aquarium", 5)]
    assert aq2 and aq5, "Both Small and Large Aquariums must be buildable on Build Side I"
    water_before = cards.icons(p0).get("water", 0)
    G.step(s, aq2[0])
    assert p0.zoo.count("aquarium") == 1
    assert cards.icons(p0).get("water", 0) == water_before + 1
    # Cannot build a second Small Aquarium (size 2), but CAN build Large Aquarium (size 5)
    assert not p0.zoo.legal_placements("aquarium", 2, build2=True)
    assert p0.zoo.legal_placements("aquarium", 5, build2=True)


def test_first_aquarium_relocation_and_zero_space_animal():
    s = _mw_game(seed=6)
    p0 = s.players[0]
    zoo = p0.zoo
    # Place an enclosure adjacent to water and house African Penguin (554, fits standard 3 or Aquarium 2)
    spots = zoo.legal_placements("enclosure", 3, build2=True)
    spot = next(fs for fs in spots if zoo.adjacent_terrain(fs, "water") >= 1 and zoo.adjacent_terrain(fs, "rock") >= 1)
    enc, _ = zoo.place("enclosure", 3, spot)
    enc.occupied = True
    p0.zoo_cards.append("554")
    p0.housing["554"] = (enc.id, 0)
    # Place first aquarium (size 5) -> relocation frame is pushed (resolve any placement bonus first)
    aq = _place_aquarium(s, 0, size=5)
    while s.stack[-1].kind != "move_animals":
        G.step(s, G.legal_options(s)[0])
    assert s.stack[-1].kind == "move_animals"
    move_opt = next(o for o in G.legal_options(s) if o.key[0] == "move" and o.key[1] == "554")
    G.step(s, move_opt)
    assert p0.housing["554"][0] == aq.id
    assert not enc.occupied and enc.kind == "enclosure"

    # 0-space Zooplankton (532) fits into Aquarium without consuming capacity (even when full)
    aq.used = aq.capacity
    assert AN.housings(p0, "532") == [(aq.id, 0)]


def test_split_housing_aquarium_and_underwater_tunnel():
    s = _mw_game(seed=7)
    p0 = s.players[0]
    aq = _place_aquarium(s, 0, size=2)
    # Build 279 Underwater Tunnel on water
    spec = cards.card("279")["building"]
    spots = p0.zoo.legal_placements("unique", spec["size"], build2=True,
                                    shape=[tuple(pt) for pt in spec["shape"]],
                                    on_water=True, adjacent=False)
    assert spots
    tunnel = E.place_building(s, 0, "unique", spec["size"], spots[0], name="279")
    assert tunnel.capacity == 2
    # Coastal Manta Ray (543) needs Aquarium size 4 -> split across Small Aquarium (2) + Underwater Tunnel (2)
    housings = AN.housings(p0, "543")
    assert (((aq.id, 2), (tunnel.id, 2)), 4) in housings


# ---- Reef Dweller Ripple --------------------------------------------------------------------

def test_reef_dweller_ripple():
    s = _mw_game(seed=8)
    p0 = s.players[0]
    _place_aquarium(s, 0, size=5)
    p0.money = 50
    p0.slots = ["cards", "build", "association", "sponsors", "animals"]
    p0.hand = ["530", "534"]  # 530 Orange Clownfish (reef APPEAL 2), 534 Octopus (reef REEF_MONEY 3)
    appeal0 = p0.appeal
    money0 = p0.money
    _play_turn_action(s, "animals")
    # Play 530 first -> triggers 530 reef (+2 appeal)
    opt530 = next(o for o in G.legal_options(s) if o.key[0] == "play" and o.key[1] == "530")
    G.step(s, opt530)
    assert p0.appeal == appeal0 + cards.card("530")["appeal"] + 2
    # Play 534 second -> triggers BOTH 530 (+2 appeal) and 534 (+3 money)
    appeal1 = p0.appeal
    money1 = p0.money
    opt534 = next(o for o in G.legal_options(s) if o.key[0] == "play" and o.key[1] == "534")
    G.step(s, opt534)
    # Resolve any optional venomous/inventive frames passively
    while not s.over and s.stack[-1].kind != "turn":
        G.step(s, G.legal_options(s)[0])
    assert p0.appeal >= appeal1 + cards.card("534")["appeal"] + 2
    assert p0.money == money1 - cards.card("534")["cost"] + 3


# ---- Search Universities, Rep-15 & MW Bonus Tiles ------------------------------------------

def test_search_universities_rep15_and_gray_bonus_tiles():
    s = _mw_game(seed=9)
    p0 = s.players[0]
    assert "search_uni" in s.universities_available
    assert len(s.special_universities_available) == 6
    # Take a special search university via gain_university
    E.gain(s, 0, "university", 1)
    assert s.stack[-1].kind == "gain_university"
    pick_bird = next(o for o in G.legal_options(s) if o.key == ("university", "uni_bird"))
    G.step(s, pick_bird)
    # Search uni counts as 1 science + 1 bird icon
    ic = cards.icons(p0)
    assert ic.get("science", 0) >= 1 and ic.get("bird", 0) >= 1
    assert "search_uni" not in s.universities_available
    # Break replenishes search_uni
    s.break_pos = T.BREAK_TRACK[s.n] - 1
    p0.slots = ["animals", "cards", "build", "association", "sponsors"]
    _play_turn_action(s, "sponsors")
    G.step(s, next(o for o in G.legal_options(s) if o.key[0] == "break"))
    while not s.over and s.stack[-1].kind != "turn":
        G.step(s, G.legal_options(s)[0])
    assert "search_uni" in s.universities_available

    # Reputation 15 milestone awards the face-up bonus tile on 14 -> 15; second player gets uncovered xtoken;
    # gaining reputation while already at 15 grants +1 appeal.
    p0.upgraded.add("cards")
    p0.reputation = 14
    s.bonus_tiles["rep15"] = ["money10"]
    m0 = p0.money
    E.gain(s, 0, "reputation", 1)
    assert p0.reputation == 15
    assert s.bonus_tiles["rep15"] == []
    assert p0.money == m0 + 10
    ap0 = p0.appeal
    E.gain(s, 0, "reputation", 1)
    assert p0.appeal == ap0 + 1
    p1 = s.players[1]
    p1.upgraded.add("cards")
    p1.reputation = 14
    x1 = p1.xtokens
    E.gain(s, 1, "reputation", 1)
    assert p1.reputation == 15 and p1.xtokens == min(T.MAX_XTOKENS, x1 + 1)

    # Gray bonus tiles: overtime & sponsor_money_saved via EXTRA_OPTIONS
    cur = s.players[s.current]
    cur.saved_bonuses.extend(["overtime", "sponsor_money_saved"])
    cur.workers_out["reputation"] = 1
    cur.hand.append("220")
    cur.money = 20
    extras = G.legal_options(s, extras=True)
    assert any(o.key == ("use_overtime", "reputation") for o in extras)
    assert any(o.key == ("use_sponsor_tile", "220") for o in extras)
    G.step(s, next(o for o in extras if o.key == ("use_overtime", "reputation")))
    assert "reputation" not in cur.workers_out
    assert "overtime" not in cur.saved_bonuses


# ---- Marine Worlds Animal Abilities ---------------------------------------------------------

def test_mw_animal_abilities():
    # SEA_ANIMAL_MAGNET (532): takes all seaAnimal cards from display into hand
    s = _mw_game(seed=10)
    s.display[0] = "529"
    abilities.resolve(s, 0, "532")
    assert "529" in s.players[0].hand

    # MONKEY_GANG (558): searches deck for primate into hand
    s = _mw_game(seed=11)
    s.deck.append("559")  # primate on top
    abilities.resolve(s, 0, "558")
    assert "559" in s.players[0].hand

    # MARKETING (551): pushes paid_sponsor frame
    s = _mw_game(seed=12)
    s.players[0].hand = ["205"]
    s.players[0].money = 20
    abilities.resolve(s, 0, "551")
    assert s.stack[-1].kind == "paid_sponsor"
    G.step(s, G.legal_options(s)[0])

    # ADAPT (553): draws extra final scoring card and pushes discard_final
    s = _mw_game(seed=13)
    fc_before = len(s.players[0].final_cards)
    abilities.resolve(s, 0, "553")
    assert s.stack[-1].kind == "discard_final"
    assert len(s.players[0].final_cards) == fc_before + 1
    G.step(s, G.legal_options(s)[0])
    assert len(s.players[0].final_cards) == fc_before

    # TRADE (531): swap 1 X-token <-> 5 money (reef dweller ability -> card must be in zoo_cards)
    s = _mw_game(seed=14)
    s.players[0].zoo_cards.append("531")
    s.players[0].xtokens = 2
    m0 = s.players[0].money
    abilities.resolve(s, 0, "531")
    assert s.stack[-1].kind == "ab_trade"
    G.step(s, next(o for o in G.legal_options(s) if o.key == ("x_to_money",)))
    assert s.players[0].money == m0 + 5 and s.players[0].xtokens == 1

    # GLIDE (550): discard hand cards with seaAnimal icons -> gain reward
    s = _mw_game(seed=15)
    s.players[0].hand = ["529"]  # seaAnimal
    abilities.resolve(s, 0, "550")
    assert s.stack[-1].kind == "ab_glide_discard"
    G.step(s, next(o for o in G.legal_options(s) if o.key == ("discard", "529")))
    assert s.stack[-1].kind == "ab_glide_reward"
    ap0 = s.players[0].appeal
    G.step(s, next(o for o in G.legal_options(s) if o.key == ("appeal",)))
    assert s.players[0].appeal == ap0 + 2

    # CUT_DOWN (545): remove empty enclosure for 2*size money refund
    s = _mw_game(seed=16)
    enc, _ = s.players[0].zoo.place("enclosure", 2, s.players[0].zoo.legal_placements("enclosure", 2)[0])
    m0 = s.players[0].money
    abilities.resolve(s, 0, "545")
    assert s.stack[-1].kind == "ab_cut_down"
    G.step(s, next(o for o in G.legal_options(s) if o.key == ("cut", enc.id)))
    assert enc.kind == "removed" and s.players[0].money == m0 + 4

    # SHARK_ATTACK (546): discard display animal in range -> +appeal//2
    s = _mw_game(seed=17)
    s.players[0].reputation = 6
    s.display[0] = "543"  # Coastal Manta Ray (appeal > 0)
    ap0 = s.players[0].appeal
    abilities.resolve(s, 0, "546")
    assert s.stack[-1].kind == "ab_shark"
    G.step(s, next(o for o in G.legal_options(s) if o.key == ("shark", 0)))
    assert s.players[0].appeal == ap0 + cards.card("543")["appeal"] // 2

    # SYMBIOSIS (547): copy non-reef ability from another seaAnimal in zoo
    s = _mw_game(seed=18)
    s.players[0].zoo_cards.append("532")  # Zooplankton has SEA_ANIMAL_MAGNET
    s.display[0] = "529"
    abilities.resolve(s, 0, "547")
    assert s.stack[-1].kind == "ab_symbiosis"
    G.step(s, next(o for o in G.legal_options(s) if o.key[0] == "copy" and o.key[2] == "SEA_ANIMAL_MAGNET"))
    assert "529" in s.players[0].hand

    # EXTRA_SHIFT (542): returns 1 placed association worker (reef dweller -> card in zoo_cards)
    s = _mw_game(seed=19)
    s.players[0].zoo_cards.append("542")
    s.players[0].workers_out["reputation"] = 1
    abilities.resolve(s, 0, "542")
    assert s.stack[-1].kind == "ab_extra_shift"
    G.step(s, next(o for o in G.legal_options(s) if o.key == ("return_worker", "reputation")))
    assert "reputation" not in s.players[0].workers_out


# ---- Marine Worlds Sponsors 265-280 ---------------------------------------------------------

def test_mw_sponsors_key_effects():
    # 265 Franchise Business: income scales with ALL opponents' kiosks (3p)
    s = _mw_game(n_players=3, seed=20)
    for q in (1, 2):
        sp = s.players[q].zoo.legal_placements("kiosk", 1)[0]
        s.players[q].zoo.place("kiosk", 1, sp)
    s.players[0].zoo_cards.append("265")
    m0 = s.players[0].money
    E.INCOME["265"](s, 0)
    assert s.players[0].money == m0 + 2

    # 269 Conference on Australia: expands enclosure on australia icon
    s = _mw_game(seed=21)
    p0 = s.players[0]
    p0.zoo_cards.append("269")
    sp = p0.zoo.legal_placements("enclosure", 2)[0]
    enc, _ = p0.zoo.place("enclosure", 2, sp)
    E.ICON_TRIGGERS["269"](s, 0, 0, {"australia": 1}, {"australia"})
    assert s.stack[-1].kind == "conf_aus_269"
    exp_opt = next(o for o in G.legal_options(s) if o.key[0] == "expand")
    G.step(s, exp_opt)
    assert enc.size == 3

    # 273 Publications: donation discount
    s = _mw_game(seed=22)
    p0 = s.players[0]
    base_cost = ASSOC._donation_cost_for(s, 0)
    p0.zoo_cards.append("273")
    assert ASSOC._donation_cost_for(s, 0) == max(1, base_cost - 2)

    # 274 Mascot Statue: ENDGAME_LAST grants +2 appeal per opponent with higher appeal (3p)
    s = _mw_game(n_players=3, seed=23)
    s.players[0].zoo_cards.append("274")
    s.players[0].appeal = 20
    s.players[1].appeal = 30
    s.players[2].appeal = 35
    E.ENDGAME_LAST["274"](s, 0, [pl.appeal for pl in s.players])
    assert s.players[0].appeal == 24

    # 275 Horse Whisperer: take pet from discard
    s = _mw_game(seed=24)
    s.discard.append("557")  # Vietnamese Pot-Bellied Pig (pet)
    E.IMMEDIATE["275"](s, 0)
    assert s.stack[-1].kind == "hw_discard_pick"
    G.step(s, next(o for o in G.legal_options(s) if o.key == ("take", "557")))
    assert "557" in s.players[0].hand

    # 276 Landscape Gardener: pavilion triggers xtoken once per turn
    s = _mw_game(seed=25)
    s.players[0].zoo_cards.append("276")
    x0 = s.players[0].xtokens
    for _ in range(2):
        sp = s.players[0].zoo.legal_placements("pavilion", 1)[0]
        E.place_building(s, 0, "pavilion", 1, sp)
    assert s.players[0].xtokens == x0 + 1

    # 278 Amazon House: printed stats 1 rep, 2 CP, 4 appeal, 6-hex building
    c278 = cards.card("278")
    assert c278["reputation"] == 1 and c278["conservation"] == 2 and c278["appeal"] == 4
    assert c278["building"]["size"] == 6

    # 279 Underwater Tunnel endgame: +3 appeal adjacent to 1 aquarium, +5 for 2
    s = _mw_game(seed=26)
    p0 = s.players[0]
    spec = cards.card("279")["building"]
    spots = p0.zoo.legal_placements("unique", spec["size"], build2=True,
                                    shape=[tuple(pt) for pt in spec["shape"]],
                                    on_water=True, adjacent=False)
    tunnel = E.place_building(s, 0, "unique", spec["size"], spots[0], name="279")
    # Place an aquarium touching the tunnel
    aq_spots = [fs for fs in p0.zoo.legal_placements("aquarium", 2, build2=True)
                if any(n in tunnel.cells for c in fs for n in E.neighbors(c))] if hasattr(E, "neighbors") else []
    from arknova.hexmap import neighbors
    aq_spots = [fs for fs in p0.zoo.legal_placements("aquarium", 2, build2=True)
                if any(n in tunnel.cells for c in fs for n in neighbors(c))]
    if aq_spots:
        E.place_building(s, 0, "aquarium", 2, aq_spots[0])
        ap0 = p0.appeal
        E.ENDGAME["279"](s, 0)
        assert p0.appeal == ap0 + 3

    # 280 Reconstruction: suppresses placement bonus and allows repositioning
    s = _mw_game(seed=27)
    p0 = s.players[0]
    p0.zoo_cards.append("280")
    sp = p0.zoo.legal_placements("enclosure", 1)[0]
    p0.zoo.place("enclosure", 1, sp)
    E.IMMEDIATE["280"](s, 0)
    assert s.stack[-1].kind == "recon_280"


# ---- Projects 133-139 & Endgame 001-017 -----------------------------------------------------

def test_management_plan_projects_and_sea_animals_project():
    assert cards.card("133")["category"] == "base"
    assert cards.card("133")["icon"] == "seaAnimal"
    for cid in ("134", "135", "136", "137", "138", "139"):
        c = cards.card(cid)
        assert c["category"] == "management"
        assert len(c["slots"]) == 3

    s = _mw_game(seed=28)
    p0 = s.players[0]
    p0.hand = ["134"]  # Predator Management Plan
    p0.zoo_cards.extend(["401", "402"])  # ensure predator icons via real cards if needed
    # Use actual predator cards
    preds = [cid for cid, c in cards.all_cards(False).items()
             if c["type"] == "animal" and "predator" in c.get("tags", [])][:2]
    p0.zoo_cards = list(preds)
    p0.slots = ["animals", "cards", "build", "sponsors", "association"]
    _play_turn_action(s, "association")
    play_proj = [o for o in G.legal_options(s) if o.key[0] == "play_project" and o.key[1] == "134"]
    assert play_proj, "Should be able to play and support Predator Management Plan (134)"
    cp0 = p0.conservation
    G.step(s, play_proj[0])
    while not s.over and s.stack[-1].kind != "turn":
        G.step(s, G.legal_options(s)[0])
    assert p0.conservation >= cp0 + 2
    assert "134" in s.projects


def test_endgame_012_to_017_and_revised_thresholds():
    # Revised thresholds differ when marine_worlds=True vs False (e.g. 001 Large Animal Zoo)
    assert final_scoring.threshold_points("001", 4, marine_worlds=False) != final_scoring.threshold_points("001", 4, marine_worlds=True) or \
        any(final_scoring.threshold_points(cid, v, False) != final_scoring.threshold_points(cid, v, True)
            for cid in ("001", "003", "005", "008", "010", "011") for v in range(1, 15))

    # All 6 new endgame cards 012..017 score cleanly without error
    s = _mw_game(seed=29)
    p0 = s.players[0]
    _place_aquarium(s, 0, size=2)
    p0.partner_zoos.extend(["africa", "europe"])
    p0.universities.append("uni_bird")
    for cid in ("012", "013", "014", "015", "016", "017"):
        assert cid in E.ENDGAME
        cp0 = p0.conservation
        E.ENDGAME[cid](s, 0)
        assert p0.conservation >= cp0
