"""Unit tests for the Marine Worlds action-card draft and all 20 asymmetric action variants
(Level I & Level II across Animals, Build, Cards, Association, and Sponsors)."""
from arknova import cards, effects as E, engine as G, tables as T


def _mw_variant_game(variants, upgraded=(), n_players=2, seed=42):
    av = {0: dict(variants)}
    s = G.new_game(n_players, seed=seed, marine_worlds=True, action_variants=av, draft_actions=False)
    while not s.over and s.stack[-1].kind != "turn":
        G.step(s, G.legal_options(s)[0])
    p0 = s.players[0]
    p0.money = 40
    p0.reputation = 8
    p0.xtokens = 3
    for a in upgraded:
        p0.upgraded.add(a)
    return s


def _set_slot(state, action, strength):
    p0 = state.players[0]
    others = [a for a in p0.slots if a != action]
    others.insert(strength - 1, action)
    p0.slots = others


def _act(state, action, x=0):
    opt = next(o for o in G.legal_options(state) if o.key == ("act", action, x))
    G.step(state, opt)


# ---- Action Variant Draft -------------------------------------------------------------------

def test_setup_action_draft_2p_3p_4p():
    for n in (2, 3, 4):
        s = G.new_game(n, seed=10 + n, marine_worlds=True, draft_actions=True)
        assert s.stack[-1].kind == "setup_action_draft"
        while not s.over and s.stack[-1].kind == "setup_action_draft":
            G.step(s, G.legal_options(s)[0])
        for pl in s.players:
            assert 1 <= len(pl.action_variants) <= 2
            for act, v in pl.action_variants.items():
                assert act in T.ACTIONS and 1 <= v <= 4


# ---- Animals Variants 1-4 -------------------------------------------------------------------

def test_animals_variants_1_to_4():
    # Helper: pick a plain animal with no requirements or terrain needs
    plain_animal = next(cid for cid, c in cards.all_cards(False).items()
                        if c["type"] == "animal" and not c.get("requirements")
                        and c["enclosure"].get("standard_size")
                        and not c["enclosure"].get("rock") and not c["enclosure"].get("water")
                        and not c.get("abilities"))
    sz = cards.card(plain_animal)["enclosure"]["standard_size"]

    # Animals v1 (Ignore Animals): ignore 1 play condition when playing 1 animal on a 2-animal strength
    s = _mw_variant_game({"animals": 1}, upgraded=("animals",))
    p0 = s.players[0]
    _set_slot(s, "animals", 5)
    p0.zoo.place("aquarium", 5, p0.zoo.legal_placements("aquarium", 5, build2=True)[0])
    p0.hand = ["538"]  # Devil Firefish requires 1 science; p0 has 0 science
    _act(s, "animals")
    assert any(o.key[0] == "play" and o.key[1] == "538" for o in G.legal_options(s))

    # Animals v2 (Hunter Animals): if no Animal cards remain in hand after action -> Hunter 4 (I) / 6 (II)
    s = _mw_variant_game({"animals": 2}, upgraded=("animals",))
    p0 = s.players[0]
    _set_slot(s, "animals", 2)
    p0.zoo.place("enclosure", sz, p0.zoo.legal_placements("enclosure", sz, build2=True)[0])
    p0.hand = [plain_animal]
    s.deck.append(plain_animal)  # ensure an animal is in top 6 for Hunter 6
    _act(s, "animals")
    G.step(s, next(o for o in G.legal_options(s) if o.key[0] == "play" and o.key[1] == plain_animal))
    assert s.stack[-1].kind == "ab_hunter"
    assert len(s.stack[-1].data["cards"]) == 6

    # Animals v3 (Discount Animals): Side I gives -2 cost on first animal; Side II offers pay 2 -> +1 appeal
    s = _mw_variant_game({"animals": 3})
    p0 = s.players[0]
    _set_slot(s, "animals", 2)
    p0.zoo.place("enclosure", sz, p0.zoo.legal_placements("enclosure", sz, build2=True)[0])
    p0.hand = [plain_animal]
    m0 = p0.money
    _act(s, "animals")
    G.step(s, next(o for o in G.legal_options(s) if o.key[0] == "play" and o.key[1] == plain_animal))
    assert p0.money == m0 - max(0, cards.card(plain_animal)["cost"] - 2)

    s2 = _mw_variant_game({"animals": 3}, upgraded=("animals",))
    p0 = s2.players[0]
    _set_slot(s2, "animals", 2)
    p0.zoo.place("enclosure", sz, p0.zoo.legal_placements("enclosure", sz, build2=True)[0])
    p0.hand = [plain_animal]
    ap0 = p0.appeal
    _act(s2, "animals")
    G.step(s2, next(o for o in G.legal_options(s2) if o.key[0] == "play" and o.key[1] == plain_animal))
    assert s2.stack[-1].kind == "animals_v3_appeal"
    G.step(s2, next(o for o in G.legal_options(s2) if o.key == ("pay_appeal",)))
    assert p0.appeal == ap0 + cards.card(plain_animal)["appeal"] + 1

    # Animals v4 (Mark Animals): Side II grants +1 rep for playing marked display animal, then pushes ab_mark
    s = _mw_variant_game({"animals": 4}, upgraded=("animals",))
    p0 = s.players[0]
    _set_slot(s, "animals", 2)
    p0.zoo.place("enclosure", sz, p0.zoo.legal_placements("enclosure", sz, build2=True)[0])
    s.display[0] = plain_animal
    s.display_marks[plain_animal] = 0
    rep0 = p0.reputation
    _act(s, "animals")
    G.step(s, next(o for o in G.legal_options(s) if o.key[0] == "play_display" and o.key[1] == 0))
    assert p0.reputation == rep0 + 1
    assert any(f.kind == "ab_mark" for f in s.stack)


# ---- Build Variants 1-4 ---------------------------------------------------------------------

def test_build_variants_1_to_4():
    # Build v1: extra Pavilion (3 money Side I, 2 money Side II)
    for upg, expected_cost in (((), 3), (("build",), 2)):
        s = _mw_variant_game({"build": 1}, upgraded=upg)
        _set_slot(s, "build", 2)
        _act(s, "build")
        ex = [o for o in G.legal_options(s) if o.key[0] == "extra_build" and o.key[1] == "pavilion"]
        assert ex
        m0 = s.players[0].money
        G.step(s, ex[0])
        assert s.players[0].money == m0 - expected_cost

    # Build v2: extra Kiosk (3 money Side I, 2 money Side II)
    for upg, expected_cost in (((), 3), (("build",), 2)):
        s = _mw_variant_game({"build": 2}, upgraded=upg)
        _set_slot(s, "build", 2)
        _act(s, "build")
        ex = [o for o in G.legal_options(s) if o.key[0] == "extra_build" and o.key[1] == "kiosk"]
        assert ex
        m0 = s.players[0].money
        G.step(s, ex[0])
        assert s.players[0].money == m0 - expected_cost

    # Build v3: +1 budget (strength 1 can build size 2; II allows duplicate enclosures)
    s = _mw_variant_game({"build": 3}, upgraded=("build",))
    _set_slot(s, "build", 3)  # budget = 4 -> two size-2 enclosures!
    _act(s, "build")
    b2 = [o for o in G.legal_options(s) if o.key[:3] == ("build", "enclosure", 2)]
    assert b2
    G.step(s, b2[0])
    assert any(o.key[:3] == ("build", "enclosure", 2) for o in G.legal_options(s))

    # Build v4: terrain build over 1 rock/water cell (+2 cost Side I; +2 money gain Side II)
    s = _mw_variant_game({"build": 4}, upgraded=("build",))
    _set_slot(s, "build", 3)
    _act(s, "build")
    tb = [o for o in G.legal_options(s) if o.key[0] == "terrain_build"]
    assert tb
    G.step(s, tb[0])


# ---- Cards Variants 1-4 ---------------------------------------------------------------------

def test_cards_variants_1_to_4():
    for v in (1, 2, 3, 4):
        for upg in ((), ("cards",)):
            s = _mw_variant_game({"cards": v}, upgraded=upg, seed=100 + v)
            _set_slot(s, "cards", 5)
            _act(s, "cards")
            opts = G.legal_options(s)
            assert opts, f"Cards variant {v} upgraded={bool(upg)} must offer options"
            # Step cleanly through the whole action
            steps = 0
            while not s.over and s.stack[-1].kind != "turn" and steps < 20:
                G.step(s, G.legal_options(s)[0])
                steps += 1
            assert steps < 20


# ---- Association Variants 1-4 ---------------------------------------------------------------

def test_association_variants_1_to_4():
    # Assoc v1: donation available on Side I / discounted or flexible tasks
    # Assoc v2: partner zoo / university bonuses
    # Assoc v3: donation cost reduced on Side II
    # Assoc v4: break/reputation/worker perks
    for v in (1, 2, 3, 4):
        for upg in ((), ("association",)):
            s = _mw_variant_game({"association": v}, upgraded=upg, seed=200 + v)
            _set_slot(s, "association", 5)
            _act(s, "association")
            opts = G.legal_options(s)
            assert opts, f"Association variant {v} upgraded={bool(upg)} must offer options"
            G.step(s, opts[0])
            while not s.over and s.stack[-1].kind != "turn":
                G.step(s, G.legal_options(s)[0])


# ---- Sponsors Variants 1-4 ------------------------------------------------------------------

def test_sponsors_variants_1_to_4():
    for v in (1, 2, 3, 4):
        for upg in ((), ("sponsors",)):
            s = _mw_variant_game({"sponsors": v}, upgraded=upg, seed=300 + v)
            _set_slot(s, "sponsors", 5)
            s.players[0].hand.append("205")  # simple sponsor with no requirements
            _act(s, "sponsors")
            opts = G.legal_options(s)
            assert opts, f"Sponsors variant {v} upgraded={bool(upg)} must offer options"
            # Verify break/money option works on every variant
            brk = [o for o in opts if o.key[0] == "break"]
            assert brk
            G.step(s, brk[0])
            while not s.over and s.stack[-1].kind != "turn":
                G.step(s, G.legal_options(s)[0])
