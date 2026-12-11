"""Version 4 multi-player (2-4 players) + Marine Worlds observation encoder.

Fixed-width encoding across 2, 3, and 4 players using 3 turn-relative opponent slots
`(p + 1) % n`, `(p + 2) % n`, `(p + 3) % n` (padded with zeros and an `is_present` flag when `n < 4`).
Nothing hidden from the deciding player is read when `privileged=False` (not opponent hands,
not opponent final scoring cards, not deck order).
"""
import copy
import random
import re

import numpy as np

from .. import cards, engine as G, state as S, tables as T
from ..hexmap import MAP0
from .encode import (
    BOARD_FEATURES,
    CELL_INDEX,
    CELLS,
    DISPLAY_FRAMES,
    DISPLAY_VERBS,
    EFFECT_WORDS,
    FRAME_FLAGS,
    FRAME_NUMBERS,
    LAST_ACTIONS,
    MAP_NAMES,
    N_CELLS,
    NONE,
    OPTION_ARGS,
    OPTION_CARDS,
    OPTION_NUMBERS,
    PRIV_KEYS,
    SET_EXTRA,
    STATE_KEYS,
    OPTION_KEYS,
    TIMINGS,
    TOKEN_KINDS,
    UNKNOWN,
    board,
)

VERSION = 4
MAX_OPPONENTS = 3

CARD_IDS = sorted(cards.all_cards(marine_worlds=True))
CARD_INDEX = {c: i + 1 for i, c in enumerate(CARD_IDS)}  # 0 = no card
N_CARDS = len(CARD_IDS) + 1

ICONS = [
    "africa", "americas", "asia", "australia", "europe",
    "bear", "bird", "herbivore", "pet", "predator", "primate", "reptile", "seaAnimal",
    "rock", "science", "water",
]
CARD_TYPES = ["animal", "sponsor", "project", "endgame"]
BUILDING_KINDS = ["enclosure", "kiosk", "pavilion", "petting_zoo", "reptile_house", "aviary", "aquarium"]  # + "other"
CELL_FEATURES = len(BUILDING_KINDS) + 3  # kinds, other, size, occupied

_OPTION_WORDS = """act adapt africa americas animals aquarium asia association australia aviary boost break build
cancel_recon card cards cards3 clever cut deck discard discard_display discard_final discard_hand display donate done
draft enclosure enclosure3 engineer europe expand expedition extra_build glide hand keep kind kiosk large mark money
money10 move multiplier no overtime partner_zoo pavilion petting_zoo pick pick_recon place place_recon play
play_display play_project play_project_display play_release play_release_display release repeat reptile_house
reputation reputation2 science2 science_rep scuba search_uni sell shark shift skip slot small snap sponsor
sponsor_tile sponsors support swap symbio take take_small terrain_build tile token trade tuck university upgrade
use_overtime use_sponsor_tile wild worker xtoken xtoken3 yes""".split()
WORDS = ["<none>", "<unknown>"] + _OPTION_WORDS + sorted(k for k in S.CHOICES if k not in _OPTION_WORDS)
WORD_INDEX = {w: i for i, w in enumerate(WORDS)}
N_WORDS = len(WORDS)

SETS = [
    ("hand", 24),
    ("zoo", 48),
    ("opp1_zoo", 48),
    ("opp2_zoo", 48),
    ("opp3_zoo", 48),
    ("display", 6),
    ("projects", 12),
    ("final", 2),
    ("opp1_known_hand", 24),
    ("opp2_known_hand", 24),
    ("opp3_known_hand", 24),
]
SET_SLICES, _at = {}, 0
for _name, _size in SETS:
    SET_SLICES[_name] = slice(_at, _at + _size)
    _at += _size
N_SET_SLOTS = _at

PRIV_SETS = [
    ("opp1_hand", 24),
    ("opp2_hand", 24),
    ("opp3_hand", 24),
    ("opp1_final", 2),
    ("opp2_final", 2),
    ("opp3_final", 2),
    ("deck_next", 12),
]
PRIV_SLICES, _p = {}, 0
for _name, _size in PRIV_SETS:
    PRIV_SLICES[_name] = slice(_p, _p + _size)
    _p += _size
N_PRIV_SLOTS = _p
PRIV_SCALARS = len(CARD_TYPES) + len(ICONS) + 1

LOOKAHEAD_FEATURES = 11  # my 7 deltas + 3 opponents' vp deltas + same_player

REQUIREMENTS = [
    "science", "Partner Zoo", "animalsII", "sponsorsII", "appeal", "reputation", "kiosk", "university",
    "primate", "reptile", "bird", "predator", "herbivore", "bear", "seaAnimal", "pet",
    "africa", "americas", "asia", "australia", "europe", "water", "rock",
]
_ALL_MW = cards.all_cards(marine_worlds=True)
ABILITIES = sorted({
    a["keyword"]
    for c in _ALL_MW.values()
    for a in (c.get("abilities") or []) + (c.get("reef_dweller_abilities") or [])
})
SPECIAL_ENCLOSURES = ["Reptile House", "Aviary", "Petting Zoo", "Aquarium"]
PROJECT_CATEGORIES = ["base", "release", "breed", "normal", "management"]
PROJECT_ICONS = sorted({c.get("icon") for c in _ALL_MW.values() if c["type"] == "project"} - {None})
BONUS_TILE_NAMES = list(T.ALL_BONUS_TILES)

_CARD_SUMMARY = None
_PLAYER_WIDTH = None
_SHUFFLE = random.Random(0)


def card_features():
    """[N_CARDS, F] printed features of every base + Marine Worlds card; row 0 (no card) is zero."""
    rows = []
    for card_id in CARD_IDS:
        c = cards.card(card_id)
        row = [c["type"] == t for t in CARD_TYPES]
        for key, scale in (("cost", 30), ("size", 5), ("appeal", 10), ("conservation", 3), ("reputation", 3),
                           ("level", 8), ("min_reputation", 15), ("max_appeal", 50)):
            value = c.get(key)
            row.append(value / scale if isinstance(value, (int, float)) else 0)
        icons = cards.icons_of(card_id)
        row += [icons.get(icon, 0) for icon in ICONS]
        enclosure = c.get("enclosure") or {}
        row += [(enclosure.get("rock") or 0) / 2, (enclosure.get("water") or 0) / 2]
        special = {e.get("type"): e.get("size", 0) for e in enclosure.get("special") or [] if isinstance(e, dict)}
        row += [(special[k] + 1) / 5 if k in special else 0 for k in SPECIAL_ENCLOSURES]
        requirements = c.get("requirements") or []
        row += [requirements.count(r) / 2 for r in REQUIREMENTS]
        all_ab = (c.get("abilities") or []) + (c.get("reef_dweller_abilities") or [])
        abilities = {a["keyword"]: a.get("value") for a in all_ab}
        row += [(abilities[k] / 4 if isinstance(abilities[k], (int, float)) and abilities[k] else 1)
                if k in abilities else 0 for k in ABILITIES]
        row += [bool(c.get("wave")), bool(c.get("reef_dweller_abilities"))]
        effects = c.get("effects") or []
        row += [sum(e["timing"] == t for e in effects) for t in TIMINGS]
        words = [w for e in effects for w in re.findall(r"\{([A-Za-z]+)", e["text"])]
        row += [words.count(w) / 2 for w in EFFECT_WORDS]
        building = c.get("building") or {}
        row += [bool(building), (building.get("size") or 0) / 5, bool(c.get("human"))]
        row += [c.get("category") == k for k in PROJECT_CATEGORIES]
        row += [c.get("icon") == k for k in PROJECT_ICONS]
        slots = sorted(c.get("slots") or [], key=lambda slot: slot["position"])[:3]
        slots += [None] * (3 - len(slots))
        for slot in slots:
            row.append(((slot.get("required") or 0) / 5) if slot else 0)
            row.append(sum(r["amount"] for r in slot["rewards"]) / 5 if slot else 0)
        scoring = c.get("scoring") or []
        row += [max((t.get("threshold") or 0 for t in scoring), default=0) / 10, len(scoring) / 4]
        rows.append(row)
    table = np.zeros((N_CARDS, len(rows[0])), dtype=np.float32)
    table[1:] = np.asarray(rows, dtype=np.float32)
    return table


def _card_summary():
    global _CARD_SUMMARY
    if _CARD_SUMMARY is None:
        table = np.zeros((N_CARDS, len(CARD_TYPES) + len(ICONS)), dtype=np.float32)
        for card_id, i in CARD_INDEX.items():
            icons = cards.icons_of(card_id)
            table[i] = [cards.card(card_id)["type"] == t for t in CARD_TYPES] + [icons.get(k, 0) for k in ICONS]
        _CARD_SUMMARY = table
    return _CARD_SUMMARY


def _clone(state):
    clone = getattr(S, "clone", None)
    return clone(state) if clone else copy.deepcopy(state)


def _opponents(state, p):
    """Turn-relative opponents [(p+1)%n, ...], length state.n - 1."""
    return [state.players[(p + off) % state.n] for off in range(1, state.n)]


def _player_features(player, out):
    out += [
        player.money / 50, player.appeal / 100, player.conservation / 40, player.reputation / 15,
        player.xtokens / 5, player.workers / 4, player.active_workers / 4, len(player.hand) / 10,
        player.projects_supported / 7, player.victory_points / 100,
        player.extra_hand_limit / 4, player.donations_made / 5,
        "overtime" in player.saved_bonuses, "sponsor_money_saved" in player.saved_bonuses,
    ]
    for action in T.ACTIONS:
        tokens = player.action_tokens.get(action, ())
        out += [action in player.upgraded, player.strength(action) / 5]
        out += [tokens.count(kind) for kind in TOKEN_KINDS]
        v = player.action_variants.get(action, 0)
        out += [v == k for k in range(5)]
    out += [c in player.partner_zoos for c in T.CONTINENTS]
    out += [u in player.universities for u in T.UNIVERSITIES]
    out += [u in player.universities for u in T.SPECIAL_UNIVERSITIES]
    out += player.tokens
    icons = cards.icons(player)
    out += [icons.get(icon, 0) / 5 for icon in ICONS]
    kinds = [0] * (len(BUILDING_KINDS) + 1)
    empty = [0] * 5
    for b in player.zoo.buildings:
        if b.kind == "removed":
            continue
        kinds[BUILDING_KINDS.index(b.kind) if b.kind in BUILDING_KINDS else -1] += 1
        if b.kind == "enclosure" and not b.occupied:
            empty[min(b.size, 5) - 1] += 1
    out += [k / 5 for k in kinds] + empty
    out.append(len(player.zoo.cell_owner) / N_CELLS)


def _player_feature_width():
    global _PLAYER_WIDTH
    if _PLAYER_WIDTH is None:
        tmp = []
        _player_features(G.new_game(2, seed=0, marine_worlds=True).players[0], tmp)
        _PLAYER_WIDTH = len(tmp)
    return _PLAYER_WIDTH


def _map_features(zoo, out):
    for b in zoo.buildings:
        if b.kind == "removed":
            continue
        kind = BUILDING_KINDS.index(b.kind) if b.kind in BUILDING_KINDS else len(BUILDING_KINDS)
        for cell in b.cells:
            row = out[CELL_INDEX[cell]]
            row[kind] = 1
            row[-2] = b.size
            row[-1] = b.occupied or b.used > 0


def _fill(sets, name, ids):
    span = SET_SLICES[name]
    ids = [CARD_INDEX[c] for c in ids if c is not None and c in CARD_INDEX][:span.stop - span.start]
    sets[span.start:span.start + len(ids)] = ids


def _set_extras(state, me, opps):
    out = np.zeros((N_SET_SLOTS, SET_EXTRA), dtype=np.float32)
    at = SET_SLICES["hand"].start
    for card_id in me.hand[:SET_SLICES["hand"].stop - at]:
        c = cards.card(card_id)
        out[at] = [cards.unmet_requirements(me, card_id) == 0, (c.get("cost") or 0) <= me.money, 0, 0]
        at += 1
    zoo_pairs = [("zoo", me)] + [(f"opp{i + 1}_zoo", opp) for i, opp in enumerate(opps)]
    for name, player in zoo_pairs:
        at = SET_SLICES[name].start
        for card_id in player.zoo_cards[:SET_SLICES[name].stop - at]:
            tokens = player.card_tokens.get(card_id, 0)
            out[at, 0] = (tokens if isinstance(tokens, int) else 1) / 5
            at += 1
    at = SET_SLICES["display"].start
    reachable = T.reputation_folders(me.reputation)
    for folder, card_id in enumerate(state.display[:6]):
        if card_id is not None:
            marker = state.display_marks.get(card_id)
            out[at] = [(folder + 1) / 6, folder < reachable, marker == me.idx,
                       marker is not None and marker != me.idx]
            at += 1
    at = SET_SLICES["projects"].start
    for card_id in (state.base_projects + state.projects)[:SET_SLICES["projects"].stop - at]:
        taken = state.project_tokens.get(card_id, {}).values()
        out[at] = [sum(t == me.idx for t in taken),
                   sum(isinstance(t, int) and t != me.idx for t in taken),
                   sum(t == "blocked" for t in taken),
                   len(cards.card(card_id).get("slots") or ()) - len(taken)]
        at += 1
    return out


def _option_rows(state, frame, options):
    n = len(options)
    words = np.zeros((n, 1 + OPTION_ARGS), dtype=np.int16)
    card_ids = np.zeros((n, OPTION_CARDS), dtype=np.int16)
    numbers = np.zeros((n, OPTION_NUMBERS), dtype=np.float32)
    cells = np.zeros((n, N_CELLS), dtype=np.uint8)
    folders = frame.kind in DISPLAY_FRAMES
    for i, option in enumerate(options):
        key = option.key
        verb = key[0]
        words[i, 0] = WORD_INDEX.get(verb, UNKNOWN)
        n_args = n_cards = n_numbers = 0
        folder = verb in DISPLAY_VERBS or (folders and verb == "take")
        for part in key[1:]:
            if isinstance(part, str):
                head, _, tail = part.partition(":")
                card_id = CARD_INDEX.get(tail if tail else head)
                if card_id and n_cards < OPTION_CARDS:
                    card_ids[i, n_cards] = card_id
                    n_cards += 1
                if (tail or not card_id) and n_args < OPTION_ARGS:
                    n_args += 1
                    words[i, n_args] = WORD_INDEX.get(head, UNKNOWN)
            elif isinstance(part, tuple):
                if part and all(isinstance(c, tuple) and len(c) == 2 and c in CELL_INDEX for c in part):
                    for cell in part:
                        cells[i, CELL_INDEX[cell]] = 1
                elif len(part) == 2 and all(isinstance(x, int) for x in part) and part in CELL_INDEX:
                    cells[i, CELL_INDEX[part]] = 1
            elif isinstance(part, (int, float)):
                if folder:
                    folder = False
                    shown = state.display[part] if 0 <= part < len(state.display) else None
                    if shown is not None and shown in CARD_INDEX and n_cards < OPTION_CARDS:
                        card_ids[i, n_cards] = CARD_INDEX[shown]
                        n_cards += 1
                if n_numbers < OPTION_NUMBERS:
                    numbers[i, n_numbers] = (part + 1) / 5
                    n_numbers += 1
    return words, card_ids, numbers, cells


def _known_hand(state, me, opp):
    seen = set(me.zoo_cards) | set(state.discard) | set(me.hand) | set(me.final_cards)
    for pl in state.players:
        seen |= set(pl.zoo_cards)
    seen |= {c for c in state.display if c is not None} | set(state.base_projects) | set(state.projects)
    return [c for c in getattr(opp, "public_hand", ()) if c not in seen]


def _lookahead(state, options, on):
    out = np.zeros((len(options), LOOKAHEAD_FEATURES), dtype=np.float32)
    if not on:
        return out
    p = state.stack[-1].player

    def snapshot(st):
        me = st.players[p]
        opps = _opponents(st, p)
        opp_vps = [opps[i].victory_points / 10 if i < len(opps) else 0.0 for i in range(MAX_OPPONENTS)]
        return np.array([
            me.appeal / 10, me.conservation / 3, me.money / 10, me.reputation / 3,
            len(me.hand) / 3, me.xtokens / 2, me.victory_points / 10, *opp_vps,
        ], dtype=np.float32)

    before = snapshot(state)
    for i, option in enumerate(options):
        clone = _clone(state)
        clone.log, clone.cached_options = None, None
        clone.rng = random.Random(_SHUFFLE.random())
        clone.rng.shuffle(clone.deck)
        try:
            G.step(clone, option)
        except Exception:  # noqa: BLE001
            continue
        out[i, :10] = snapshot(clone) - before
        out[i, 10] = (not clone.over) and clone.stack[-1].player == p
    return out


def _privileged(state, opps, on):
    ids = np.zeros(N_PRIV_SLOTS, dtype=np.int16)
    position = np.zeros((N_PRIV_SLOTS, 1), dtype=np.float32)
    summary = np.zeros(PRIV_SCALARS, dtype=np.float32)
    if not on:
        return ids, position, summary

    def fill(name, cards_):
        span = PRIV_SLICES[name]
        found = [CARD_INDEX[c] for c in cards_ if c in CARD_INDEX][:span.stop - span.start]
        ids[span.start:span.start + len(found)] = found
        return span.start, len(found)

    for i, opp in enumerate(opps[:MAX_OPPONENTS]):
        fill(f"opp{i + 1}_hand", opp.hand)
        fill(f"opp{i + 1}_final", opp.final_cards)
    upcoming = list(reversed(state.deck))
    start, n = fill("deck_next", upcoming)
    position[start:start + n, 0] = (np.arange(n) + 1) / n if n else 0
    rest = [CARD_INDEX[c] for c in upcoming[PRIV_SLICES["deck_next"].stop - PRIV_SLICES["deck_next"].start:]
            if c in CARD_INDEX]
    summary[:-1] = _card_summary()[rest].sum(0) / 50
    summary[-1] = len(state.deck) / 200
    return ids, position, summary


def observe(state, options=None, lookahead=False, privileged=False):
    """Fixed-width arrays for 2-4 players + Marine Worlds from the deciding player's perspective."""
    frame = state.stack[-1]
    me = state.players[frame.player]
    opps = _opponents(state, frame.player)
    if options is None:
        options = G.legal_options(state)

    p_width = _player_feature_width()
    scalars = []
    _player_features(me, scalars)
    for slot_idx in range(MAX_OPPONENTS):
        if slot_idx < len(opps):
            scalars.append(1.0)  # is_present
            _player_features(opps[slot_idx], scalars)
            scalars += [getattr(opps[slot_idx], "last_action", None) == a for a in LAST_ACTIONS]
            scalars.append(state.end_by == opps[slot_idx].idx)
        else:
            scalars.append(0.0)
            scalars += [0.0] * p_width
            scalars += [0.0] * len(LAST_ACTIONS)
            scalars.append(0.0)

    scalars += [state.n == 2, state.n == 3, state.n == 4, bool(state.marine_worlds)]
    scalars += [
        state.break_pos / T.BREAK_TRACK[state.n], state.donations / 5, len(state.deck) / 200,
        state.end_by == me.idx, state.final_turns is not None, len(state.stack) / 4,
    ]
    scalars += [c in state.partner_zoos_available for c in T.CONTINENTS]
    scalars += [u in state.universities_available for u in T.UNIVERSITIES]
    scalars += ["search_uni" in state.universities_available]
    scalars += [u in state.special_universities_available for u in T.SPECIAL_UNIVERSITIES]
    for folder in range(T.DISPLAY_SIZE):
        cid = state.display[folder] if folder < len(state.display) else None
        marker = state.display_marks.get(cid) if cid is not None else None
        scalars += [marker == me.idx, marker is not None and marker != me.idx]
    int_spaces = sorted(s for s in state.bonus_tiles if isinstance(s, int))[:2]
    for space in int_spaces:
        scalars += [name in state.bonus_tiles[space] for name in BONUS_TILE_NAMES]
    scalars += [0] * len(BONUS_TILE_NAMES) * (2 - len(int_spaces))
    scalars += [name in state.bonus_tiles.get("rep15", ()) for name in BONUS_TILE_NAMES]
    data = frame.data
    scalars += [(data.get(k) or 0) / 5 if isinstance(data.get(k), int) else 0 for k in FRAME_NUMBERS]
    scalars += [bool(data.get(k)) for k in FRAME_FLAGS]
    scalars += [state.map_name == m for m in MAP_NAMES]
    discard = [CARD_INDEX[c] for c in state.discard if c in CARD_INDEX]
    scalars += list(_card_summary()[discard].sum(0) / 20) + [len(discard) / 50]

    sets = np.zeros(N_SET_SLOTS, dtype=np.int16)
    _fill(sets, "hand", me.hand)
    _fill(sets, "zoo", me.zoo_cards)
    for i, opp in enumerate(opps[:MAX_OPPONENTS]):
        _fill(sets, f"opp{i + 1}_zoo", opp.zoo_cards)
        _fill(sets, f"opp{i + 1}_known_hand", _known_hand(state, me, opp))
    _fill(sets, "display", state.display)
    _fill(sets, "projects", state.base_projects + state.projects)
    _fill(sets, "final", me.final_cards)

    extras = _set_extras(state, me, opps[:MAX_OPPONENTS])

    maps = np.zeros((1 + MAX_OPPONENTS, N_CELLS, CELL_FEATURES), dtype=np.uint8)
    _map_features(me.zoo, maps[0])
    for i, opp in enumerate(opps[:MAX_OPPONENTS]):
        _map_features(opp.zoo, maps[1 + i])
    maps = np.concatenate([maps.reshape(-1).astype(np.float32), board(state.map_name).reshape(-1)])

    parent = state.stack[-2].kind if len(state.stack) > 1 else None
    words, card_ids, numbers, cells = _option_rows(state, frame, options)
    slot_of = np.zeros(N_CARDS, dtype=np.int16)
    filled = np.flatnonzero(sets)
    ids, first = np.unique(sets[filled], return_index=True)
    slot_of[ids] = filled[first] + 1
    slot_of[0] = 0
    slots = slot_of[card_ids]
    return {
        "scalars": np.asarray(scalars, dtype=np.float32),
        "context": np.array([WORD_INDEX.get(frame.kind, UNKNOWN), WORD_INDEX.get(parent, NONE)], dtype=np.int16),
        "sets": sets,
        "set_extras": extras,
        "maps": maps,
        "option_words": words, "option_cards": card_ids, "option_numbers": numbers, "option_cells": cells,
        "option_slots": slots, "option_effects": _lookahead(state, options, lookahead),
        **dict(zip(PRIV_KEYS, _privileged(state, opps, privileged))),
    }


N_SCALARS = None


def sizes():
    global N_SCALARS
    if N_SCALARS is None:
        N_SCALARS = len(observe(G.new_game(3, seed=0, marine_worlds=True))["scalars"])
    return {
        "scalars": N_SCALARS,
        "maps": (1 + MAX_OPPONENTS) * N_CELLS * CELL_FEATURES + N_CELLS * BOARD_FEATURES,
        "sets": N_SET_SLOTS, "cards": N_CARDS, "set_extra": SET_EXTRA, "words": N_WORDS, "cells": N_CELLS,
        "option_numbers": OPTION_NUMBERS, "option_effects": LOOKAHEAD_FEATURES, "set_kinds": len(SETS),
        "priv_sets": len(PRIV_SETS), "priv_scalars": PRIV_SCALARS,
    }


def collate(observations):
    batch = {k: np.stack([o[k] for o in observations]) for k in STATE_KEYS}
    for k in OPTION_KEYS:
        batch[k] = np.concatenate([o[k] for o in observations])
    batch["counts"] = np.array([len(o["option_words"]) for o in observations], dtype=np.int32)
    return batch
