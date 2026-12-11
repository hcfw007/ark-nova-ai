"""Association action: reputation, partner zoos, universities, conservation projects and donations.

Side I performs one task. Side II performs several tasks of different types whose values sum
to at most the strength, then may donate once. The side is fixed when the action starts, so
an upgrade gained midway (a partner zoo or university bonus) does not change the action.

Release into the Wild projects: supporting a slot releases one animal from the zoo (icon of the
project, size within the slot's limits). Option keys carry the animal as a fifth element:
("release", project, position, token, animal), ("play_release", card, ...), ("play_release_display",
index, ...). A base project slot reached with a Breeding token carries "token:<card id>" there,
or "bonus:wild_base_icon" for the Marine Worlds wild base-project bonus tile.
"""
import math

from .. import abilities, abilities_basic as AB, cards, effects as E
from .. import sponsor_rules as SR
from .. import tables as T
from . import animals
from ..state import Option, pop, push, register_action, register_choice

PLAYABLE_CATEGORIES = ("base", "normal", "breed", "release", "management")
SUPPORTABLE_CATEGORIES = ("base", "normal", "breed", "release", "management")
BONUS_WILD_FLAG = "bonus:wild_base_icon"


def _workers_needed(player, task):
    """Workers the task would take, or None when it is blocked."""
    out = player.workers_out.get(task, 0)
    if out == 0:
        need = 1
    elif out < 3:
        need = 2
    else:
        return None
    return need if player.active_workers >= need else None


# ---- projects ---------------------------------------------------------------

def _count(player, icon, marine_worlds=False):
    if icon == "all-animals":
        return len(set(T.animal_categories(marine_worlds)) & set(cards.icons(player)))
    if icon == "all-continents":
        return len(set(T.CONTINENTS) & set(cards.icons(player)))
    if icon in ("animal-size-2", "animal-size-4"):
        sizes = [cards.card(c).get("size") for c in player.zoo_cards if cards.card(c)["type"] == "animal"]
        sizes = [s for s in sizes if s is not None]
        return sum(1 for s in sizes if (s <= 2 if icon == "animal-size-2" else s >= 4))
    return cards.icons(player).get(icon, 0)


def _breed_ok(player, icon):
    for cid in player.zoo_cards:
        c = cards.card(cid)
        if c["type"] == "animal" and icon in c.get("tags", []) \
                and any(k in player.partner_zoos for k in cards.animal_continents(cid)):
            return True
    return False


def _slot_extras(player, project, slot, marine_worlds=False):
    """The ways the player can fill this slot, as the optional fifth key element: None (conditions
    met), an animal to release, "token:<id>" (Breeding token), or "bonus:wild_base_icon"."""
    category = project["category"]
    if category == "release":
        return SR.releasable(player, project, slot)
    if category == "breed":
        return [None] if _breed_ok(player, project["icon"]) else []
    if category in ("base", "normal", "management") and slot["required"] is not None:
        count = _count(player, project["icon"], marine_worlds)
        if count >= slot["required"]:
            return [None]
        if category == "base" and count + 1 >= slot["required"]:
            extras = [SR.TOKEN_FLAG + cid for cid in SR.breeding_cards(player)]
            if "wild_base_icon" in player.saved_bonuses:
                extras.append(BONUS_WILD_FLAG)
            return extras
    return []


def _support_choices(state, p, project_id):
    """(position, token_index, extra) triples the player could take on this project right now."""
    player = state.players[p]
    taken = state.project_tokens.get(project_id, {})
    project = cards.card(project_id)
    if project["category"] not in SUPPORTABLE_CATEGORIES:
        return []
    if p in taken.values() and not (project["category"] == "release" and SR.multi_support_release(player)):
        return []
    tokens = [i for i, on_map in enumerate(player.tokens) if on_map]
    return [(slot["position"], i, extra) for slot in project["slots"] if slot["position"] not in taken
            for extra in _slot_extras(player, project, slot, state.marine_worlds) for i in tokens]


def _extra_text(extra):
    """The part of a support option's label that tells options on the same slot apart."""
    if extra is None:
        return ""
    if extra == BONUS_WILD_FLAG:
        return ", using wild base-project tile"
    if isinstance(extra, str) and extra.startswith("token:"):
        return f", using a token from {cards.card(extra[6:])['name']}"
    return f", release {cards.card(extra)['name']}"


def _key(prefix, ref, choice):
    position, token, extra = choice
    return (prefix, ref, position, token) + (() if extra is None else (extra,))


def _project_options(state, p, side2):
    player = state.players[p]
    options = []
    for pid in state.base_projects + state.projects:
        prefix = "release" if cards.card(pid)["category"] == "release" else "support"
        for choice in _support_choices(state, p, pid):
            options.append(Option(_key(prefix, pid, choice),
                                  f"Support {cards.card(pid)['name']} (slot {choice[0]}, token {choice[1]}"
                                  f"{_extra_text(choice[2])})"))
    for cid in player.hand:
        if cards.card(cid)["type"] == "project" and cards.card(cid)["category"] in PLAYABLE_CATEGORIES:
            prefix = "play_release" if cards.card(cid)["category"] == "release" else "play_project"
            for choice in _support_choices(state, p, cid):
                options.append(Option(_key(prefix, cid, choice),
                                      f"Play {cards.card(cid)['name']} and support it "
                                      f"(slot {choice[0]}, token {choice[1]}{_extra_text(choice[2])})"))
    if side2:
        for index in E.cards_in_range(state, p):
            cid = state.display[index]
            if cards.card(cid)["type"] != "project" or cards.card(cid)["category"] not in PLAYABLE_CATEGORIES \
                    or player.money < index + 1:
                continue
            prefix = "play_release_display" if cards.card(cid)["category"] == "release" else "play_project_display"
            for choice in _support_choices(state, p, cid):
                options.append(Option(_key(prefix, index, choice),
                                      f"Play {cards.card(cid)['name']} from folder {index + 1} and support it "
                                      f"(slot {choice[0]}, token {choice[1]}{_extra_text(choice[2])})"))
    return options


# ---- tasks ------------------------------------------------------------------

def _raw_task_options(state, p, task, side2, variant):
    if task == "reputation":
        return [Option(("reputation",), f"Reputation +{T.TASK_REPUTATION_GAIN}")]
    if task == "partner_zoo":
        pz_supply = variant == 1
        return [Option(("partner_zoo", c), f"Partner zoo: {c}") for c in T.CONTINENTS
                if E.can_take_partner_zoo(state, p, c, from_supply=pz_supply)]
    if task == "university":
        uni_supply = variant == 1 and side2
        return [Option(("university", u), f"University: {u}")
                for u in E.available_universities(state, p, from_supply=uni_supply)]
    opts = _project_options(state, p, side2)
    if variant == 2 and not side2 and state.players[p].workers < T.MAX_WORKERS:
        opts.append(Option(("hire_worker",), "Hire Association: hire 1 association worker"))
    return opts


def _task_options(state, p, remaining, used, side2, variant=0):
    """All options for starting a task now (donation and done are handled by the frame)."""
    player = state.players[p]
    options = []
    if variant == 4 and not side2 and not used and remaining >= 5:
        options.append(Option(("self_clever",), "Self-clever Association: move to slot 1 and take another action"))
    for task in T.TASK_VALUE:
        if task in used:
            continue
        need = _workers_needed(player, task)
        if need is None:
            continue
        base_val = SR.task_value(player, task)
        if base_val <= remaining:
            raw = _raw_task_options(state, p, task, side2, variant)
            options += raw
            # Association Variant 2 II: may also spend +1 extra worker on an already-affordable task
            # to preserve 2 strength for a second task.
            if variant == 2 and side2 and base_val >= 2 and player.active_workers >= need + 1 and raw:
                for o in raw:
                    options.append(Option(("ew", 1) + o.key, f"{o.label} (+1 extra worker, -2 strength)"))
        elif variant == 2 and side2:
            extra_w = math.ceil((base_val - remaining) / 2)
            if player.active_workers >= need + extra_w:
                for o in _raw_task_options(state, p, task, side2, variant):
                    options.append(Option(("ew", extra_w) + o.key,
                                          f"{o.label} (+{extra_w} extra worker, -{2 * extra_w} strength)"))
    return options


PROJECT_KEYS = ("support", "play_project", "play_project_display",
                "release", "play_release", "play_release_display", "hire_worker")


def _task_of(key):
    kind = key[0]
    return "project" if kind in PROJECT_KEYS else kind


def _donation_cost(state):
    costs = T.DONATION_COSTS[state.n]
    return costs[state.donations] if state.donations < len(costs) else T.DONATION_FINAL_COST


def _donation_cost_for(state, p, x_discount=False):
    player = state.players[p]
    cost = _donation_cost(state)
    if "273" in player.zoo_cards:  # Publications
        cost -= cards.icons(player).get("science", 0)
    if x_discount:  # Association Variant 3 II
        cost -= player.xtokens
    return max(0, cost)


def _can_donate(state, p, d):
    if not (d["side2"] and d["used"] and not d["donated"]):
        return False
    x_disc = d.get("variant") == 3 and d["side2"]
    return state.players[p].money >= _donation_cost_for(state, p, x_discount=x_disc)


def _can_card_instead_of_donate(state, p, d):
    return d.get("variant") == 4 and d["side2"] and bool(d["used"]) and not d["donated"]


def _anything_possible(state, p, d):
    return (bool(_task_options(state, p, d["remaining"], d["used"], d["side2"], d.get("variant", 0)))
            or _can_donate(state, p, d) or _can_card_instead_of_donate(state, p, d))


def feasible(state, p, strength):
    side2 = E.is_upgraded(state, p, "association")
    v = E.action_variant(state, p, "association")
    return bool(_task_options(state, p, strength, [], side2, v))


def start(state, p, strength):
    side2 = E.is_upgraded(state, p, "association")
    v = E.action_variant(state, p, "association")
    push(state, "act_association", p, strength=strength, remaining=strength, used=[], donated=False,
         side2=side2, variant=v)


def _options(state, frame):
    d = frame.data
    p = frame.player
    options = _task_options(state, p, d["remaining"], d["used"], d["side2"], d.get("variant", 0))
    if _can_donate(state, p, d):
        cost = _donation_cost_for(state, p, x_discount=(d.get("variant") == 3 and d["side2"]))
        options.append(Option(("donate",), f"Donate {cost} money for 1 conservation"))
    if _can_card_instead_of_donate(state, p, d):
        options.append(Option(("card_instead_of_donate",), "Take 1 card instead of donating"))
    if d["used"]:
        options.append(Option(("done",), "Finish"))
    return options


def _resolve_mgmt_effect(state, p, effect_name, icon):
    if not effect_name:
        return
    if effect_name == "hunter_x":
        x = cards.icons(state.players[p]).get("predator", 0)
        if x > 0:
            AB.hunter(state, p, "mgmt", x)
    elif effect_name == "posturing_1":
        E.gain(state, p, "posturing", 1)
    elif effect_name == "sun_bathing_2":
        AB.sun_bathing(state, p, "mgmt", 2)
    elif effect_name == "digging_2":
        AB.digging(state, p, "mgmt", 2)
    elif effect_name == "reef_all":
        abilities.trigger_all_reefs(state, p)
    elif effect_name == "reputation_1":
        E.gain(state, p, "reputation", 1)
    elif effect_name == "clever":
        E.gain(state, p, "clever", 1)
    elif effect_name == "rep_per_2_science":
        E.gain(state, p, "reputation", cards.icons(state.players[p]).get("science", 0) // 2)
    elif effect_name == "search_icon":
        E.search_deck_icon(state, p, icon)


def _apply(state, frame, option):
    d = frame.data
    p = frame.player
    player = state.players[p]
    key = option.key
    kind = key[0]
    v = d.get("variant", 0)

    if kind == "done":
        pop(state, frame)
        return

    if kind == "self_clever":
        from .. import engine
        pop(state, frame)
        engine.offer_extra_action(state, p, T.ACTIONS, optional=False)
        return

    if kind == "card_instead_of_donate":
        d["donated"] = True
        E.gain(state, p, "card", 1)
        if state.stack and state.stack[-1] is frame and not _anything_possible(state, p, d):
            pop(state, frame)
        return

    if kind == "donate":
        cost = _donation_cost_for(state, p, x_discount=(v == 3 and d["side2"]))
        player.money -= cost
        state.donations += 1
        player.donations_made += 1
        d["donated"] = True

        def effects():
            E.gain(state, p, "conservation", 1)
    else:
        extra_w = 0
        if kind == "ew":
            extra_w = key[1]
            key = key[2:]
            kind = key[0]
        task = _task_of(key)
        need = _workers_needed(player, task)
        player.workers_out[task] = player.workers_out.get(task, 0) + need + extra_w
        cost_strength = max(0, SR.task_value(player, task) - 2 * extra_w)
        d["remaining"] -= cost_strength
        d["used"].append(task)
        task_fx = _task_effects(state, p, key, v, d["side2"])

        def effects():
            if v == 3 and not d["side2"] and d["strength"] > cost_strength:
                E.gain(state, p, "xtoken", 1)
            task_fx()

    if not d["side2"]:
        pop(state, frame)  # the final gains may push frames of their own
        effects()
        return
    effects()
    # Gains may have pushed frames; only end here when ours is still on top and nothing is left to do.
    if state.stack and state.stack[-1] is frame and not _anything_possible(state, p, d):
        pop(state, frame)


def _task_effects(state, p, key, variant=0, side2=False):
    kind = key[0]
    if kind == "reputation":
        return lambda: E.gain(state, p, "reputation", T.TASK_REPUTATION_GAIN)
    if kind == "partner_zoo":
        return lambda: E.take_partner_zoo(state, p, key[1], from_supply=(variant == 1))
    if kind == "university":
        return lambda: E.take_university(state, p, key[1], from_supply=(variant == 1 and side2))
    if kind == "hire_worker":
        def hire():
            player = state.players[p]
            before = player.workers
            E.gain(state, p, "worker", 1)
            if player.workers > before:
                player.workers_out["project"] = player.workers_out.get("project", 0) + 1
        return hire

    player = state.players[p]
    played = kind in ("play_project", "play_release", "play_project_display", "play_release_display")
    if kind in ("support", "release"):
        project_id = key[1]
    elif kind in ("play_project", "play_release"):
        project_id = key[1]
        player.hand.remove(project_id)
        _put_project_in_play(state, project_id)
    else:  # play_*_display
        player.money -= key[1] + 1
        project_id = E.take_from_display(state, key[1])
        _put_project_in_play(state, project_id)
    position, token = key[2], key[3]
    extra = key[4] if len(key) > 4 else None
    project = cards.card(project_id)
    slot = next(s for s in project["slots"] if s["position"] == position)
    if extra == BONUS_WILD_FLAG:
        player.saved_bonuses.remove("wild_base_icon")
        extra = None
    elif extra is not None and extra.startswith(SR.TOKEN_FLAG):
        SR.spend_breeding_token(player, extra[len(SR.TOKEN_FLAG):])
        extra = None

    def support():
        for reward, amount in project.get("play_bonus", []) if played else []:
            E.gain(state, p, reward, amount)
        if played and project.get("play_effect"):
            _resolve_mgmt_effect(state, p, project["play_effect"], project["icon"])
        if extra is not None:
            animals.release_animal(state, p, extra)
        state.project_tokens[project_id][position] = p
        if project["category"] == "base":
            player.supported_base_icons.add(project["icon"])
        E.take_map_token(state, p, token)
        for r in slot["rewards"]:
            E.gain(state, p, r["reward"], r["amount"])
        if slot.get("slot_effect"):
            _resolve_mgmt_effect(state, p, slot["slot_effect"], project["icon"])
        if project["category"] == "release":
            SR.release_bonus(state, p)
    return support


def _put_project_in_play(state, project_id):
    state.projects.insert(0, project_id)
    state.project_tokens[project_id] = {}
    while len(state.projects) > T.PROJECTS_ABOVE_BOARD[state.n]:
        gone = state.projects.pop()
        state.project_tokens.pop(gone, None)
        state.discard.append(gone)


register_action("association", feasible, start)
register_choice("act_association", _options, _apply)
