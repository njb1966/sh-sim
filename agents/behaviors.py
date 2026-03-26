"""
Rules-based behavior loop.

No LLM is called here. All decisions are deterministic given agent state
and world context. Priority order:

  1. Thirst  (fastest depletion — most urgent when low)
  2. Hunger
  3. Social
  4. Wander  (default — keeps agents moving, exploring, triggering LOD)

Full action set (rules-based + LLM-emittable):
  move_north, move_south, move_east, move_west
  gather          — collect most-urgent resource from current tile
  gather_food     — collect food (rules-based internal use)
  gather_water    — collect water (rules-based internal use)
  rest            — no-op
  flee            — move away from agent at same tile (target required)
  confront        — stand ground against agent at same tile (target required)
  trade           — resource exchange stub (Phase 5 full impl)
  wander          — random valid move (rules-based alias for move_*)
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    from agents.agent import SimAgent
    from engine.world import World


GATHER_AMOUNT = 8
GATHER_RESTORE = {"food": ("hunger", 0.25), "water": ("thirst", 0.30)}
DIRECTIONS = {
    "move_north": (0, -1),
    "move_south": (0,  1),
    "move_east":  (1,  0),
    "move_west":  (-1, 0),
}


# ---------------------------------------------------------------------------
# Action selection (rules-based)
# ---------------------------------------------------------------------------

def choose_action(agent: "SimAgent", world: "World") -> str:
    """
    Select the next action for this agent based on needs priority.
    Returns an action string. Never calls LLM — see agent.step() for LLM gating.
    """
    if agent.needs.thirst < agent._thirst_threshold:
        return _seek_resource(agent, world, "water")

    if agent.needs.hunger < agent._hunger_threshold:
        return _seek_resource(agent, world, "food")

    # Rules-based trade: if a co-located agent has complementary surplus/need
    others = world.agents_at(agent.x, agent.y)
    others = [a for a in others if a.agent_id != agent.agent_id and a.status == "alive"]
    if others:
        trade_target = _find_trade_partner(agent, others)
        if trade_target is not None:
            agent._pending_target = trade_target.agent_id
            return "trade"

    if agent.needs.social < 0.25:
        return _seek_social(agent, world)

    return "rest" if agent._rng.random() < 0.1 else _wander(agent, world)


def _find_trade_partner(agent: "SimAgent", others: list):
    """
    Return the first co-located agent with a complementary surplus/need,
    or None if no beneficial trade exists.

    Surplus: need > 0.70 (well satisfied — can afford to give)
    Need:    need < 0.40 (running low — wants to receive)
    """
    a_food_surplus  = agent.needs.hunger > 0.70
    a_water_surplus = agent.needs.thirst > 0.70
    a_food_need     = agent.needs.hunger < 0.40
    a_water_need    = agent.needs.thirst < 0.40

    for other in others:
        o_food_surplus  = other.needs.hunger > 0.70
        o_water_surplus = other.needs.thirst > 0.70
        o_food_need     = other.needs.hunger < 0.40
        o_water_need    = other.needs.thirst < 0.40

        if (a_food_surplus and o_food_need) or (o_food_surplus and a_food_need):
            return other
        if (a_water_surplus and o_water_need) or (o_water_surplus and a_water_need):
            return other

    return None


def _seek_resource(agent: "SimAgent", world: "World", resource: str) -> str:
    current = world.region_at(agent.x, agent.y)
    if current and current.rendered and current.resources:
        if current.resources.stock.get(resource, 0) >= GATHER_AMOUNT:
            return f"gather_{resource}"

    best = _best_neighbour(agent, world, resource)
    if best:
        return _direction_to(agent.x, agent.y, best[0], best[1])

    return _wander(agent, world)


def _seek_social(agent: "SimAgent", world: "World") -> str:
    others = world.agents_in_radius(agent.x, agent.y, 10, exclude=agent.agent_id)
    if not others:
        return _wander(agent, world)
    nearest = min(others, key=lambda a: abs(a.x - agent.x) + abs(a.y - agent.y))
    return _direction_to(agent.x, agent.y, nearest.x, nearest.y)


def _wander(agent: "SimAgent", world: "World") -> str:
    w, h = world.grid_size()
    options = [
        action for action, (dx, dy) in DIRECTIONS.items()
        if 0 <= agent.x + dx < w and 0 <= agent.y + dy < h
    ]
    return agent._rng.choice(options) if options else "rest"


def _best_neighbour(
    agent: "SimAgent", world: "World", resource: str
) -> Optional[Tuple[int, int]]:
    w, h = world.grid_size()
    best_coord = None
    best_stock = -1
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            if dx == 0 and dy == 0:
                continue
            nx, ny = agent.x + dx, agent.y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            region = world.region_at(nx, ny)
            if region and region.rendered and region.resources:
                stock = region.resources.stock.get(resource, 0)
                if stock > best_stock:
                    best_stock = stock
                    best_coord = (nx, ny)
    return best_coord


def _direction_to(ox: int, oy: int, tx: int, ty: int) -> str:
    dx = tx - ox
    dy = ty - oy
    if abs(dx) >= abs(dy):
        return "move_east" if dx > 0 else "move_west"
    else:
        return "move_south" if dy > 0 else "move_north"


# ---------------------------------------------------------------------------
# Action execution
# ---------------------------------------------------------------------------

def execute_action(agent: "SimAgent", action: str, world: "World") -> None:
    """
    Apply the chosen action. Works for both rules-based and LLM-chosen actions.
    Unknown actions are silently ignored — safe fallback.
    """
    if action in DIRECTIONS:
        _do_move(agent, action, world)
    elif action == "gather":
        # LLM-emitted: gather most-urgent resource
        resource = "water" if agent.needs.thirst <= agent.needs.hunger else "food"
        _do_gather(agent, world, resource)
    elif action == "gather_food":
        _do_gather(agent, world, "food")
    elif action == "gather_water":
        _do_gather(agent, world, "water")
    elif action == "flee":
        _do_flee(agent, world)
    elif action == "confront":
        _do_confront(agent, world)
    elif action == "trade":
        _do_trade(agent, world)
    elif action in ("rest", "wander"):
        pass


def _do_move(agent: "SimAgent", action: str, world: "World") -> None:
    dx, dy = DIRECTIONS[action]
    w, h = world.grid_size()
    nx, ny = agent.x + dx, agent.y + dy
    if 0 <= nx < w and 0 <= ny < h:
        agent.move_to(nx, ny)
        world.render_radius(nx, ny, 2)


def _do_gather(agent: "SimAgent", world: "World", resource: str) -> None:
    region = world.region_at(agent.x, agent.y)
    if region is None or not region.rendered or region.resources is None:
        return
    consumed = region.resources.consume(resource, GATHER_AMOUNT)
    if consumed > 0:
        need_key, restore_amount = GATHER_RESTORE[resource]
        agent.needs.restore(need_key, restore_amount * (consumed / GATHER_AMOUNT))


def _do_flee(agent: "SimAgent", world: "World") -> None:
    """Move away from the pending target agent, or pick a random direction."""
    target_id = getattr(agent, "_pending_target", None)
    target = world._agents.get(target_id) if target_id else None

    if target:
        dx = agent.x - target.x
        dy = agent.y - target.y
        if abs(dx) >= abs(dy):
            action = "move_east" if dx > 0 else "move_west"
        else:
            action = "move_south" if dy > 0 else "move_north"
        _do_move(agent, action, world)
        world.record_interaction(agent.agent_id, target.agent_id, "flee")
    else:
        _do_move(agent, _wander(agent, world), world)


def _do_confront(agent: "SimAgent", world: "World") -> None:
    """Stand ground. Record the confrontation in the social graph."""
    target_id = getattr(agent, "_pending_target", None)
    target = world._agents.get(target_id) if target_id else None
    if target and target.status == "alive":
        world.record_interaction(agent.agent_id, target.agent_id, "confront")


def _do_trade(agent: "SimAgent", world: "World") -> None:
    """
    Resource exchange between co-located agents.

    Determines what each agent needs most and tries to satisfy it from the
    shared tile's resource pool. Both agents benefit. The interaction is
    recorded in agent_relations for affinity tracking.
    """
    target_id = getattr(agent, "_pending_target", None)
    target = world._agents.get(target_id) if target_id else None
    if target is None or target.status != "alive":
        return
    if (target.x, target.y) != (agent.x, agent.y):
        return  # not co-located — fail silently

    region = world.region_at(agent.x, agent.y)
    if region is None or not region.rendered or region.resources is None:
        return

    TRADE_UNITS = GATHER_AMOUNT // 2

    # Determine what each party wants most
    agent_wants  = "water" if agent.needs.thirst  < agent.needs.hunger  else "food"
    target_wants = "water" if target.needs.thirst < target.needs.hunger else "food"

    # Each party gets what they need from the shared tile
    consumed_a = region.resources.consume(agent_wants,  TRADE_UNITS)
    consumed_b = region.resources.consume(target_wants, TRADE_UNITS)

    need_key_a, restore_a = GATHER_RESTORE[agent_wants]
    need_key_b, restore_b = GATHER_RESTORE[target_wants]

    if consumed_a:
        agent.needs.restore(need_key_a,  restore_a  * (consumed_a / TRADE_UNITS))
    if consumed_b:
        target.needs.restore(need_key_b, restore_b * (consumed_b / TRADE_UNITS))

    # Record interaction — builds affinity toward faction emergence
    world.record_interaction(agent.agent_id, target.agent_id, "trade")
