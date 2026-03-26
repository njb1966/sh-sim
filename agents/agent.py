"""
Agent class — needs vector, position, memory, Mesa integration.

Agents are the only observers in the simulation. Their movement drives
the LOD system: regions are rendered when an agent's perception radius
intersects them.

Phase 2: Rules-based behavior only.
Phase 3: Non-trivial decisions routed to Ollama via llm_interface.py
         for agents flagged as is_llm_agent=True.

LLM trigger conditions (both must hold):
  - Agent is marked is_llm_agent
  - At least one of:
      * Another agent shares the same tile (encounter → trade/confront/flee)
      * Both hunger AND thirst are critically low with no local resources
        (desperate situation requiring strategic reasoning)
"""

from __future__ import annotations

import json
import random
from typing import TYPE_CHECKING, Optional

import mesa

if TYPE_CHECKING:
    from agents.scheduler import AgentScheduler


# ---------------------------------------------------------------------------
# Needs vector
# ---------------------------------------------------------------------------

class NeedsVector:
    """
    Four-dimensional needs state. All values in [0.0, 1.0].
    0.0 = fully depleted, 1.0 = fully satisfied.

    Hunger and thirst reaching 0.0 cause death.
    Social and purpose affect behavior priority but are not lethal.
    """

    # Depletion per tick (tunable via config in Phase 3+)
    DECAY = {
        "hunger":  0.015,
        "thirst":  0.022,
        "social":  0.004,
        "purpose": 0.002,
    }

    def __init__(
        self,
        hunger:  float = 0.80,
        thirst:  float = 0.80,
        social:  float = 0.65,
        purpose: float = 0.55,
    ):
        self.hunger  = float(hunger)
        self.thirst  = float(thirst)
        self.social  = float(social)
        self.purpose = float(purpose)

    def decay(self) -> None:
        """Apply one tick of depletion to all needs."""
        self.hunger  = max(0.0, self.hunger  - self.DECAY["hunger"])
        self.thirst  = max(0.0, self.thirst  - self.DECAY["thirst"])
        self.social  = max(0.0, self.social  - self.DECAY["social"])
        self.purpose = max(0.0, self.purpose - self.DECAY["purpose"])

    def restore(self, need: str, amount: float) -> None:
        self.__dict__[need] = min(1.0, self.__dict__[need] + amount)

    def is_alive(self) -> bool:
        return self.hunger > 0.0 and self.thirst > 0.0

    def most_urgent(self) -> str:
        """Return the name of the most depleted need."""
        return min(self.DECAY, key=lambda k: getattr(self, k))

    def to_dict(self) -> dict:
        return {k: round(getattr(self, k), 4) for k in self.DECAY}

    @classmethod
    def from_dict(cls, d: dict) -> "NeedsVector":
        return cls(**{k: float(d.get(k, 0.5)) for k in cls.DECAY})


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

# Perception radius (tiles) — determines LOD trigger range
PERCEPTION_RADIUS = 2
# Thresholds below which a need is considered urgent
HUNGER_THRESHOLD  = 0.35
THIRST_THRESHOLD  = 0.30
SOCIAL_THRESHOLD  = 0.25
# Minimum ticks between LLM calls for a single agent
LLM_COOLDOWN_TICKS = 20


class SimAgent(mesa.Agent):
    """
    A simulation agent with a position, needs vector, and rules-based behavior.

    Mesa manages scheduling (turn ordering). The World manages the grid and
    resources. This class owns the agent's internal state and decision logic.
    """

    def __init__(
        self,
        model: "AgentScheduler",
        agent_id: str,
        x: int,
        y: int,
        personality_seed: int,
        is_llm_agent: bool = False,
    ):
        super().__init__(model)
        self.agent_id      = agent_id
        self.x             = x
        self.y             = y
        self.personality_seed = personality_seed
        self.is_llm_agent  = is_llm_agent
        self.needs         = NeedsVector()
        self.faction: Optional[str] = None
        self.status        = "alive"
        self._last_action  = "spawn"
        self._pending_target: Optional[str] = None
        self._llm_last_called: int = -(LLM_COOLDOWN_TICKS + 1)  # ready immediately
        self._rng          = random.Random(personality_seed)

        # Slight personality variation: shift thresholds by ±10%
        self._hunger_threshold = HUNGER_THRESHOLD + self._rng.uniform(-0.05, 0.05)
        self._thirst_threshold = THIRST_THRESHOLD + self._rng.uniform(-0.05, 0.05)

    # ------------------------------------------------------------------
    # Mesa step — called each tick by the scheduler
    # ------------------------------------------------------------------

    def step(self) -> None:
        if self.status != "alive":
            return

        # 1. Decay needs
        self.needs.decay()

        # 2. Death check
        if not self.needs.is_alive():
            self.status = "dead"
            self.model.world.deregister_agent(self.agent_id)
            return

        # 3. Trigger LOD for perception radius
        self.model.world.render_radius(self.x, self.y, PERCEPTION_RADIUS)

        # 4. Update social need from proximity
        self._update_social()

        # 5. Reset pending target
        self._pending_target = None

        # 6. Behavior: LLM-gated or rules-based
        from agents.behaviors import execute_action
        action = self._choose_action_with_llm()
        execute_action(self, action, self.model.world)
        self._last_action = action

    def _choose_action_with_llm(self) -> str:
        """
        Gate for LLM vs rules-based action selection.
        LLM invoked only when is_llm_agent=True AND a non-trivial situation
        is detected. Falls back to rules on None return (connection failure,
        parse error, validation failure).
        """
        from agents.behaviors import choose_action

        if not self.is_llm_agent:
            return choose_action(self, self.model.world)

        world = self.model.world
        others_at_tile = [
            a for a in world.agents_at(self.x, self.y)
            if a.agent_id != self.agent_id and a.status == "alive"
        ]

        if self._should_use_llm(world, others_at_tile):
            from agents.llm_interface import get_llm_action
            action = get_llm_action(self, world, others_at_tile)
            if action is not None:
                self._llm_last_called = world.current_tick
                return action
            # Fall through to rules on any failure

        return choose_action(self, world)

    def _should_use_llm(self, world, others_at_tile: list) -> bool:
        """
        Returns True only for genuinely non-trivial situations AND cooldown elapsed.
        Cooldown: max 1 LLM call per LLM_COOLDOWN_TICKS per agent.
        """
        # Enforce per-agent cooldown
        if (world.current_tick - self._llm_last_called) < LLM_COOLDOWN_TICKS:
            return False

        # Encounter: another agent at same tile
        if others_at_tile:
            return True

        # Dual critical starvation with no local resources
        if self.needs.hunger < 0.20 and self.needs.thirst < 0.20:
            region = world.region_at(self.x, self.y)
            if region and region.rendered and region.resources:
                food  = region.resources.stock.get("food",  0)
                water = region.resources.stock.get("water", 0)
                if food < GATHER_AMOUNT and water < GATHER_AMOUNT:
                    return True

        return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_social(self) -> None:
        """Increase social need for each agent within perception radius."""
        nearby = self.model.world.agents_in_radius(
            self.x, self.y, PERCEPTION_RADIUS, exclude=self.agent_id
        )
        if nearby:
            boost = 0.01 * min(len(nearby), 5)  # cap gain at 5 neighbours
            self.needs.restore("social", boost)

    def move_to(self, x: int, y: int) -> None:
        """Update position; deregisters old, registers new in world spatial index."""
        world = self.model.world
        world.deregister_agent(self.agent_id)
        self.x, self.y = x, y
        world.register_agent(self)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_row(self) -> tuple:
        return (
            self.agent_id,
            self.x,
            self.y,
            json.dumps(self.needs.to_dict()),
            self.personality_seed,
            self.faction,
            self.status,
        )

    @property
    def needs_json(self) -> str:
        return json.dumps(self.needs.to_dict())
