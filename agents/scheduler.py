"""
Mesa scheduler integration.

AgentScheduler wraps mesa.Model to provide:
  - Random-order agent activation each tick (shuffle_do)
  - Agent spawning with world registration
  - Batch DB persistence of agent state

Mesa 3.x API: agents tracked in self.agents (AgentSet), stepped via shuffle_do.
"""

from __future__ import annotations

import json
import random
import sqlite3
from typing import TYPE_CHECKING, List

import mesa

from agents.agent import SimAgent

if TYPE_CHECKING:
    from engine.world import World


class AgentScheduler(mesa.Model):
    """
    Thin Mesa Model that owns agent lifecycle and turn ordering.

    The World is the authority on spatial state and resources.
    This class is the authority on agent scheduling and DB persistence.
    """

    def __init__(self, world: "World"):
        super().__init__()
        self.world = world

    # ------------------------------------------------------------------
    # Spawning
    # ------------------------------------------------------------------

    def spawn_agents(self, count: int, llm_count: int = 0) -> List[SimAgent]:
        """
        Spawn `count` agents at random positions, of which `llm_count` are LLM-driven.
        LLM agents are the first `llm_count` spawned (deterministic by seed).
        """
        w, h = self.world.grid_size()
        rng = random.Random(self.world.config["world"]["seed"] + 9999)
        spawned = []

        attempts = 0
        while len(spawned) < count and attempts < count * 10:
            attempts += 1
            x = rng.randint(0, w - 1)
            y = rng.randint(0, h - 1)

            if len(self.world.agents_at(x, y)) >= 3:
                continue

            idx = len(spawned)
            agent_id = f"agent_{idx:04d}"
            personality_seed = rng.randint(0, 2**31)
            is_llm = idx < llm_count

            agent = SimAgent(
                model=self,
                agent_id=agent_id,
                x=x,
                y=y,
                personality_seed=personality_seed,
                is_llm_agent=is_llm,
            )
            self.agents.add(agent)
            self.world.register_agent(agent)
            self.world.render_radius(x, y, 2)
            spawned.append(agent)

        self._persist_agents(spawned)
        return spawned

    # ------------------------------------------------------------------
    # Tick
    # ------------------------------------------------------------------

    def step(self) -> None:
        """Activate all living agents in random order, then persist state."""
        living = self.agents.select(lambda a: a.status == "alive")
        living.shuffle_do("step")
        self._persist_all()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist_agents(self, agents: List[SimAgent]) -> None:
        rows = [a.to_row() for a in agents]
        with self._db() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO agents
                   (agent_id, x, y, needs_json, personality_seed, faction, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )

    def _persist_all(self) -> None:
        rows = [a.to_row() for a in self.agents]
        with self._db() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO agents
                   (agent_id, x, y, needs_json, personality_seed, faction, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )

    def _db(self) -> sqlite3.Connection:
        return self.world._db()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def living_count(self) -> int:
        return sum(1 for a in self.agents if a.status == "alive")

    def dead_count(self) -> int:
        return sum(1 for a in self.agents if a.status == "dead")
