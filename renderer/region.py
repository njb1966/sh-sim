"""
Region instantiation logic (renderer layer).

Triggered when an agent's perception radius intersects an unrendered tile.
This layer sits between the world engine and LLM — it reads seed + biome,
generates terrain/resource state, validates against biome rules, then
hands off to the engine to persist.

Phase 1: No LLM involvement. Pure seed-based generation.
Phase 3+: LLM may flavor output here, but result is always validated before
          being written to world state.
"""

from __future__ import annotations

import random
from typing import Optional

from engine.resources import ResourcePool, RESOURCE_TYPES
from renderer.biomes import validate_resource_levels, biome_resource_cap


def instantiate_region(
    x: int,
    y: int,
    seed: int,
    biome: str,
    config: dict,
    tick: int,
    llm_flavor: Optional[dict] = None,
) -> ResourcePool:
    """
    Generate the initial resource state for a region.

    Uses the region seed for reproducible randomness. If `llm_flavor` is
    provided (Phase 3+), it is applied after seed-based generation and
    validated — invalid LLM output is silently discarded.

    Returns a ResourcePool ready to be attached to the Region object.
    """
    rng = random.Random(seed)
    capacity_cfg = config["resources"]["capacity"].get(biome, {})
    capacities = {r: int(capacity_cfg.get(r, 0)) for r in RESOURCE_TYPES}

    # Start resources at 60–100% of capacity (seeded variation)
    initial = {
        r: int(capacities[r] * rng.uniform(0.6, 1.0))
        for r in RESOURCE_TYPES
    }

    # Apply LLM flavor if present and valid (Phase 3+)
    if llm_flavor:
        merged = {**initial, **llm_flavor}
        if validate_resource_levels(biome, merged, config):
            initial = merged
        # else: silently discard invalid LLM output, keep seed-based values

    pool = ResourcePool(capacities=capacities, current=initial)
    return pool
