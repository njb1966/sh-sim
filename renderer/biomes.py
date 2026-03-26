"""
Biome rules and constraints.

Used by the region renderer to validate generated content.
Biome properties are read from world_config.yaml — nothing is hardcoded here.
"""

from __future__ import annotations
from typing import Dict


VALID_BIOMES = {"plains", "forest", "desert", "mountain", "wetland"}


def validate_biome(biome: str) -> bool:
    return biome in VALID_BIOMES


def biome_resource_cap(biome: str, resource: str, config: dict) -> int:
    """Return the capacity ceiling for a resource in a given biome."""
    return int(
        config.get("resources", {})
              .get("capacity", {})
              .get(biome, {})
              .get(resource, 0)
    )


def biome_regen_rate(biome: str, resource: str, config: dict) -> float:
    """Return the per-tick regeneration rate for a resource in a given biome."""
    return float(
        config.get("resources", {})
              .get("regen_rate", {})
              .get(biome, {})
              .get(resource, 0.0)
    )


def validate_resource_levels(biome: str, stock: Dict[str, int], config: dict) -> bool:
    """
    Confirm that no resource exceeds its biome capacity.
    Used to sanity-check LLM-generated content before it is written to state.
    """
    for resource, amount in stock.items():
        cap = biome_resource_cap(biome, resource, config)
        if amount < 0 or amount > cap:
            return False
    return True
