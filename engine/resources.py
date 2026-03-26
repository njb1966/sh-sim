"""
Resource types and regeneration logic.

Resources are discrete integer values (consistent with the quantized world model).
Regeneration is calculated per tick based on biome capacity and regen rate from config.
"""

from __future__ import annotations
import math
from typing import Dict

RESOURCE_TYPES = ("food", "water", "wood", "stone")


class ResourcePool:
    """
    Tracks current resource levels for a single region.
    All values are integers — fractional accumulation is tracked separately
    to avoid losing sub-unit regen each tick.
    """

    def __init__(self, capacities: Dict[str, int], current: Dict[str, int] | None = None):
        # Immutable capacity ceiling
        self.capacity: Dict[str, int] = {r: capacities.get(r, 0) for r in RESOURCE_TYPES}
        # Current integer stock
        self.stock: Dict[str, int] = {
            r: (current[r] if current else capacities.get(r, 0))
            for r in RESOURCE_TYPES
        }
        # Sub-unit accumulator to handle fractional regen without float stock
        self._accum: Dict[str, float] = {r: 0.0 for r in RESOURCE_TYPES}

    def regenerate(self, regen_rates: Dict[str, float]) -> None:
        """Apply one tick of regeneration. Rates are fractions of capacity."""
        for r in RESOURCE_TYPES:
            rate = regen_rates.get(r, 0.0)
            gain_f = self.capacity[r] * rate + self._accum[r]
            gain_i = math.floor(gain_f)
            self._accum[r] = gain_f - gain_i
            self.stock[r] = min(self.capacity[r], self.stock[r] + gain_i)

    def consume(self, resource: str, amount: int) -> int:
        """
        Attempt to consume `amount` units of `resource`.
        Returns the actual amount consumed (may be less if stock is low).
        """
        available = self.stock.get(resource, 0)
        consumed = min(available, amount)
        self.stock[resource] = available - consumed
        return consumed

    def to_dict(self) -> Dict[str, int]:
        return dict(self.stock)

    @classmethod
    def from_biome_config(cls, biome: str, config: dict) -> "ResourcePool":
        """Build a ResourcePool from the world_config biome sections."""
        capacity_cfg = config["resources"]["capacity"].get(biome, {})
        capacities = {r: int(capacity_cfg.get(r, 0)) for r in RESOURCE_TYPES}
        return cls(capacities)
