"""
Physics constants and event propagation rules.

Events travel at most EVENT_PROPAGATION_SPEED tiles per tick — this is the
speed-of-light proxy that prevents instant global effects and enables
natural parallelism.
"""

import math
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class PhysicsConstants:
    event_propagation_speed: int = 3  # max tiles per tick
    climate_volatility: float = 0.1


@dataclass
class PropagatingEvent:
    """An event that spreads outward from its origin at bounded speed."""
    event_id: int
    origin: Tuple[int, int]        # (x, y) tile where event originated
    event_type: str
    description: str
    tick_born: int
    causal_source: str = ""

    def radius_at_tick(self, current_tick: int, speed: int) -> int:
        """How far this event has propagated by current_tick."""
        return (current_tick - self.tick_born) * speed

    def has_reached(self, target: Tuple[int, int], current_tick: int, speed: int) -> bool:
        """True if the event wave has reached target by current_tick."""
        dx = target[0] - self.origin[0]
        dy = target[1] - self.origin[1]
        dist = math.ceil(math.sqrt(dx * dx + dy * dy))
        return dist <= self.radius_at_tick(current_tick, speed)


def propagation_frontier(
    origin: Tuple[int, int],
    tick_born: int,
    current_tick: int,
    speed: int,
    grid_width: int,
    grid_height: int,
) -> List[Tuple[int, int]]:
    """
    Return all tiles newly entered by an event's wave front this tick.
    (radius at current_tick) minus (radius at previous tick).
    """
    r_now = (current_tick - tick_born) * speed
    r_prev = r_now - speed

    tiles = []
    ox, oy = origin
    for dx in range(-r_now, r_now + 1):
        for dy in range(-r_now, r_now + 1):
            dist = math.ceil(math.sqrt(dx * dx + dy * dy))
            if r_prev < dist <= r_now:
                x, y = ox + dx, oy + dy
                if 0 <= x < grid_width and 0 <= y < grid_height:
                    tiles.append((x, y))
    return tiles
