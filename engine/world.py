"""
World Engine — grid, tick loop, LOD manager, SQLite schema.

Simulation Hypothesis constraints enforced here:
- Regions do not exist computationally until rendered. Unrendered regions
  are a (seed, biome) pair only — no resources, no tick processing.
- Time is discrete ticks. No continuous state.
- Events propagate at bounded speed (see physics.py).
- Nothing is computed until something needs it.
"""

from __future__ import annotations

import hashlib
import random
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import yaml

from engine.physics import PhysicsConstants, PropagatingEvent
from engine.resources import ResourcePool, RESOURCE_TYPES
from renderer.region import instantiate_region


# ---------------------------------------------------------------------------
# Region
# ---------------------------------------------------------------------------

class Region:
    """
    A single tile in the world grid.

    Before rendering: holds only (x, y, seed, biome). No resource state.
    After rendering:  full ResourcePool allocated, resources tick each cycle.
    """

    def __init__(self, x: int, y: int, seed: int, biome: str):
        self.x = x
        self.y = y
        self.seed = seed
        self.biome = biome
        self.rendered: bool = False
        self.resources: Optional[ResourcePool] = None
        self.last_updated_tick: int = 0

    def render(self, config: dict, tick: int) -> None:
        """Instantiate this region: allocate resources, mark rendered."""
        if self.rendered:
            return
        self.resources = instantiate_region(self.x, self.y, self.seed, self.biome, config, tick)
        self.rendered = True
        self.last_updated_tick = tick

    def tick(self, config: dict, current_tick: int) -> None:
        """Advance one tick. No-op if not yet rendered."""
        if not self.rendered or self.resources is None:
            return
        regen_rates = config["resources"]["regen_rate"].get(self.biome, {})
        self.resources.regenerate(regen_rates)
        self.last_updated_tick = current_tick

    def to_row(self) -> tuple:
        """Serialize to a DB row tuple matching the regions table schema."""
        stock = self.resources.to_dict() if self.resources else {r: None for r in RESOURCE_TYPES}
        return (
            self.x,
            self.y,
            self.seed,
            self.biome,
            1 if self.rendered else 0,
            stock.get("food"),
            stock.get("water"),
            stock.get("wood"),
            stock.get("stone"),
            self.last_updated_tick,
        )


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------

BIOME_LIST = ("plains", "forest", "desert", "mountain", "wetland")


class World:
    """
    The world grid and tick engine.

    Grid is WIDTH × HEIGHT integer tiles.
    Biome assignment uses a seeded PRNG so results are deterministic and
    reproducible given the same seed — unrendered regions can be
    re-derived without persisting them.
    """

    def __init__(self, config_path: str = "config/world_config.yaml", db_path: str = "data/world.db"):
        self.config_path = Path(config_path)
        self.db_path = Path(db_path)
        self.config: dict = {}
        self.grid: Dict[Tuple[int, int], Region] = {}
        self.physics: PhysicsConstants = PhysicsConstants()
        self.current_tick: int = 0
        self.events: List[PropagatingEvent] = []
        self._event_id_counter: int = 0
        self._rendered_coords: Set[Tuple[int, int]] = set()
        # Spatial agent index: tile → list of SimAgent
        self._agent_index: Dict[Tuple[int, int], List] = {}
        # agent_id → SimAgent
        self._agents: Dict[str, object] = {}

        self._load_config()
        self._init_grid()
        self._init_db()
        self._restore_state()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _load_config(self) -> None:
        with open(self.config_path) as f:
            self.config = yaml.safe_load(f)

        pc = self.config.get("physics", {})
        self.physics = PhysicsConstants(
            event_propagation_speed=pc.get("event_propagation_speed", 3),
            climate_volatility=pc.get("climate_volatility", 0.1),
        )

    def _biome_for_tile(self, x: int, y: int) -> str:
        """
        Deterministic biome assignment for tile (x, y) using world seed.
        This is a pure function — no state required. Unrendered regions
        can always be re-derived from the same seed.
        """
        world_seed = self.config["world"]["seed"]
        # Mix tile coords with world seed for per-tile determinism
        tile_hash = int(hashlib.md5(f"{world_seed}:{x}:{y}".encode()).hexdigest(), 16)
        rng = random.Random(tile_hash)
        weights = [self.config["biomes"]["weights"].get(b, 0.0) for b in BIOME_LIST]
        return rng.choices(BIOME_LIST, weights=weights, k=1)[0]

    def _region_seed(self, x: int, y: int) -> int:
        """Deterministic per-tile seed derived from world seed."""
        world_seed = self.config["world"]["seed"]
        h = hashlib.md5(f"rseed:{world_seed}:{x}:{y}".encode()).hexdigest()
        return int(h[:8], 16)

    def _init_grid(self) -> None:
        """Populate the grid with unrendered Region stubs."""
        width = self.config["world"]["grid_width"]
        height = self.config["world"]["grid_height"]
        for y in range(height):
            for x in range(width):
                biome = self._biome_for_tile(x, y)
                seed = self._region_seed(x, y)
                self.grid[(x, y)] = Region(x, y, seed, biome)

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Create SQLite schema if it does not already exist. Never recreate."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS regions (
                    x               INTEGER NOT NULL,
                    y               INTEGER NOT NULL,
                    seed            INTEGER NOT NULL,
                    biome           TEXT NOT NULL,
                    rendered        INTEGER NOT NULL DEFAULT 0,
                    food            INTEGER,
                    water           INTEGER,
                    wood            INTEGER,
                    stone           INTEGER,
                    last_updated_tick INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (x, y)
                );

                CREATE TABLE IF NOT EXISTS agents (
                    agent_id        TEXT PRIMARY KEY,
                    x               INTEGER NOT NULL,
                    y               INTEGER NOT NULL,
                    needs_json      TEXT NOT NULL DEFAULT '{}',
                    personality_seed INTEGER NOT NULL DEFAULT 0,
                    faction         TEXT,
                    status          TEXT NOT NULL DEFAULT 'alive'
                );

                CREATE TABLE IF NOT EXISTS agent_memory (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id        TEXT NOT NULL,
                    tick            INTEGER NOT NULL,
                    memory_text     TEXT NOT NULL,
                    importance      REAL NOT NULL DEFAULT 1.0
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    tick            INTEGER NOT NULL,
                    origin_x        INTEGER NOT NULL,
                    origin_y        INTEGER NOT NULL,
                    event_type      TEXT NOT NULL,
                    description     TEXT NOT NULL,
                    causal_source   TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS world_state (
                    key             TEXT PRIMARY KEY,
                    value           TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_relations (
                    agent_a         TEXT NOT NULL,
                    agent_b         TEXT NOT NULL,
                    trade_count     INTEGER NOT NULL DEFAULT 0,
                    confront_count  INTEGER NOT NULL DEFAULT 0,
                    flee_count      INTEGER NOT NULL DEFAULT 0,
                    last_tick       INTEGER NOT NULL DEFAULT 0,
                    affinity_score  REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (agent_a, agent_b)
                );
            """)

    def _db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------
    # State persistence / restoration
    # ------------------------------------------------------------------

    def _restore_state(self) -> None:
        """Load previously rendered region state and current tick from DB."""
        with self._db() as conn:
            # Restore tick counter
            row = conn.execute(
                "SELECT value FROM world_state WHERE key = 'current_tick'"
            ).fetchone()
            if row:
                self.current_tick = int(row["value"])

            # Restore rendered regions
            for row in conn.execute("SELECT * FROM regions WHERE rendered = 1"):
                coord = (row["x"], row["y"])
                if coord in self.grid:
                    region = self.grid[coord]
                    region.rendered = True
                    region.last_updated_tick = row["last_updated_tick"]
                    region.resources = ResourcePool(
                        capacities={
                            r: self.config["resources"]["capacity"]
                                     .get(region.biome, {}).get(r, 0)
                            for r in RESOURCE_TYPES
                        },
                        current={
                            "food":  row["food"]  or 0,
                            "water": row["water"] or 0,
                            "wood":  row["wood"]  or 0,
                            "stone": row["stone"] or 0,
                        }
                    )
                    self._rendered_coords.add(coord)

            # Restore event id counter
            row = conn.execute("SELECT MAX(event_id) AS mx FROM events").fetchone()
            if row and row["mx"] is not None:
                self._event_id_counter = int(row["mx"])

    def _save_state(self) -> None:
        """Persist world state to SQLite."""
        with self._db() as conn:
            # Upsert current tick
            conn.execute(
                "INSERT OR REPLACE INTO world_state (key, value) VALUES ('current_tick', ?)",
                (str(self.current_tick),)
            )

            # Upsert rendered regions (batch)
            rendered = [
                self.grid[coord].to_row()
                for coord in self._rendered_coords
            ]
            if rendered:
                conn.executemany(
                    """INSERT OR REPLACE INTO regions
                       (x, y, seed, biome, rendered, food, water, wood, stone, last_updated_tick)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    rendered,
                )

    # ------------------------------------------------------------------
    # LOD — Observer-dependent rendering
    # ------------------------------------------------------------------

    def render_region(self, x: int, y: int) -> None:
        """
        Instantiate a region. Called when an observer's perception radius
        intersects this tile. Idempotent — safe to call on already-rendered tiles.
        """
        coord = (x, y)
        if coord not in self.grid:
            return
        region = self.grid[coord]
        if not region.rendered:
            region.render(self.config, self.current_tick)
            self._rendered_coords.add(coord)

    def render_radius(self, cx: int, cy: int, radius: int) -> None:
        """Render all tiles within Chebyshev distance `radius` of (cx, cy)."""
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                self.render_region(cx + dx, cy + dy)

    # ------------------------------------------------------------------
    # Event system
    # ------------------------------------------------------------------

    def inject_event(
        self,
        x: int,
        y: int,
        event_type: str,
        description: str,
        causal_source: str = "creator",
    ) -> PropagatingEvent:
        """Register a world event originating at (x, y)."""
        self._event_id_counter += 1
        evt = PropagatingEvent(
            event_id=self._event_id_counter,
            origin=(x, y),
            event_type=event_type,
            description=description,
            tick_born=self.current_tick,
            causal_source=causal_source,
        )
        self.events.append(evt)
        with self._db() as conn:
            conn.execute(
                """INSERT INTO events (event_id, tick, origin_x, origin_y, event_type, description, causal_source)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (evt.event_id, self.current_tick, x, y, event_type, description, causal_source),
            )
        return evt

    # ------------------------------------------------------------------
    # Agent spatial index
    # ------------------------------------------------------------------

    def register_agent(self, agent) -> None:
        coord = (agent.x, agent.y)
        if coord not in self._agent_index:
            self._agent_index[coord] = []
        self._agent_index[coord].append(agent)
        self._agents[agent.agent_id] = agent

    def deregister_agent(self, agent_id: str) -> None:
        agent = self._agents.get(agent_id)
        if agent is None:
            return
        coord = (agent.x, agent.y)
        bucket = self._agent_index.get(coord, [])
        self._agent_index[coord] = [a for a in bucket if a.agent_id != agent_id]
        # Note: do NOT remove from self._agents — dead agents stay for queries/stats

    def agents_at(self, x: int, y: int) -> list:
        return list(self._agent_index.get((x, y), []))

    def agents_in_radius(self, cx: int, cy: int, radius: int, exclude: str = "") -> list:
        """Return all agents within Chebyshev distance `radius`, excluding `exclude`."""
        result = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for agent in self._agent_index.get((cx + dx, cy + dy), []):
                    if agent.agent_id != exclude and agent.status == "alive":
                        result.append(agent)
        return result

    # ------------------------------------------------------------------
    # Social graph — interaction recording and faction emergence
    # ------------------------------------------------------------------

    def record_interaction(self, agent_a_id: str, agent_b_id: str, interaction_type: str) -> None:
        """
        Record a pairwise interaction for affinity tracking and faction emergence.
        Canonical key: (min, max) of the two IDs.
        interaction_type: "trade" | "confront" | "flee"
        """
        a, b = min(agent_a_id, agent_b_id), max(agent_a_id, agent_b_id)
        affinity_delta = {"trade": 1.0, "confront": -0.5, "flee": -0.25}.get(interaction_type, 0.0)
        col = {"trade": "trade_count", "confront": "confront_count", "flee": "flee_count"}.get(
            interaction_type, "trade_count"
        )
        with self._db() as conn:
            conn.execute(
                """INSERT INTO agent_relations (agent_a, agent_b, last_tick, affinity_score)
                   VALUES (?, ?, ?, 0.0)
                   ON CONFLICT(agent_a, agent_b) DO NOTHING""",
                (a, b, self.current_tick),
            )
            conn.execute(
                f"""UPDATE agent_relations
                    SET {col} = {col} + 1,
                        affinity_score = affinity_score + ?,
                        last_tick = ?
                    WHERE agent_a = ? AND agent_b = ?""",
                (affinity_delta, self.current_tick, a, b),
            )

    def update_factions(self) -> None:
        """
        Re-cluster living agents into factions based on pairwise affinity.
        Runs every FACTION_UPDATE_INTERVAL ticks.

        Algorithm:
          - Read all agent_relations with affinity_score >= AFFINITY_THRESHOLD
          - Build an undirected graph of positive-affinity pairs (living agents only)
          - BFS to find connected components (each component = one faction)
          - Faction name = lexicographically smallest agent_id in the component
          - Components of size 1 (loners) are unaffiliated (faction = None)
        """
        AFFINITY_THRESHOLD = 2.0

        living_ids = {aid for aid, a in self._agents.items() if a.status == "alive"}
        if not living_ids:
            return

        with self._db() as conn:
            rows = conn.execute(
                "SELECT agent_a, agent_b FROM agent_relations WHERE affinity_score >= ?",
                (AFFINITY_THRESHOLD,),
            ).fetchall()

        # Build adjacency restricted to living agents
        from collections import defaultdict, deque
        adj: dict = defaultdict(set)
        for row in rows:
            a, b = row["agent_a"], row["agent_b"]
            if a in living_ids and b in living_ids:
                adj[a].add(b)
                adj[b].add(a)

        # BFS connected components
        visited: set = set()
        faction_map: dict = {}   # agent_id → faction_name

        for start in living_ids:
            if start in visited or start not in adj:
                continue
            component: set = set()
            queue: deque = deque([start])
            while queue:
                node = queue.popleft()
                if node in visited:
                    continue
                visited.add(node)
                component.add(node)
                queue.extend(adj[node] - visited)

            if len(component) >= 2:
                founder = min(component)
                faction_name = f"faction_{founder}"
                for aid in component:
                    faction_map[aid] = faction_name

        # Update in-memory agents
        for aid, agent in self._agents.items():
            new_faction = faction_map.get(aid)
            agent.faction = new_faction

        # Bulk update DB
        with self._db() as conn:
            if faction_map:
                conn.executemany(
                    "UPDATE agents SET faction = ? WHERE agent_id = ?",
                    [(f, aid) for aid, f in faction_map.items()],
                )
            # Clear factions for agents not in any faction
            unfactioned = [aid for aid in living_ids if aid not in faction_map]
            if unfactioned:
                conn.execute(
                    "UPDATE agents SET faction = NULL WHERE agent_id IN ({})".format(
                        ",".join("?" * len(unfactioned))
                    ),
                    unfactioned,
                )

    # ------------------------------------------------------------------
    # Tick loop
    # ------------------------------------------------------------------

    FACTION_UPDATE_INTERVAL = 100  # ticks between faction re-clustering

    def tick(self, scheduler=None) -> None:
        """
        Advance the simulation by one discrete tick.
        If a scheduler is provided, agent steps are interleaved with world ticks.
        """
        self.current_tick += 1

        # Only rendered regions tick
        for coord in self._rendered_coords:
            self.grid[coord].tick(self.config, self.current_tick)

        # Agent step (if scheduler attached)
        if scheduler is not None:
            scheduler.step()

        # Periodic faction re-clustering
        if scheduler is not None and self.current_tick % self.FACTION_UPDATE_INTERVAL == 0:
            self.update_factions()

    def run(
        self,
        ticks: int,
        save_interval: int = 100,
        verbose: bool = False,
        scheduler=None,
    ) -> None:
        """
        Run the simulation for `ticks` ticks.
        Pass a scheduler to activate agents each tick.
        Persists state every `save_interval` ticks and at the end.
        """
        start_tick = self.current_tick
        end_tick = start_tick + ticks
        tick_duration = self.config.get("simulation", {}).get("tick_duration", 0.0)

        for _ in range(ticks):
            self.tick(scheduler=scheduler)

            if verbose and self.current_tick % 100 == 0:
                living = scheduler.living_count() if scheduler else "n/a"
                rendered = len(self._rendered_coords)
                print(
                    f"  Tick {self.current_tick}/{end_tick} | "
                    f"rendered: {rendered} | agents alive: {living}"
                )

            if self.current_tick % save_interval == 0:
                self._save_state()

            if tick_duration > 0:
                time.sleep(tick_duration)

        self._save_state()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def region_at(self, x: int, y: int) -> Optional[Region]:
        return self.grid.get((x, y))

    def rendered_count(self) -> int:
        return len(self._rendered_coords)

    def grid_size(self) -> Tuple[int, int]:
        return (
            self.config["world"]["grid_width"],
            self.config["world"]["grid_height"],
        )

    def stats(self, scheduler=None) -> dict:
        width, height = self.grid_size()
        d = {
            "tick": self.current_tick,
            "grid": f"{width}x{height}",
            "total_regions": width * height,
            "rendered_regions": self.rendered_count(),
            "active_events": len(self.events),
        }
        if scheduler is not None:
            d["agents_alive"] = scheduler.living_count()
            d["agents_dead"]  = scheduler.dead_count()
        return d
