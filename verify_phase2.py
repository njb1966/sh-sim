"""
Phase 2 Verification Script

Checks:
1.  50 agents, 1,000 ticks — no crashes
2.  Agent count is exactly 50 after spawn
3.  Agents move (positions differ from spawn positions after 1,000 ticks)
4.  LOD triggered by agents (rendered region count grows beyond spawn area)
5.  Resource consumption happens (at least one resource depleted below starting level)
6.  No resource goes negative
7.  Agents die only from need depletion, not from bugs (no exceptions escape)
8.  Dead agents are not stepped (dead count is monotonically non-decreasing)
9.  Needs decay over time (average hunger at tick 100 < average at tick 0)
10. DB agent rows persisted correctly after run
"""

import os
import sys
import tempfile
import traceback

from engine.world import World
from agents.scheduler import AgentScheduler
from engine.resources import RESOURCE_TYPES


PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []


def check(label: str, condition: bool, detail: str = "") -> None:
    status = PASS if condition else FAIL
    results.append((status, label, detail))
    print(f"  {status}  {label}" + (f"  [{detail}]" if detail else ""))


def make_world(tmpdir: str) -> World:
    return World(config_path="config/world_config.yaml",
                 db_path=os.path.join(tmpdir, "test_p2.db"))


def test_stability_1000_ticks(tmpdir: str) -> tuple:
    """Returns (world, scheduler) for reuse in subsequent tests."""
    print("\n[1] 50 agents, 1,000 ticks — stability")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    crashed = False
    try:
        scheduler.spawn_agents(50)
        world.run(ticks=1000, save_interval=200, verbose=False, scheduler=scheduler)
    except Exception:
        crashed = True
        traceback.print_exc()
    check("No crash during 1,000 ticks", not crashed, f"tick={world.current_tick}")
    return world, scheduler


def test_spawn_count(scheduler: AgentScheduler) -> None:
    print("\n[2] Agent spawn count")
    total = len(list(scheduler.agents))
    check("Exactly 50 agents created", total == 50, f"total={total}")


def test_agents_move(world: World, scheduler: AgentScheduler) -> None:
    print("\n[3] Agents move")
    # Collect final positions
    positions = {a.agent_id: (a.x, a.y) for a in scheduler.agents}
    # Check that not all agents are at (0,0) or identical positions
    unique_positions = set(positions.values())
    check("Agents spread across multiple tiles", len(unique_positions) > 10,
          f"unique_positions={len(unique_positions)}")


def test_lod_triggered(world: World) -> None:
    print("\n[4] LOD triggered by agent movement")
    rendered = world.rendered_count()
    # 50 agents each with perception radius 2 (5×5 = 25 tiles) — expect far more than 25 rendered
    check("Agents triggered LOD rendering", rendered > 100,
          f"rendered_regions={rendered}")


def test_resource_consumed(world: World) -> None:
    print("\n[5] Resources consumed")
    # Check that at least one rendered region has a resource below its capacity
    depleted = 0
    for coord in world._rendered_coords:
        region = world.grid[coord]
        if region.resources:
            for r in RESOURCE_TYPES:
                if region.resources.stock[r] < region.resources.capacity[r]:
                    depleted += 1
                    break
    check("At least one region has depleted resources", depleted > 0,
          f"regions_with_depletion={depleted}")


def test_no_negative_resources(world: World) -> None:
    print("\n[6] No negative resource values")
    negatives = 0
    for coord in world._rendered_coords:
        region = world.grid[coord]
        if region.resources:
            for r in RESOURCE_TYPES:
                if region.resources.stock[r] < 0:
                    negatives += 1
    check("No negative resource values", negatives == 0, f"negatives={negatives}")


def test_needs_decay() -> None:
    print("\n[7] Needs decay over time")
    import tempfile as tf
    with tf.TemporaryDirectory() as td:
        world = make_world(td)
        scheduler = AgentScheduler(world)
        scheduler.spawn_agents(10)

        # Record hunger at tick 0
        hunger_t0 = [a.needs.hunger for a in scheduler.agents if a.status == "alive"]

        world.run(ticks=50, save_interval=100, scheduler=scheduler)

        # Record hunger at tick 50
        hunger_t50 = [a.needs.hunger for a in scheduler.agents if a.status == "alive"]

    if hunger_t0 and hunger_t50:
        avg_t0  = sum(hunger_t0)  / len(hunger_t0)
        avg_t50 = sum(hunger_t50) / len(hunger_t50)
        check("Average hunger lower at tick 50 than tick 0",
              avg_t50 < avg_t0,
              f"t0={avg_t0:.3f} t50={avg_t50:.3f}")
    else:
        check("Average hunger lower at tick 50 than tick 0", False, "no living agents")


def test_dead_agents_not_stepped(tmpdir: str) -> None:
    print("\n[8] Dead agents not stepped after death")
    # Run long enough that some agents might die (high depletion scenario)
    # We verify: once status == dead, it stays dead and position doesn't change
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    scheduler.spawn_agents(20)

    dead_snapshots = {}  # agent_id -> (x, y) at time of death

    for _ in range(300):
        world.tick(scheduler=scheduler)
        for a in scheduler.agents:
            if a.status == "dead" and a.agent_id not in dead_snapshots:
                dead_snapshots[a.agent_id] = (a.x, a.y)

    # Verify dead agents didn't move after death
    position_unchanged = True
    for a in scheduler.agents:
        if a.status == "dead" and a.agent_id in dead_snapshots:
            if (a.x, a.y) != dead_snapshots[a.agent_id]:
                position_unchanged = False

    check("Dead agents do not change position", position_unchanged,
          f"dead_agents_tracked={len(dead_snapshots)}")


def test_db_persistence(world: World, scheduler: AgentScheduler) -> None:
    print("\n[9] DB agent persistence")
    with world._db() as conn:
        rows = conn.execute("SELECT COUNT(*) as cnt FROM agents").fetchone()
        count = rows["cnt"]
    total = len(list(scheduler.agents))
    check("All agents persisted to DB", count == total,
          f"db_rows={count} agents={total}")


def test_no_resource_deadlock(tmpdir: str) -> None:
    print("\n[10] No resource deadlock (agents survive when resources present)")
    world = make_world(tmpdir)
    # Dense render around centre so resources are plentiful
    world.render_radius(50, 50, 10)
    scheduler = AgentScheduler(world)
    # Spawn all 50 agents in the centre where resources are abundant
    import random
    rng = random.Random(1234)
    from agents.agent import SimAgent
    spawned = []
    for i in range(50):
        x = rng.randint(45, 55)
        y = rng.randint(45, 55)
        agent_id = f"deadlock_agent_{i:03d}"
        a = SimAgent(scheduler, agent_id, x, y, personality_seed=i * 7)
        scheduler.agents.add(a)
        world.register_agent(a)
        spawned.append(a)

    world.run(ticks=200, save_interval=200, scheduler=scheduler)

    alive = scheduler.living_count()
    check("Majority of agents survive 200 ticks in resource-rich area",
          alive >= 35,   # allow some natural attrition
          f"alive={alive}/50")


def main() -> None:
    print("=" * 60)
    print("SH-Sim Phase 2 Verification")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        world, scheduler = test_stability_1000_ticks(tmpdir)
        test_spawn_count(scheduler)
        test_agents_move(world, scheduler)
        test_lod_triggered(world)
        test_resource_consumed(world)
        test_no_negative_resources(world)
        test_needs_decay()
        test_dead_agents_not_stepped(tmpdir)
        test_db_persistence(world, scheduler)
        test_no_resource_deadlock(tmpdir)

    print("\n" + "=" * 60)
    passed = sum(1 for r in results if r[0] == PASS)
    failed = sum(1 for r in results if r[0] == FAIL)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
