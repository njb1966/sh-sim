"""
Phase 1 Verification Script

Checks:
1. 10,000 ticks run without errors
2. Region consistency holds (rendered regions have valid resource levels)
3. Unrendered regions remain seed-only (no resource state)
4. LOD: rendering is idempotent, resources persist after re-render calls
5. Regeneration does not exceed capacity
6. DB schema initializes correctly
7. State restores correctly across a simulated restart
"""

import os
import sys
import tempfile
import traceback

import yaml

from engine.world import World
from renderer.biomes import validate_resource_levels
from engine.resources import RESOURCE_TYPES


PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []


def check(label: str, condition: bool, detail: str = "") -> None:
    status = PASS if condition else FAIL
    results.append((status, label, detail))
    print(f"  {status}  {label}" + (f"  [{detail}]" if detail else ""))


def make_world(tmpdir: str) -> World:
    config_path = "config/world_config.yaml"
    db_path = os.path.join(tmpdir, "test_world.db")
    return World(config_path=config_path, db_path=db_path)


def test_10k_ticks(tmpdir: str) -> None:
    print("\n[1] 10,000 tick stability")
    try:
        world = make_world(tmpdir)
        # Render a 7×7 patch so regeneration logic is exercised
        cx, cy = world.config["world"]["grid_width"] // 2, world.config["world"]["grid_height"] // 2
        world.render_radius(cx, cy, 3)
        world.run(ticks=10_000, save_interval=1000, verbose=False)
        check("Completed 10,000 ticks", True, f"end tick={world.current_tick}")
    except Exception:
        check("Completed 10,000 ticks", False, traceback.format_exc().splitlines()[-1])


def test_region_consistency(tmpdir: str) -> None:
    print("\n[2] Region consistency")
    world = make_world(tmpdir)
    world.render_radius(10, 10, 5)
    world.run(ticks=500)

    with world._db() as conn:
        rows = conn.execute("SELECT * FROM regions WHERE rendered = 1").fetchall()

    with open("config/world_config.yaml") as f:
        config = yaml.safe_load(f)

    valid_count = 0
    invalid_count = 0
    for row in rows:
        stock = {r: row[r] for r in RESOURCE_TYPES if row[r] is not None}
        if validate_resource_levels(row["biome"], stock, config):
            valid_count += 1
        else:
            invalid_count += 1

    check(
        "All rendered regions have valid resource levels",
        invalid_count == 0,
        f"valid={valid_count}, invalid={invalid_count}",
    )


def test_unrendered_are_seed_only(tmpdir: str) -> None:
    print("\n[3] Unrendered regions are seed-only")
    world = make_world(tmpdir)
    # Render only a 3×3 patch
    world.render_radius(5, 5, 1)
    world.run(ticks=100)

    # Pick a region well outside the rendered area
    region = world.region_at(90, 90)
    check("Unrendered region has no ResourcePool", region is not None and region.resources is None)
    check("Unrendered region is not rendered", region is not None and not region.rendered)


def test_lod_idempotent(tmpdir: str) -> None:
    print("\n[4] LOD idempotency")
    world = make_world(tmpdir)
    world.render_region(20, 20)
    stock_after_first = dict(world.grid[(20, 20)].resources.stock)

    # Call render again — should not reset resources
    world.render_region(20, 20)
    stock_after_second = dict(world.grid[(20, 20)].resources.stock)

    check(
        "Re-rendering does not reset resource state",
        stock_after_first == stock_after_second,
        str(stock_after_first),
    )


def test_regen_within_capacity(tmpdir: str) -> None:
    print("\n[5] Regeneration does not exceed capacity")
    world = make_world(tmpdir)
    world.render_radius(50, 50, 4)
    world.run(ticks=2000)

    with open("config/world_config.yaml") as f:
        config = yaml.safe_load(f)

    violations = 0
    for coord in world._rendered_coords:
        region = world.grid[coord]
        if region.resources:
            for r in RESOURCE_TYPES:
                cap = region.resources.capacity[r]
                stock = region.resources.stock[r]
                if stock > cap:
                    violations += 1

    check("No resource exceeds capacity after 2,000 ticks", violations == 0,
          f"violations={violations}")


def test_db_schema(tmpdir: str) -> None:
    print("\n[6] SQLite schema")
    world = make_world(tmpdir)
    with world._db() as conn:
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    required = {"regions", "agents", "agent_memory", "events", "world_state"}
    check("All required tables exist", required.issubset(tables),
          f"found={tables}")


def test_state_restore(tmpdir: str) -> None:
    print("\n[7] State restore across restart")
    db_path = os.path.join(tmpdir, "restore_test.db")

    # Session A
    world_a = World(config_path="config/world_config.yaml", db_path=db_path)
    world_a.render_radius(30, 30, 2)
    world_a.run(ticks=300)
    tick_a = world_a.current_tick
    rendered_a = world_a.rendered_count()
    # Sample one region's stock
    sample_coord = (30, 30)
    stock_a = dict(world_a.grid[sample_coord].resources.stock)

    # Session B — fresh object, same DB
    world_b = World(config_path="config/world_config.yaml", db_path=db_path)
    tick_b = world_b.current_tick
    rendered_b = world_b.rendered_count()
    stock_b = dict(world_b.grid[sample_coord].resources.stock)

    check("Tick counter restored", tick_a == tick_b, f"saved={tick_a} restored={tick_b}")
    check("Rendered count restored", rendered_a == rendered_b,
          f"saved={rendered_a} restored={rendered_b}")
    check("Resource stock restored", stock_a == stock_b,
          f"saved={stock_a} restored={stock_b}")


def main() -> None:
    print("=" * 60)
    print("SH-Sim Phase 1 Verification")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_10k_ticks(tmpdir)
        test_region_consistency(tmpdir)
        test_unrendered_are_seed_only(tmpdir)
        test_lod_idempotent(tmpdir)
        test_regen_within_capacity(tmpdir)
        test_db_schema(tmpdir)
        test_state_restore(tmpdir)

    print("\n" + "=" * 60)
    passed = sum(1 for r in results if r[0] == PASS)
    failed = sum(1 for r in results if r[0] == FAIL)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
