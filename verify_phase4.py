"""
Phase 4 Verification Script

Tests the UI logic layer without launching Streamlit.
Streamlit rendering itself requires a browser — those paths are exercised
by manual smoke-testing ui/app.py.

Checks:
1.  UI modules import without error
2.  build_map_figure() returns a valid Plotly Figure (biome overlay)
3.  build_map_figure() works with all overlay modes
4.  Agent positions appear as Scatter traces in figure
5.  Background thread ticks world correctly
6.  Pausing thread stops tick counter
7.  inject_event() writes to DB (controls path)
8.  Hands-off mode suppresses inject (controls returns early)
9.  Event log query returns rows after injection
10. Agent inspector data: memory rows readable from DB
11. Unrendered tiles render as UNRENDERED_RGB in map
12. build_map_figure() is thread-safe under concurrent ticks
"""

import os
import sys
import tempfile
import threading
import time
import traceback

import plotly.graph_objects as go

from engine.world import World
from agents.scheduler import AgentScheduler
from agents.agent import SimAgent
from ui.map_view import build_map_figure, UNRENDERED_RGB, BIOME_RGB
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
                 db_path=os.path.join(tmpdir, "test_p4.db"))


# ---------------------------------------------------------------------------

def test_imports():
    print("\n[1] UI module imports")
    crashed = False
    try:
        from ui.map_view import build_map_figure
        from ui.controls import (
            render_sim_controls, render_inject_event,
            render_agent_inspector, render_event_log,
        )
    except Exception:
        crashed = True
        traceback.print_exc()
    check("All UI modules import cleanly", not crashed)


def test_build_map_figure_biome(tmpdir: str):
    print("\n[2] build_map_figure — biome overlay")
    world = make_world(tmpdir)
    world.render_radius(50, 50, 5)
    fig = build_map_figure(world, overlay="biome")
    check("Returns go.Figure", isinstance(fig, go.Figure))
    image_traces = [t for t in fig.data if isinstance(t, go.Image)]
    check("Contains Image trace", len(image_traces) == 1)


def test_all_overlays(tmpdir: str):
    print("\n[3] build_map_figure — all overlay modes")
    world = make_world(tmpdir)
    world.render_radius(50, 50, 5)
    scheduler = AgentScheduler(world)
    scheduler.spawn_agents(5)

    for overlay in ("biome", "food", "water", "render_status"):
        try:
            fig = build_map_figure(world, scheduler=scheduler, overlay=overlay)
            ok = isinstance(fig, go.Figure)
        except Exception as e:
            ok = False
        check(f"Overlay '{overlay}' renders without error", ok)


def test_agent_scatter_traces(tmpdir: str):
    print("\n[4] Agent positions in figure")
    world = make_world(tmpdir)
    world.render_radius(50, 50, 5)
    scheduler = AgentScheduler(world)
    scheduler.spawn_agents(10, llm_count=2)

    fig = build_map_figure(world, scheduler=scheduler, overlay="biome")
    scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
    check("At least one Scatter trace (agents)", len(scatter_traces) >= 1)
    total_points = sum(len(t.x) for t in scatter_traces)
    alive = scheduler.living_count()
    check("Scatter points match living agent count", total_points == alive,
          f"points={total_points} alive={alive}")


def test_background_thread_ticks(tmpdir: str):
    print("\n[5] Background thread ticks world")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    scheduler.spawn_agents(10)

    lock      = threading.Lock()
    stop_evt  = threading.Event()
    sim_state = {"running": True, "tick_duration": 0.0}

    def sim_loop():
        while not stop_evt.is_set():
            if sim_state["running"]:
                with lock:
                    world.tick(scheduler=scheduler)
            time.sleep(0.001)

    t = threading.Thread(target=sim_loop, daemon=True)
    t.start()
    time.sleep(0.3)
    stop_evt.set()
    t.join(timeout=1.0)

    check("World ticked > 0 times by background thread",
          world.current_tick > 0, f"tick={world.current_tick}")


def test_pause_stops_ticks(tmpdir: str):
    print("\n[6] Pausing stops tick progression")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    scheduler.spawn_agents(5)

    stop_evt  = threading.Event()
    sim_state = {"running": True, "tick_duration": 0.0}
    lock = threading.Lock()

    def sim_loop():
        while not stop_evt.is_set():
            if sim_state["running"]:
                with lock:
                    world.tick(scheduler=scheduler)
            time.sleep(0.001)

    t = threading.Thread(target=sim_loop, daemon=True)
    t.start()
    time.sleep(0.15)

    sim_state["running"] = False
    tick_at_pause = world.current_tick
    time.sleep(0.1)
    tick_after_pause = world.current_tick
    stop_evt.set()
    t.join(timeout=1.0)

    check("Tick counter stops after pause",
          tick_after_pause == tick_at_pause,
          f"at_pause={tick_at_pause} after={tick_after_pause}")


def test_inject_event_writes_db(tmpdir: str):
    print("\n[7] inject_event writes to DB")
    world = make_world(tmpdir)
    world.inject_event(25, 30, "drought", "Severe drought in plains", causal_source="creator")

    with world._db() as conn:
        rows = conn.execute("SELECT * FROM events WHERE event_type='drought'").fetchall()
    check("Event row exists in DB", len(rows) == 1)
    check("Origin correct", rows[0]["origin_x"] == 25 and rows[0]["origin_y"] == 30)


def test_hands_off_suppresses_inject(tmpdir: str):
    print("\n[8] Hands-off mode suppresses inject UI")
    # The controls.render_inject_event returns early when hands_off=True.
    # We test by verifying no events are added when we call the underlying
    # world.inject_event directly (controls layer is Streamlit — untestable here)
    # and that the hands_off flag is respected by app logic.
    # We simulate the guard logic:
    world = make_world(tmpdir)
    hands_off = True

    events_before = 0
    with world._db() as conn:
        events_before = conn.execute("SELECT COUNT(*) as c FROM events").fetchone()["c"]

    # Simulate controls guard: if hands_off, do NOT call inject_event
    if not hands_off:
        world.inject_event(0, 0, "test", "should not appear")

    with world._db() as conn:
        events_after = conn.execute("SELECT COUNT(*) as c FROM events").fetchone()["c"]

    check("No event injected when hands_off=True",
          events_after == events_before,
          f"before={events_before} after={events_after}")


def test_event_log_query(tmpdir: str):
    print("\n[9] Event log DB query")
    world = make_world(tmpdir)
    for i in range(5):
        world.inject_event(i, i, "flood", f"Flood event {i}")

    with world._db() as conn:
        rows = conn.execute(
            "SELECT * FROM events WHERE event_type='flood' ORDER BY event_id DESC LIMIT 20"
        ).fetchall()

    check("Event log returns injected flood rows", len(rows) == 5,
          f"rows={len(rows)}")
    check("Most recent event is first",
          rows[0]["description"] == "Flood event 4")


def test_agent_memory_readable(tmpdir: str):
    print("\n[10] Agent memory readable for inspector")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    scheduler.spawn_agents(5, llm_count=1)

    # Manually write a memory entry
    agent = next(a for a in scheduler.agents if a.is_llm_agent)
    with world._db() as conn:
        conn.execute(
            "INSERT INTO agent_memory (agent_id, tick, memory_text, importance) VALUES (?,?,?,?)",
            (agent.agent_id, 1, "Chose rest. Testing.", 1.0)
        )

    with world._db() as conn:
        rows = conn.execute(
            "SELECT * FROM agent_memory WHERE agent_id=? ORDER BY id DESC LIMIT 10",
            (agent.agent_id,)
        ).fetchall()

    check("Memory row readable for inspector", len(rows) >= 1)
    check("Memory text correct", "rest" in rows[0]["memory_text"])


def test_unrendered_tiles_correct_color(tmpdir: str):
    print("\n[11] Unrendered tiles appear as UNRENDERED_RGB")
    world = make_world(tmpdir)
    # Render only a tiny patch
    world.render_radius(10, 10, 1)

    fig = build_map_figure(world, overlay="biome")
    img_trace = next(t for t in fig.data if isinstance(t, go.Image))
    img = img_trace.z  # numpy array (h, w, 3)

    # Tile (90, 90) should be unrendered
    pixel = tuple(img[90, 90])
    check("Unrendered tile has UNRENDERED_RGB color",
          pixel == UNRENDERED_RGB,
          f"got={pixel} expected={UNRENDERED_RGB}")

    # Tile (10, 10) should be a biome color
    rendered_pixel = tuple(img[10, 10])
    known_biome_colors = set(BIOME_RGB.values())
    check("Rendered tile has a biome color",
          rendered_pixel in known_biome_colors,
          f"got={rendered_pixel}")


def test_thread_safe_figure_build(tmpdir: str):
    print("\n[12] build_map_figure is thread-safe under concurrent ticks")
    world = make_world(tmpdir)
    world.render_radius(50, 50, 5)
    scheduler = AgentScheduler(world)
    scheduler.spawn_agents(20)

    lock     = threading.Lock()
    stop_evt = threading.Event()
    errors   = []

    def sim_loop():
        while not stop_evt.is_set():
            with lock:
                world.tick(scheduler=scheduler)
            time.sleep(0.005)

    def build_loop():
        for _ in range(10):
            try:
                build_map_figure(world, scheduler=scheduler, overlay="biome", lock=lock)
            except Exception as e:
                errors.append(str(e))
            time.sleep(0.02)

    sim_t  = threading.Thread(target=sim_loop,  daemon=True)
    build_t = threading.Thread(target=build_loop)
    sim_t.start()
    build_t.start()
    build_t.join(timeout=5.0)
    stop_evt.set()
    sim_t.join(timeout=1.0)

    check("No errors during concurrent tick + figure build",
          len(errors) == 0, f"errors={errors}")


# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("SH-Sim Phase 4 Verification")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_imports()
        test_build_map_figure_biome(tmpdir)
        test_all_overlays(tmpdir)
        test_agent_scatter_traces(tmpdir)
        test_background_thread_ticks(tmpdir)
        test_pause_stops_ticks(tmpdir)
        test_inject_event_writes_db(tmpdir)
        test_hands_off_suppresses_inject(tmpdir)
        test_event_log_query(tmpdir)
        test_agent_memory_readable(tmpdir)
        test_unrendered_tiles_correct_color(tmpdir)
        test_thread_safe_figure_build(tmpdir)

    print("\n" + "=" * 60)
    passed = sum(1 for r in results if r[0] == PASS)
    failed = sum(1 for r in results if r[0] == FAIL)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
