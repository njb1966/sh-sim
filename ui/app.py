"""
SH-Sim Streamlit dashboard — Phase 4 Creator Interface.

Run with:
    streamlit run ui/app.py

Architecture:
  - Simulation runs in a background daemon thread.
  - UI thread reads from in-memory world state under a shared lock.
  - st.session_state persists World, AgentScheduler, and thread across reruns.
  - Auto-rerender while simulation is running via st.rerun() at page bottom.
"""

import sys
import threading
import time
from pathlib import Path

import streamlit as st

# Ensure project root is on sys.path when run from ui/ or project root
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.world import World
from agents.scheduler import AgentScheduler
from ui.map_view import build_map_figure
from ui.controls import (
    render_sim_controls,
    render_inject_event,
    render_agent_inspector,
    render_event_log,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG_PATH = str(ROOT / "config" / "world_config.yaml")
DB_PATH     = str(ROOT / "data"   / "world.db")
AGENT_COUNT = 50
LLM_COUNT   = 5
REFRESH_INTERVAL = 0.25   # seconds between UI refreshes while running


# ---------------------------------------------------------------------------
# Simulation background thread
# ---------------------------------------------------------------------------

def _sim_loop(
    world: World,
    scheduler: AgentScheduler,
    lock: threading.Lock,
    stop_event: threading.Event,
    state: dict,
) -> None:
    """
    Tick loop that runs in a daemon thread.
    Reads tick_duration from `state` each iteration so the UI can adjust speed live.
    """
    while not stop_event.is_set():
        if state.get("running", False):
            with lock:
                world.tick(scheduler=scheduler)
            # Save periodically without holding lock (DB is the backup)
            if world.current_tick % 50 == 0:
                world._save_state()
                scheduler._persist_all()

        tick_dur = state.get("tick_duration", 0.05)
        time.sleep(max(tick_dur, 0.01))   # min 10ms to avoid pegging CPU


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def _init_session() -> None:
    """Build World + AgentScheduler once per browser session."""
    if "world" in st.session_state:
        return

    world     = World(config_path=CONFIG_PATH, db_path=DB_PATH)
    scheduler = AgentScheduler(world)
    scheduler.spawn_agents(AGENT_COUNT, llm_count=LLM_COUNT)

    lock      = threading.Lock()
    stop_evt  = threading.Event()
    sim_state = {"running": False, "tick_duration": 0.05, "hands_off": False}

    thread = threading.Thread(
        target=_sim_loop,
        args=(world, scheduler, lock, stop_evt, sim_state),
        daemon=True,
        name="sim-loop",
    )
    thread.start()

    st.session_state.world      = world
    st.session_state.scheduler  = scheduler
    st.session_state.lock       = lock
    st.session_state.stop_evt   = stop_evt
    st.session_state.sim_state  = sim_state
    st.session_state.thread     = thread
    st.session_state.overlay    = "biome"


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="SH-Sim",
        page_icon="🌐",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session()

    world     = st.session_state.world
    scheduler = st.session_state.scheduler
    lock      = st.session_state.lock
    sim_state = st.session_state.sim_state

    # ------------------------------------------------------------------
    # Sidebar — controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.title("SH-Sim")
        st.caption(f"World {world.config['world']['grid_width']}×"
                   f"{world.config['world']['grid_height']} | "
                   f"Seed {world.config['world']['seed']}")

        st.markdown("---")
        st.markdown("#### Simulation")

        updates = render_sim_controls(sim_state)
        sim_state.update(updates)

        st.markdown("---")
        st.markdown("#### Map overlay")
        overlay = st.radio(
            "Overlay",
            ["biome", "food", "water", "render_status"],
            horizontal=True,
            label_visibility="collapsed",
        )
        st.session_state.overlay = overlay

        st.markdown("---")
        render_inject_event(world, sim_state.get("hands_off", False), lock=lock)

        st.markdown("---")
        render_agent_inspector(world, scheduler, lock=lock)

    # ------------------------------------------------------------------
    # Main area — map + event log
    # ------------------------------------------------------------------
    with lock:
        fig = build_map_figure(
            world,
            scheduler=scheduler,
            overlay=st.session_state.overlay,
        )
        tick = world.current_tick
        alive = scheduler.living_count()
        dead  = scheduler.dead_count()
        rendered = world.rendered_count()

    col_t, col_a, col_d, col_r = st.columns(4)
    col_t.metric("Tick",            tick)
    col_a.metric("Agents alive",    alive)
    col_d.metric("Agents dead",     dead)
    col_r.metric("Regions rendered", rendered)

    st.plotly_chart(fig, use_container_width=True)

    render_event_log(world, n=15)

    # ------------------------------------------------------------------
    # Auto-rerun while simulation is running
    # ------------------------------------------------------------------
    if sim_state.get("running", False):
        time.sleep(REFRESH_INTERVAL)
        st.rerun()


if __name__ == "__main__":
    main()
