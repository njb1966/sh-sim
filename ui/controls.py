"""
Creator intervention panel and agent inspector.

All functions receive the live world/scheduler objects and return via
Streamlit widgets. State mutations (inject_event, parameter changes)
acquire the provided lock before touching world state.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from typing import TYPE_CHECKING, Optional

import streamlit as st

if TYPE_CHECKING:
    from engine.world import World
    from agents.scheduler import AgentScheduler


# ---------------------------------------------------------------------------
# Simulation controls
# ---------------------------------------------------------------------------

def render_sim_controls(state: dict) -> dict:
    """
    Render run/pause, speed, and hands-off controls.

    Returns a dict of updated state values for the caller to apply.
    """
    updates: dict = {}

    col_run, col_hoff = st.columns(2)

    with col_run:
        if state["running"]:
            if st.button("⏸ Pause", use_container_width=True):
                updates["running"] = False
        else:
            if st.button("▶ Run", use_container_width=True):
                updates["running"] = True

    with col_hoff:
        new_hoff = st.toggle(
            "Hands-off mode",
            value=state.get("hands_off", False),
            help="Disables all creator input. Simulation runs autonomously.",
        )
        if new_hoff != state.get("hands_off", False):
            updates["hands_off"] = new_hoff

    tick_duration = st.slider(
        "Tick speed (s/tick)",
        min_value=0.0,
        max_value=2.0,
        value=state.get("tick_duration", 0.05),
        step=0.05,
        format="%.2f",
        help="Minimum real seconds between ticks. 0 = as fast as possible.",
    )
    if tick_duration != state.get("tick_duration"):
        updates["tick_duration"] = tick_duration

    return updates


# ---------------------------------------------------------------------------
# Inject event
# ---------------------------------------------------------------------------

def render_inject_event(world: "World", hands_off: bool, lock=None) -> None:
    """
    Creator event injection panel.
    Disabled entirely when hands-off mode is active.
    """
    st.markdown("#### Inject Event")

    if hands_off:
        st.info("Hands-off mode active — creator input disabled.")
        return

    w, h = world.grid_size()

    with st.form("inject_event_form", clear_on_submit=True):
        col_x, col_y = st.columns(2)
        with col_x:
            ex = st.number_input("X", min_value=0, max_value=w - 1, value=w // 2)
        with col_y:
            ey = st.number_input("Y", min_value=0, max_value=h - 1, value=h // 2)

        event_type = st.selectbox(
            "Event type",
            ["drought", "flood", "resource_drop", "plague", "migration", "custom"],
        )
        description = st.text_input("Description", placeholder="e.g. Severe drought hits the plains")

        submitted = st.form_submit_button("Inject", use_container_width=True)
        if submitted and description:
            ctx = lock if lock is not None else nullcontext()
            with ctx:
                world.inject_event(
                    x=int(ex),
                    y=int(ey),
                    event_type=event_type,
                    description=description,
                    causal_source="creator",
                )
            st.success(f"Event '{event_type}' injected at ({int(ex)}, {int(ey)})")


# ---------------------------------------------------------------------------
# Agent inspector
# ---------------------------------------------------------------------------

def render_agent_inspector(
    world: "World",
    scheduler: Optional["AgentScheduler"],
    lock=None,
) -> None:
    """Selectbox + detailed view for a chosen agent."""
    st.markdown("#### Agent Inspector")

    if scheduler is None:
        st.caption("No scheduler attached.")
        return

    ctx = lock if lock is not None else nullcontext()
    with ctx:
        agents = [a for a in scheduler.agents]

    if not agents:
        st.caption("No agents spawned.")
        return

    living  = [a for a in agents if a.status == "alive"]
    dead    = [a for a in agents if a.status == "dead"]
    st.caption(f"Alive: {len(living)} | Dead: {len(dead)}")

    options = {
        f"{'🔴' if a.is_llm_agent else '🔵'} {a.agent_id} "
        f"({'LLM' if a.is_llm_agent else 'rules'}) "
        f"— H:{a.needs.hunger:.2f} T:{a.needs.thirst:.2f}": a.agent_id
        for a in living
    }

    if not options:
        st.caption("All agents dead.")
        return

    selected_label = st.selectbox("Select agent", list(options.keys()), label_visibility="collapsed")
    selected_id = options[selected_label]

    with ctx:
        agent = next((a for a in agents if a.agent_id == selected_id), None)

    if agent is None:
        return

    # Needs bars
    needs = agent.needs.to_dict()
    for need, val in needs.items():
        color = "normal" if val > 0.4 else ("off" if val > 0.2 else "inverse")
        st.progress(val, text=f"{need.capitalize()}: {val:.2f}")

    st.markdown(f"**Position:** ({agent.x}, {agent.y}) | **Last action:** `{agent._last_action}`")
    st.markdown(f"**Faction:** {agent.faction or '—'} | **Type:** {'LLM' if agent.is_llm_agent else 'Rules'}")

    # Recent memory entries
    try:
        with world._db() as conn:
            rows = conn.execute(
                """SELECT tick, memory_text FROM agent_memory
                   WHERE agent_id = ? ORDER BY id DESC LIMIT 10""",
                (selected_id,),
            ).fetchall()
        if rows:
            st.markdown("**Recent memories:**")
            for row in rows:
                st.caption(f"[tick {row['tick']}] {row['memory_text']}")
        else:
            st.caption("No memory entries yet.")
    except Exception as exc:
        st.caption(f"Memory read error: {exc}")


# ---------------------------------------------------------------------------
# Event log
# ---------------------------------------------------------------------------

def render_event_log(world: "World", n: int = 20) -> None:
    """Display recent world events from the events table."""
    st.markdown("#### Event Log")
    try:
        with world._db() as conn:
            rows = conn.execute(
                """SELECT tick, origin_x, origin_y, event_type, description, causal_source
                   FROM events ORDER BY event_id DESC LIMIT ?""",
                (n,),
            ).fetchall()
    except Exception as exc:
        st.error(f"Event log read error: {exc}")
        return

    if not rows:
        st.caption("No events yet.")
        return

    for row in rows:
        st.markdown(
            f"**[{row['tick']}]** `{row['event_type']}` @ ({row['origin_x']},{row['origin_y']}) "
            f"— {row['description']} *(src: {row['causal_source']})*"
        )
