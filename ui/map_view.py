"""
World grid visualization — Plotly heatmap with agent overlay.

Builds a Plotly Figure from current world state. Designed to be called
from the Streamlit UI thread while the simulation runs in background.

The lock parameter should always be passed when a background thread is
mutating world state concurrently.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Optional

import numpy as np
import plotly.graph_objects as go

if TYPE_CHECKING:
    from engine.world import World
    from agents.scheduler import AgentScheduler


# RGB values for each biome (rendered tiles)
BIOME_RGB: dict[str, tuple[int, int, int]] = {
    "plains":   (144, 201, 120),
    "forest":   (34,  139,  34),
    "desert":   (238, 214, 175),
    "mountain": (160, 155, 150),
    "wetland":  (64,  164, 223),
}
UNRENDERED_RGB = (235, 235, 235)   # light gray — seed-only tiles
OVERLAY_LABELS = {
    "biome":         "Biome",
    "food":          "Food level",
    "water":         "Water level",
    "render_status": "Render status",
}


def build_map_figure(
    world: "World",
    scheduler: Optional["AgentScheduler"] = None,
    overlay: str = "biome",
    lock=None,
) -> go.Figure:
    """
    Construct a Plotly figure of the world grid.

    overlay options: "biome", "food", "water", "render_status"
    lock: threading.Lock — acquired while reading world state.
    """
    w, h = world.grid_size()
    img = np.zeros((h, w, 3), dtype=np.uint8)
    agent_snapshots: list[dict] = []

    ctx = lock if lock is not None else nullcontext()
    with ctx:
        for (x, y), region in world.grid.items():
            if not region.rendered:
                img[y, x] = UNRENDERED_RGB
            else:
                img[y, x] = _pixel(region, overlay)

        if scheduler is not None:
            for agent in scheduler.agents:
                if agent.status == "alive":
                    agent_snapshots.append({
                        "x":      agent.x,
                        "y":      agent.y,
                        "id":     agent.agent_id,
                        "llm":    agent.is_llm_agent,
                        "hunger": agent.needs.hunger,
                        "thirst": agent.needs.thirst,
                        "action": agent._last_action,
                    })

    fig = go.Figure()

    # Base layer: world grid as RGB image
    fig.add_trace(go.Image(z=img, hoverinfo="skip"))

    # Agent overlay: blue = rules, red = LLM
    if agent_snapshots:
        for is_llm, color, label in [(False, "#3a7ecf", "Rules agents"), (True, "#d94f4f", "LLM agents")]:
            group = [a for a in agent_snapshots if a["llm"] == is_llm]
            if not group:
                continue
            fig.add_trace(go.Scatter(
                x=[a["x"] for a in group],
                y=[a["y"] for a in group],
                mode="markers",
                marker=dict(color=color, size=7, opacity=0.85,
                            line=dict(width=1, color="white")),
                text=[
                    f"<b>{a['id']}</b><br>"
                    f"H: {a['hunger']:.2f}  T: {a['thirst']:.2f}<br>"
                    f"Last: {a['action']}"
                    for a in group
                ],
                hoverinfo="text",
                name=label,
            ))

    rendered = world.rendered_count()
    total = w * h
    fig.update_layout(
        title=dict(
            text=(
                f"Tick {world.current_tick} | "
                f"Rendered: {rendered}/{total} ({100 * rendered // total}%) | "
                f"Overlay: {OVERLAY_LABELS.get(overlay, overlay)}"
            ),
            font=dict(size=13),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=600,
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False,
                   scaleanchor="x"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white",
    )
    return fig


def _pixel(region, overlay: str) -> tuple[int, int, int]:
    """Return an RGB tuple for a rendered region given the active overlay."""
    if overlay == "biome":
        return BIOME_RGB.get(region.biome, (200, 200, 200))

    if overlay == "render_status":
        return (100, 200, 100)  # rendered = green

    if region.resources is None:
        return BIOME_RGB.get(region.biome, (200, 200, 200))

    if overlay == "food":
        cap = max(region.resources.capacity.get("food", 1), 1)
        pct = region.resources.stock.get("food", 0) / cap
        g = int(80 + 175 * pct)
        return (20, g, 20)

    if overlay == "water":
        cap = max(region.resources.capacity.get("water", 1), 1)
        pct = region.resources.stock.get("water", 0) / cap
        b = int(80 + 175 * pct)
        return (0, int(60 * pct), b)

    return BIOME_RGB.get(region.biome, (200, 200, 200))
