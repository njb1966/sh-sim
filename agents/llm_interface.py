"""
Ollama call wrapper, prompt builder, and output validator.

Contract (from CLAUDE.md):
  1. System prompt specifies JSON-only output.
  2. Context includes: agent ID, tick, needs, position, region state, last 5 memories.
  3. Valid action set is explicitly enumerated in the prompt.
  4. Response parsed and validated against valid actions and world rules.
  5. On any failure: log, return None, caller falls back to rules. Never retry.

LLM is called only for non-trivial decisions — see _should_use_llm() in agent.py.
Target: < 1 call per agent per simulated day under normal conditions.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Optional

import ollama

if TYPE_CHECKING:
    from agents.agent import SimAgent
    from engine.world import World

logger = logging.getLogger(__name__)

# Actions the LLM may emit. Must match execute_action() handlers in behaviors.py.
VALID_LLM_ACTIONS = {
    "move_north", "move_south", "move_east", "move_west",
    "gather", "rest", "flee", "confront", "trade",
}

SYSTEM_PROMPT = (
    "You are the reasoning engine for a simulated agent in a grid world. "
    "Respond ONLY with valid JSON — no prose, no markdown, no explanation outside the JSON. "
    'Format: {"action": "<action>", "target": "<agent_id or null>", "reasoning": "<one sentence>"}\n'
    "Valid actions: move_north, move_south, move_east, move_west, "
    "gather, rest, flee, confront, trade\n"
    "Rules:\n"
    "- gather: collect the resource you need most from your current tile\n"
    "- flee: move away from an agent at your tile (set target to their agent_id)\n"
    "- confront: stand your ground against an agent (set target to their agent_id)\n"
    "- trade: offer resource exchange with an agent (set target to their agent_id)\n"
    "- target is null for movement, rest, gather\n"
    "Choose the action most likely to satisfy your most urgent need."
)


def get_llm_action(
    agent: "SimAgent",
    world: "World",
    others_at_tile: list,
) -> Optional[str]:
    """
    Request a decision from the LLM for a non-trivial situation.

    Returns a validated action string, or None on any failure.
    Caller must fall back to rules-based behavior on None.
    """
    config = world.config
    model = config.get("llm", {}).get("model", "mistral")

    try:
        context = _build_context(agent, world, others_at_tile)
        user_msg = json.dumps(context, indent=2)

        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            options={"temperature": 0.3},  # low temp for consistency
        )
        raw_text = response.message.content.strip()

    except Exception as exc:
        _log_failure(agent, f"ollama call failed: {exc}")
        return None

    # Parse — handle markdown fences and leading/trailing prose
    try:
        parsed = json.loads(_extract_json(raw_text))
    except (json.JSONDecodeError, ValueError):
        _log_failure(agent, f"JSON parse failed: {raw_text[:120]}")
        return None

    # Validate
    action = _validate(parsed, world, agent)
    if action is None:
        _log_failure(agent, f"validation rejected: {parsed}")
        return None

    # Persist memory for this decision
    _write_memory(agent, world, action, parsed.get("reasoning", ""), parsed.get("target"))

    return action


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def _build_context(agent: "SimAgent", world: "World", others_at_tile: list) -> dict:
    """Assemble the JSON context blob sent to the LLM."""
    region = world.region_at(agent.x, agent.y)
    region_ctx: dict = {"biome": "unknown", "resources": {}}
    if region and region.rendered and region.resources:
        region_ctx = {
            "biome": region.biome,
            "resources": {
                k: v for k, v in region.resources.stock.items()
            },
        }

    others_ctx = [
        {"agent_id": a.agent_id, "needs": a.needs.to_dict()}
        for a in others_at_tile
        if a.agent_id != agent.agent_id and a.status == "alive"
    ]

    memories     = _fetch_memories(agent, world, limit=5)
    known_agents = _fetch_known_agents(agent, world)

    w, h = world.grid_size()
    return {
        "agent_id":     agent.agent_id,
        "tick":         world.current_tick,
        "position":     {"x": agent.x, "y": agent.y},
        "grid_bounds":  {"width": w, "height": h},
        "needs":        agent.needs.to_dict(),
        "faction":      agent.faction,
        "region":       region_ctx,
        "agents_here":  others_ctx,
        "known_agents": known_agents,
        "last_memories": memories,
        "last_action":  agent._last_action,
    }


def _fetch_memories(agent: "SimAgent", world: "World", limit: int = 5) -> list:
    try:
        with world._db() as conn:
            rows = conn.execute(
                """SELECT tick, memory_text FROM agent_memory
                   WHERE agent_id = ?
                   ORDER BY id DESC LIMIT ?""",
                (agent.agent_id, limit),
            ).fetchall()
        return [{"tick": r["tick"], "text": r["memory_text"]} for r in rows]
    except Exception:
        return []


def _fetch_known_agents(agent: "SimAgent", world: "World") -> dict:
    """
    Build a belief model of agents this agent has interacted with.
    Derived from agent_relations — not hallucinated.

    Returns: {agent_id: {trades, confronts, flees, affinity}}
    """
    try:
        aid = agent.agent_id
        with world._db() as conn:
            rows = conn.execute(
                """SELECT agent_a, agent_b, trade_count, confront_count, flee_count, affinity_score
                   FROM agent_relations
                   WHERE (agent_a = ? OR agent_b = ?) AND affinity_score != 0
                   ORDER BY ABS(affinity_score) DESC LIMIT 10""",
                (aid, aid),
            ).fetchall()

        known = {}
        for row in rows:
            other = row["agent_b"] if row["agent_a"] == aid else row["agent_a"]
            known[other] = {
                "trades":     row["trade_count"],
                "confronts":  row["confront_count"],
                "flees":      row["flee_count"],
                "affinity":   round(row["affinity_score"], 2),
            }
        return known
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate(parsed: dict, world: "World", agent: "SimAgent") -> Optional[str]:
    """
    Accept the LLM's action only if it is a known valid action.
    World-rule checks (e.g. can't move off grid) are enforced in execute_action;
    we just gate on action name here.
    """
    if not isinstance(parsed, dict):
        return None
    action = parsed.get("action", "")
    if action not in VALID_LLM_ACTIONS:
        return None

    # Store target on agent for execute_action to read
    target = parsed.get("target")
    agent._pending_target = target if isinstance(target, str) else None

    return action


# ---------------------------------------------------------------------------
# Memory write
# ---------------------------------------------------------------------------

def _write_memory(
    agent: "SimAgent",
    world: "World",
    action: str,
    reasoning: str,
    target: Optional[str] = None,
) -> None:
    target_clause = f" targeting {target}" if target else ""
    text = f"Chose {action}{target_clause}. {reasoning}"
    try:
        with world._db() as conn:
            conn.execute(
                """INSERT INTO agent_memory (agent_id, tick, memory_text, importance)
                   VALUES (?, ?, ?, ?)""",
                (agent.agent_id, world.current_tick, text[:500], 1.0),
            )
    except Exception as exc:
        logger.warning("Memory write failed for %s: %s", agent.agent_id, exc)


# ---------------------------------------------------------------------------
# Failure logging
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> str:
    """
    Extract a JSON object from text that may contain markdown code fences,
    leading prose, or trailing content. Returns the raw text unchanged if
    no braces are found (json.loads will then raise as expected).
    """
    import re
    # Strip ```json ... ``` or ``` ... ``` fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    # Find outermost { ... }
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _log_failure(agent: "SimAgent", reason: str) -> None:
    logger.warning("[LLM] agent=%s tick=? failure: %s", agent.agent_id, reason)
    # Also write a low-importance memory so the agent "knows" it had a non-decision
    # (omitted — don't pollute memory with inference failures)
