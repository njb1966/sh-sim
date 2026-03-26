"""
Phase 3 Verification Script

Checks:
1.  5 LLM + 45 rules agents, 100 ticks — no crash
2.  LLM agents are correctly flagged (5 of 50)
3.  Validation rejects unknown action names
4.  Validation rejects non-dict LLM output
5.  Connection/parse failure returns None (graceful degradation)
6.  LLM agent falls back to rules when LLM returns None
7.  Valid LLM action is accepted and executed without error
8.  LLM action must be in the valid action set
9.  Memory entries written after LLM decisions
10. No consistency-breaking resource mutations from LLM actions
    (no negatives, no over-capacity values)
11. LLM is NOT called for rules-only agents
12. LLM is NOT called when no trigger condition is met
"""

import json
import os
import sys
import tempfile
import traceback
from unittest.mock import MagicMock, patch

from engine.world import World
from agents.scheduler import AgentScheduler
from agents.agent import SimAgent
from agents.llm_interface import (
    VALID_LLM_ACTIONS, _validate, _build_context, get_llm_action
)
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
                 db_path=os.path.join(tmpdir, "test_p3.db"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_llm_agent(scheduler, world, agent_id="llm_test", x=50, y=50) -> SimAgent:
    agent = SimAgent(scheduler, agent_id, x, y, personality_seed=42, is_llm_agent=True)
    scheduler.agents.add(agent)
    world.register_agent(agent)
    world.render_radius(x, y, 3)
    return agent


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_stability(tmpdir: str):
    print("\n[1] 5 LLM + 45 rules agents, 100 ticks — stability")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    crashed = False
    try:
        scheduler.spawn_agents(50, llm_count=5)
        world.run(ticks=100, save_interval=100, scheduler=scheduler)
    except Exception:
        crashed = True
        traceback.print_exc()
    check("No crash", not crashed, f"tick={world.current_tick}")
    return world, scheduler


def test_llm_agent_count(scheduler: AgentScheduler):
    print("\n[2] LLM agent flag count")
    llm_agents = [a for a in scheduler.agents if a.is_llm_agent]
    rules_agents = [a for a in scheduler.agents if not a.is_llm_agent]
    check("5 LLM agents flagged",   len(llm_agents)   == 5,  f"llm={len(llm_agents)}")
    check("45 rules agents flagged", len(rules_agents) == 45, f"rules={len(rules_agents)}")


def test_validation_rejects_bad_action(tmpdir: str):
    print("\n[3] Validation rejects unknown action names")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = make_llm_agent(scheduler, world)

    bad_outputs = [
        {"action": "fly",        "target": None, "reasoning": "test"},
        {"action": "delete_all", "target": None, "reasoning": "test"},
        {"action": "",           "target": None, "reasoning": "test"},
        {"action": 42,           "target": None, "reasoning": "test"},
    ]
    all_rejected = all(_validate(o, world, agent) is None for o in bad_outputs)
    check("Unknown/invalid actions rejected", all_rejected)


def test_validation_rejects_non_dict(tmpdir: str):
    print("\n[4] Validation rejects non-dict output")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = make_llm_agent(scheduler, world)

    non_dicts = ["move_north", 42, None, ["move_north"], True]
    all_rejected = all(_validate(o, world, agent) is None for o in non_dicts)
    check("Non-dict LLM output rejected", all_rejected)


def test_graceful_failure_on_connection_error(tmpdir: str):
    print("\n[5] Graceful degradation on connection failure")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = make_llm_agent(scheduler, world, agent_id="conn_fail_agent")

    # Patch ollama.chat to raise a connection error
    with patch("agents.llm_interface.ollama.chat", side_effect=ConnectionError("ollama down")):
        result = get_llm_action(agent, world, others_at_tile=[])
    check("Returns None on connection failure", result is None)


def test_fallback_to_rules(tmpdir: str):
    print("\n[6] LLM agent falls back to rules on None return")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = make_llm_agent(scheduler, world, agent_id="fallback_agent")
    world.render_radius(50, 50, 3)

    with patch("agents.llm_interface.ollama.chat", side_effect=RuntimeError("timeout")):
        # step() should not raise — falls back to rules
        crashed = False
        try:
            agent.step()
        except Exception:
            crashed = True
            traceback.print_exc()
    check("step() survives LLM failure", not crashed)
    check("Agent still alive after failed LLM call", agent.status == "alive")


def test_valid_llm_action_accepted(tmpdir: str):
    print("\n[7] Valid LLM action accepted and executed")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = make_llm_agent(scheduler, world, agent_id="valid_action_agent")

    mock_response = MagicMock()
    mock_response.message.content = json.dumps({
        "action": "gather",
        "target": None,
        "reasoning": "I am hungry and there is food here.",
    })

    crashed = False
    action_received = None
    with patch("agents.llm_interface.ollama.chat", return_value=mock_response):
        try:
            action_received = get_llm_action(agent, world, others_at_tile=[])
        except Exception:
            crashed = True
            traceback.print_exc()

    check("No crash on valid LLM response", not crashed)
    check("Returned 'gather'", action_received == "gather", f"got={action_received}")


def test_llm_action_in_valid_set(tmpdir: str):
    print("\n[8] LLM action must be in valid action set")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = make_llm_agent(scheduler, world, agent_id="valid_set_agent")

    for action in VALID_LLM_ACTIONS:
        parsed = {"action": action, "target": None, "reasoning": "test"}
        result = _validate(parsed, world, agent)
        if result is None:
            check(f"Valid action '{action}' accepted", False, "was rejected")
            return

    check(f"All {len(VALID_LLM_ACTIONS)} valid actions pass validation", True,
          str(VALID_LLM_ACTIONS))


def test_memory_written_after_llm_decision(tmpdir: str):
    print("\n[9] Memory written after LLM decision")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = make_llm_agent(scheduler, world, agent_id="memory_agent")

    mock_response = MagicMock()
    mock_response.message.content = json.dumps({
        "action": "rest",
        "target": None,
        "reasoning": "Nothing urgent to do.",
    })

    with patch("agents.llm_interface.ollama.chat", return_value=mock_response):
        get_llm_action(agent, world, others_at_tile=[])

    with world._db() as conn:
        rows = conn.execute(
            "SELECT * FROM agent_memory WHERE agent_id = ?", (agent.agent_id,)
        ).fetchall()

    check("Memory entry written for LLM decision", len(rows) >= 1,
          f"entries={len(rows)}")
    if rows:
        check("Memory contains action name", "rest" in rows[0]["memory_text"],
              rows[0]["memory_text"][:80])


def test_no_resource_violations_from_llm(tmpdir: str):
    print("\n[10] No resource violations from LLM actions")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = make_llm_agent(scheduler, world, agent_id="resource_safe_agent")

    # Feed 50 ticks of 'gather' from LLM
    mock_response = MagicMock()
    mock_response.message.content = json.dumps({
        "action": "gather", "target": None, "reasoning": "need food"
    })

    with patch("agents.llm_interface.ollama.chat", return_value=mock_response):
        for _ in range(50):
            agent.step()

    violations = 0
    for coord in world._rendered_coords:
        region = world.grid[coord]
        if region.resources:
            for r in RESOURCE_TYPES:
                if region.resources.stock[r] < 0 or region.resources.stock[r] > region.resources.capacity[r]:
                    violations += 1

    check("No resource violations after 50 LLM gather ticks", violations == 0,
          f"violations={violations}")


def test_rules_agent_never_calls_llm(tmpdir: str):
    print("\n[11] Rules-only agents never call LLM")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = SimAgent(scheduler, "rules_only", 50, 50, personality_seed=1, is_llm_agent=False)
    scheduler.agents.add(agent)
    world.register_agent(agent)
    world.render_radius(50, 50, 3)

    call_count = 0
    original_chat = __import__("ollama").chat

    def counting_chat(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original_chat(*args, **kwargs)

    with patch("agents.llm_interface.ollama.chat", side_effect=counting_chat):
        for _ in range(20):
            agent.step()

    check("LLM never called for rules-only agent", call_count == 0,
          f"calls={call_count}")


def test_llm_not_called_without_trigger(tmpdir: str):
    print("\n[12] LLM not called when no trigger condition met")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    # LLM agent with comfortable needs (no trigger conditions)
    agent = make_llm_agent(scheduler, world, agent_id="no_trigger_agent")
    agent.needs.hunger = 0.9
    agent.needs.thirst = 0.9

    call_count = 0

    def counting_chat(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return MagicMock(message=MagicMock(content='{"action":"rest","target":null,"reasoning":"ok"}'))

    # Ensure no other agents share the tile
    with patch("agents.llm_interface.ollama.chat", side_effect=counting_chat):
        for _ in range(30):
            agent.step()

    check("LLM not called when needs are healthy and alone",
          call_count == 0, f"calls={call_count}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("SH-Sim Phase 3 Verification")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        world, scheduler = test_stability(tmpdir)
        test_llm_agent_count(scheduler)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_validation_rejects_bad_action(tmpdir)
        test_validation_rejects_non_dict(tmpdir)
        test_graceful_failure_on_connection_error(tmpdir)
        test_fallback_to_rules(tmpdir)
        test_valid_llm_action_accepted(tmpdir)
        test_llm_action_in_valid_set(tmpdir)
        test_memory_written_after_llm_decision(tmpdir)
        test_no_resource_violations_from_llm(tmpdir)
        test_rules_agent_never_calls_llm(tmpdir)
        test_llm_not_called_without_trigger(tmpdir)

    print("\n" + "=" * 60)
    passed = sum(1 for r in results if r[0] == PASS)
    failed = sum(1 for r in results if r[0] == FAIL)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
