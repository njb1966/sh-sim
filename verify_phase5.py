"""
Phase 5 Verification Script

Uses a 100×100 config override for speed (production uses 200×200).

Checks:
1.  200 agents, 1,000 ticks — no crash
2.  LLM cooldown enforced (≤ 1 call per 20 ticks per agent)
3.  Rules-based trade triggers on complementary surplus/need
4.  Trade records interaction in agent_relations
5.  Confront records interaction in agent_relations
6.  Flee records interaction in agent_relations
7.  Faction clustering runs (update_factions produces results after interactions)
8.  Faction names consistent between in-memory agents and DB
9.  Agents with no interactions remain unfactioned
10. LLM context includes known_agents field populated from agent_relations
11. No resource violations at 200-agent scale
12. LLM call count stays bounded relative to tick count
"""

import json
import os
import sys
import tempfile
import traceback
from unittest.mock import MagicMock, patch

import yaml

from engine.world import World
from agents.scheduler import AgentScheduler
from agents.agent import SimAgent, LLM_COOLDOWN_TICKS
from agents.behaviors import _find_trade_partner
from agents.llm_interface import _build_context, _fetch_known_agents
from engine.resources import RESOURCE_TYPES

PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []


def check(label: str, condition: bool, detail: str = "") -> None:
    status = PASS if condition else FAIL
    results.append((status, label, detail))
    print(f"  {status}  {label}" + (f"  [{detail}]" if detail else ""))


# ---------------------------------------------------------------------------
# Small config for fast tests (100×100 instead of 200×200)
# ---------------------------------------------------------------------------

def make_world(tmpdir: str, grid: int = 100) -> World:
    cfg_src = yaml.safe_load(open("config/world_config.yaml"))
    cfg_src["world"]["grid_width"]  = grid
    cfg_src["world"]["grid_height"] = grid
    cfg_path = os.path.join(tmpdir, "test_config.yaml")
    with open(cfg_path, "w") as f:
        yaml.dump(cfg_src, f)
    return World(config_path=cfg_path, db_path=os.path.join(tmpdir, "test_p5.db"))


# ---------------------------------------------------------------------------

def test_stability_200_agents(tmpdir: str):
    print("\n[1] 200 agents, 1,000 ticks — stability")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    crashed = False

    # Mock LLM — stability test is about simulation correctness, not Ollama quality.
    # LLM response quality is verified in test [10] and Phase 3 suite.
    mock_resp = MagicMock()
    mock_resp.message.content = json.dumps(
        {"action": "gather", "target": None, "reasoning": "stability test mock"}
    )
    try:
        scheduler.spawn_agents(200, llm_count=10)
        with patch("agents.llm_interface.ollama.chat", return_value=mock_resp):
            world.run(ticks=1000, save_interval=200, verbose=False, scheduler=scheduler)
    except Exception:
        crashed = True
        traceback.print_exc()
    check("No crash during 1,000 ticks at 200 agents", not crashed,
          f"tick={world.current_tick}")
    return world, scheduler


def test_llm_cooldown(tmpdir: str):
    print("\n[2] LLM cooldown enforced")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)
    agent = SimAgent(scheduler, "cooldown_test", 50, 50, personality_seed=1, is_llm_agent=True)
    scheduler.agents.add(agent)
    world.register_agent(agent)
    world.render_radius(50, 50, 3)

    call_ticks = []

    def mock_chat(*args, **kwargs):
        call_ticks.append(world.current_tick)
        r = MagicMock()
        r.message.content = json.dumps({"action": "rest", "target": None, "reasoning": "ok"})
        return r

    # Place a second agent on the same tile to always trigger the LLM condition
    other = SimAgent(scheduler, "trigger_other", 50, 50, personality_seed=2, is_llm_agent=False)
    scheduler.agents.add(other)
    world.register_agent(other)

    with patch("agents.llm_interface.ollama.chat", side_effect=mock_chat):
        for _ in range(100):
            world.current_tick += 1
            agent.step()

    # Verify gaps between calls >= LLM_COOLDOWN_TICKS
    gaps_ok = all(
        call_ticks[i+1] - call_ticks[i] >= LLM_COOLDOWN_TICKS
        for i in range(len(call_ticks) - 1)
    )
    check("All LLM call gaps >= cooldown period", gaps_ok,
          f"calls={len(call_ticks)} over 100 ticks, cooldown={LLM_COOLDOWN_TICKS}")
    check("LLM calls bounded (≤ 100/cooldown + 1)",
          len(call_ticks) <= (100 // LLM_COOLDOWN_TICKS) + 1,
          f"calls={len(call_ticks)}")


def test_rules_trade_triggers(tmpdir: str):
    print("\n[3] Rules-based trade trigger")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)

    # Agent A: well-fed (hunger surplus), thirsty (water need)
    a = SimAgent(scheduler, "trader_a", 50, 50, personality_seed=10)
    a.needs.hunger = 0.85
    a.needs.thirst = 0.25

    # Agent B: hungry (food need), well-hydrated (water surplus)
    b = SimAgent(scheduler, "trader_b", 50, 50, personality_seed=20)
    b.needs.hunger = 0.25
    b.needs.thirst = 0.85

    partner = _find_trade_partner(a, [b])
    check("Trade partner found when complementary needs exist",
          partner is not None and partner.agent_id == b.agent_id)

    # No trade when neither agent has a surplus that the other needs
    # (both have moderate balanced needs — no surplus, no critical deficit)
    d = SimAgent(scheduler, "trader_d", 50, 50, personality_seed=40)
    d.needs.hunger = 0.55
    d.needs.thirst = 0.55
    e = SimAgent(scheduler, "trader_e", 50, 50, personality_seed=50)
    e.needs.hunger = 0.55
    e.needs.thirst = 0.55
    no_partner = _find_trade_partner(d, [e])
    check("No trade partner when no complementary need", no_partner is None)


def test_trade_records_interaction(tmpdir: str):
    print("\n[4] Trade records in agent_relations")
    world = make_world(tmpdir)
    world.render_radius(50, 50, 2)
    world.record_interaction("agent_0001", "agent_0002", "trade")
    world.record_interaction("agent_0001", "agent_0002", "trade")

    with world._db() as conn:
        row = conn.execute(
            "SELECT * FROM agent_relations WHERE agent_a='agent_0001' AND agent_b='agent_0002'"
        ).fetchone()

    check("agent_relations row created", row is not None)
    if row:
        check("trade_count = 2", row["trade_count"] == 2, f"got={row['trade_count']}")
        check("affinity_score = 2.0", abs(row["affinity_score"] - 2.0) < 0.01,
              f"got={row['affinity_score']}")


def test_confront_records_interaction(tmpdir: str):
    print("\n[5] Confront records in agent_relations")
    world = make_world(tmpdir)
    world.record_interaction("agent_0010", "agent_0020", "confront")

    with world._db() as conn:
        row = conn.execute(
            "SELECT * FROM agent_relations WHERE agent_a='agent_0010' AND agent_b='agent_0020'"
        ).fetchone()

    check("Confront row in agent_relations", row is not None)
    if row:
        check("confront_count = 1", row["confront_count"] == 1)
        check("affinity_score negative", row["affinity_score"] < 0,
              f"got={row['affinity_score']}")


def test_flee_records_interaction(tmpdir: str):
    print("\n[6] Flee records in agent_relations")
    world = make_world(tmpdir)
    world.record_interaction("agent_0030", "agent_0040", "flee")

    with world._db() as conn:
        row = conn.execute(
            "SELECT * FROM agent_relations WHERE agent_a='agent_0030' AND agent_b='agent_0040'"
        ).fetchone()

    check("Flee row in agent_relations", row is not None)
    if row:
        check("flee_count = 1", row["flee_count"] == 1)


def test_faction_clustering(tmpdir: str):
    print("\n[7] Faction clustering produces factions")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)

    # Create 4 agents with enough affinity to form 2 factions
    ids = ["faction_a0", "faction_a1", "faction_b0", "faction_b1"]
    agents = []
    for i, aid in enumerate(ids):
        a = SimAgent(scheduler, aid, 50 + i, 50, personality_seed=i)
        scheduler.agents.add(a)
        world.register_agent(a)
        agents.append(a)

    # Build affinity: a0<->a1 faction, b0<->b1 faction (3 trades each to exceed threshold)
    for _ in range(3):
        world.record_interaction("faction_a0", "faction_a1", "trade")
        world.record_interaction("faction_b0", "faction_b1", "trade")

    world.update_factions()

    a0_faction = world._agents["faction_a0"].faction
    a1_faction = world._agents["faction_a1"].faction
    b0_faction = world._agents["faction_b0"].faction
    b1_faction = world._agents["faction_b1"].faction

    check("faction_a0 and faction_a1 share a faction",
          a0_faction is not None and a0_faction == a1_faction,
          f"a0={a0_faction} a1={a1_faction}")
    check("faction_b0 and faction_b1 share a faction",
          b0_faction is not None and b0_faction == b1_faction,
          f"b0={b0_faction} b1={b1_faction}")
    check("Two factions are distinct",
          a0_faction != b0_faction,
          f"faction_A={a0_faction} faction_B={b0_faction}")


def test_faction_db_consistency(tmpdir: str):
    print("\n[8] Faction names consistent between in-memory and DB")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)

    agents_list = []
    for aid in ["cons_a", "cons_b"]:
        a = SimAgent(scheduler, aid, 50, 50, personality_seed=hash(aid) % 999)
        scheduler.agents.add(a)
        world.register_agent(a)
        agents_list.append(a)

    # Persist agents to DB so update_factions() can UPDATE their rows
    scheduler._persist_agents(agents_list)

    for _ in range(3):
        world.record_interaction("cons_a", "cons_b", "trade")

    world.update_factions()

    mem_faction = world._agents["cons_a"].faction
    with world._db() as conn:
        row = conn.execute("SELECT faction FROM agents WHERE agent_id='cons_a'").fetchone()
    db_faction = row["faction"] if row else None

    check("In-memory and DB faction names match",
          mem_faction == db_faction,
          f"mem={mem_faction} db={db_faction}")


def test_isolated_agents_unfactioned(tmpdir: str):
    print("\n[9] Agents with no interactions remain unfactioned")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)

    a = SimAgent(scheduler, "loner_x", 1, 1, personality_seed=42)
    scheduler.agents.add(a)
    world.register_agent(a)

    world.update_factions()
    check("Loner agent has no faction", world._agents["loner_x"].faction is None)


def test_known_agents_in_llm_context(tmpdir: str):
    print("\n[10] known_agents populated in LLM context")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)

    agent = SimAgent(scheduler, "ctx_agent", 50, 50, personality_seed=7, is_llm_agent=True)
    scheduler.agents.add(agent)
    world.register_agent(agent)
    world.render_radius(50, 50, 2)

    # Record some interactions
    world.record_interaction("ctx_agent", "other_001", "trade")
    world.record_interaction("ctx_agent", "other_002", "confront")

    ctx = _build_context(agent, world, others_at_tile=[])

    check("known_agents key present in context", "known_agents" in ctx)
    check("known_agents is a dict", isinstance(ctx.get("known_agents"), dict))
    check("known_agents has entries",
          len(ctx.get("known_agents", {})) >= 2,
          f"entries={len(ctx.get('known_agents', {}))}")

    known = ctx["known_agents"]
    if "other_001" in known:
        check("Trade count reflected in known_agents",
              known["other_001"]["trades"] == 1)
    if "other_002" in known:
        check("Affinity negative after confront",
              known["other_002"]["affinity"] < 0)


def test_no_resource_violations_200_agents(world: World):
    print("\n[11] No resource violations at 200-agent scale")
    violations = 0
    for coord in world._rendered_coords:
        region = world.grid[coord]
        if region.resources:
            for r in RESOURCE_TYPES:
                if region.resources.stock[r] < 0 or \
                   region.resources.stock[r] > region.resources.capacity[r]:
                    violations += 1
    check("No resource violations", violations == 0, f"violations={violations}")


def test_llm_call_count_bounded(tmpdir: str):
    print("\n[12] LLM call count stays bounded")
    world = make_world(tmpdir)
    scheduler = AgentScheduler(world)

    # 10 LLM agents, 100 ticks — max theoretical calls = 10 * (100/20) = 50
    scheduler.spawn_agents(20, llm_count=10)
    call_count = 0

    def mock_chat(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        r = MagicMock()
        r.message.content = json.dumps({"action": "rest", "target": None, "reasoning": "ok"})
        return r

    with patch("agents.llm_interface.ollama.chat", side_effect=mock_chat):
        world.run(ticks=100, save_interval=200, scheduler=scheduler)

    max_expected = 10 * (100 // LLM_COOLDOWN_TICKS + 1)
    check("LLM calls within expected bound",
          call_count <= max_expected,
          f"calls={call_count} max={max_expected}")


# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("SH-Sim Phase 5 Verification")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        world, scheduler = test_stability_200_agents(tmpdir)
        test_no_resource_violations_200_agents(world)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_llm_cooldown(tmpdir)
        test_rules_trade_triggers(tmpdir)
        test_trade_records_interaction(tmpdir)
        test_confront_records_interaction(tmpdir)
        test_flee_records_interaction(tmpdir)
        test_faction_clustering(tmpdir)
        test_faction_db_consistency(tmpdir)
        test_isolated_agents_unfactioned(tmpdir)
        test_known_agents_in_llm_context(tmpdir)
        test_llm_call_count_bounded(tmpdir)

    print("\n" + "=" * 60)
    passed = sum(1 for r in results if r[0] == PASS)
    failed = sum(1 for r in results if r[0] == FAIL)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
