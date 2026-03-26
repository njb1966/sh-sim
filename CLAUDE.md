# CLAUDE.md — SH-Sim: Simulation Hypothesis World Engine

## Project Overview

A locally-run AI-powered world simulation inspired by the Simulation Hypothesis. The world uses observer-dependent rendering (LOD), lazy evaluation of unvisited regions, and LLM-driven agent reasoning via Ollama. The creator sets initial conditions and can nudge the world during runtime; after that, agents and emergent systems run autonomously.

This is not a game. It is a simulation engine designed to produce emergent behavior — trade, conflict, resource dynamics, belief-like structures — without those outcomes being explicitly programmed.

---

## Hardware Target

- **CPU**: Ryzen 7
- **RAM**: 64GB
- **GPU**: GTX 1080 (8GB VRAM)
- **LLM**: Local via Ollama — Mistral 7B or LLaMA 3 8B (quantized Q4/Q5 to fit 8GB VRAM)
- **OS**: Assume Linux unless told otherwise

---

## Core Design Principles

### 1. Simulation Hypothesis Constraints (these are architectural, not decorative)
- **Observer-dependent rendering**: Regions do not exist computationally until an agent perceives them. Unvisited regions are a seed value + biome tag only.
- **Planck-style quantization**: The world is a discrete grid, not continuous. Time is discrete ticks, not a stream.
- **Speed-of-light proxy**: Events propagate at a defined max tile distance per tick. No instant global effects. This makes the simulation naturally parallelizable.
- **Lazy evaluation**: Nothing is computed until something needs it. A region across the world has weather patterns, but they are a function — not computed state — until an agent reaches it.

### 2. LLM Calls Are Expensive — Minimize Them
- Routine agent actions (move, eat, sleep, gather) are handled by rules engine only. No LLM call.
- LLM is called only for non-trivial decisions: conflict resolution, negotiation, response to novel situations, causal reasoning about world events.
- World region generation uses LLM assistance but is heavily constrained by seed rules — the LLM flavors output, it does not define it.
- Target: fewer than 1 LLM call per agent per simulated day under normal conditions.

### 3. Consistency Over Creativity
- The world must remain internally consistent across ticks and sessions.
- When LLM output would break a world rule, the rules engine overrides it silently.
- Agent memory is stored in SQLite, not LLM context — the LLM is stateless, the database holds truth.
- Retroactive history generation (if ever needed) must be seeded from causal chains already in the database, not hallucinated freely.

### 4. Creator's Hand
- The creator can set initial world conditions via a config file before launch.
- During runtime, the creator can inject events through the UI: droughts, resource drops, population events, environmental changes.
- The creator does not directly control agents. Injected events are world-state changes that agents respond to emergently.
- There is a "hands-off mode" toggle that disables all creator input for fully autonomous runs.

---

## Architecture — Four Layers

### Layer 1: World Engine (`/engine/`)
- Pure Python, no LLM
- Manages the world grid, time ticking, physics constants, resource distribution rules
- Owns the LOD system: tracks which regions are instantiated vs. seed-only
- Responsible for event propagation (speed-of-light proxy)
- All world constants defined in `config/world_config.yaml`

### Layer 2: Region Renderer (`/renderer/`)
- Triggered when an agent's perception radius intersects an uninstantiated region
- Reads region seed + biome tag + incoming causal threads from database
- Generates terrain, resources, climate state
- LLM may assist with flavor/narrative generation but output is validated against biome rules before being written to state
- Once rendered, a region's state is persisted — it does not re-generate

### Layer 3: Agent Reasoning (`/agents/`)
- Each agent has: persistent memory (SQLite), needs vector (hunger, safety, social, purpose), personality seed, faction affiliation (emergent, not assigned)
- Routine behavior loop is rules-based (handled in `/agents/behaviors.py`)
- Non-trivial decisions route to Ollama via `/agents/llm_interface.py`
- LLM prompt includes: agent memory summary, current needs, immediate world context, available actions
- LLM output is structured (JSON) and validated before execution — invalid outputs fall back to default behavior
- Agent count target: 50 agents at launch, scalable to 200

### Layer 4: Creator Interface (`/ui/`)
- Built in Streamlit
- World map view (tile grid with agent positions, resource overlays, region render status)
- Agent inspector (click agent to see memory, needs, recent decisions)
- Event log (timestamped world events, LLM decision summaries)
- Creator controls: inject event, adjust world parameter, pause/resume, save world state
- Hands-off mode toggle

---

## Data Architecture

### SQLite Database (`/data/world.db`)
Tables:
- `regions` — grid coordinates, seed, biome, render status, resource levels, last updated tick
- `agents` — agent ID, position, needs vector, personality seed, faction, status
- `agent_memory` — agent ID, tick, memory entry (text), importance weight
- `events` — tick, region, event type, description, causal source
- `world_state` — global constants, current tick, creator intervention log

### World Config (`/config/world_config.yaml`)
- Grid dimensions
- Biome distribution weights
- Resource regeneration rates
- Physics constants (gravity proxy, climate volatility, event propagation speed)
- Agent starting count and spawn rules
- LLM model name and Ollama endpoint
- Tick duration (real seconds per simulated tick)

---

## File Structure

```
sh-sim/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── config/
│   └── world_config.yaml
├── engine/
│   ├── __init__.py
│   ├── world.py          # Grid, tick loop, LOD manager
│   ├── physics.py        # Constants, propagation rules
│   └── resources.py      # Resource types, regeneration
├── renderer/
│   ├── __init__.py
│   ├── region.py         # Region instantiation logic
│   └── biomes.py         # Biome rules and constraints
├── agents/
│   ├── __init__.py
│   ├── agent.py          # Agent class, needs vector, memory
│   ├── behaviors.py      # Rules-based routine actions
│   ├── llm_interface.py  # Ollama call wrapper, prompt builder, output validator
│   └── scheduler.py      # Mesa integration, turn ordering
├── data/
│   └── world.db          # SQLite (auto-created on first run)
├── ui/
│   ├── app.py            # Streamlit entry point
│   ├── map_view.py       # World grid visualization
│   └── controls.py       # Creator intervention panel
└── main.py               # Simulation entry point (headless)
```

---

## Build Phases

### Phase 1 — World Foundation
Goal: A world that exists, ticks, and renders regions correctly without any agents or LLM.
- Implement grid world with seed-based region generation
- LOD system: regions render when flagged, persist after
- Resource types and regeneration per tick
- SQLite schema initialized on first run
- Verify: 10,000 ticks runs without errors, region consistency holds

### Phase 2 — Agents Without Intelligence
Goal: Agents that move, consume, and follow hardcoded behaviors. No LLM.
- Agent class with needs vector and position
- Rules-based behavior loop (seek food when hungry, avoid danger, rest)
- Mesa scheduler integration
- Verify: 50 agents, 1,000 ticks, stable — no crashes, no resource deadlocks

### Phase 3 — LLM Integration
Goal: Non-trivial decisions routed to Ollama. System remains stable.
- Ollama wrapper with structured JSON output requirement
- Prompt template for agent decision context
- Output validator with fallback to default behavior
- Start with 5 LLM agents, 45 rules-based — tune before scaling
- Verify: LLM agents make decisions consistent with world state; no consistency-breaking outputs survive validation

### Phase 4 — Creator Interface
Goal: Streamlit dashboard. Simulation is observable and nudgeable.
- World map with agent positions and region render status
- Agent inspector panel
- Event log
- Creator intervention controls
- Hands-off mode toggle
- Verify: All controls work, world state updates visible in real time

### Phase 5 — Scale and Emergence
Goal: Expand complexity, observe emergent behavior.
- Increase agent count toward 200
- Add trade mechanics (resource exchange between agents)
- Add faction emergence (agents group by shared history/proximity, not assignment)
- Add belief-like structures (agents develop models of other agents' intentions)
- Tune LLM call frequency — emergent complexity should not spike inference costs

---

## LLM Interface Contract

All calls to Ollama must:
1. Use a system prompt that specifies JSON-only output
2. Include agent ID, current tick, needs vector, position, immediate region state, last 5 memory entries
3. Specify the exact set of valid actions available to the agent
4. Receive and parse JSON response
5. Validate output against valid action set and world rules
6. On validation failure: log failure, use default behavior, do not retry

Example prompt structure:
```
SYSTEM: You are the reasoning engine for a simulated agent. Respond only in valid JSON.
        Format: {"action": "<action_name>", "target": "<target_id_or_null>", "reasoning": "<one sentence>"}
        Valid actions: [move_north, move_south, move_east, move_west, gather, rest, trade, confront, flee]

USER: Agent state: {agent_context_json}
      World context: {region_context_json}
      Choose one action.
```

---

## What Not To Do

- Do not call the LLM for routine actions. Every unnecessary inference call degrades simulation speed.
- Do not let LLM output write directly to world state. Always validate first.
- Do not simulate unobserved regions. If no agent perceives it, it does not tick.
- Do not use continuous floats for world coordinates. Everything is integer grid tiles.
- Do not make agents omniscient. Agent context passed to LLM must reflect only what that agent can actually perceive based on position and perception radius.
- Do not hardcode emergence. Trade, factions, conflict — these must fall out of agent behaviors interacting with world constraints, not be scripted.

---

## Dependencies

```
mesa>=2.1.0
ollama>=0.1.0
streamlit>=1.30.0
pyyaml>=6.0
sqlite3  # stdlib
numpy>=1.24.0
pandas>=2.0.0
```

Ollama must be installed separately: https://ollama.com
Recommended model: `ollama pull mistral` or `ollama pull llama3`

---

## Session Notes for Claude Code

- Always check `world_config.yaml` before hardcoding any world constants
- SQLite schema lives in `engine/world.py` — initialize once, never recreate
- The LOD system is the most critical architectural piece — do not simplify it away
- Agent memory must be persisted to DB every tick, not held in object state only
- When in doubt about a design decision, refer back to the SH constraints in this document — they are the load-bearing architecture, not flavor
