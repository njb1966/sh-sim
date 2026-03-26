# SH-Sim — Simulation Hypothesis World Engine

A locally-run AI-powered world simulation inspired by the Simulation Hypothesis. The world uses observer-dependent rendering (LOD), lazy evaluation of unvisited regions, and LLM-driven agent reasoning via Ollama. The creator sets initial conditions and can nudge the world at runtime; after that, agents and emergent systems run autonomously.

This is not a game. It is a simulation engine designed to produce emergent behavior — trade, conflict, resource dynamics, faction formation, belief-like structures — without those outcomes being explicitly programmed.

---

## Quickstart

### Requirements

- Python 3.11+
- [Ollama](https://ollama.com) installed and running locally
- Mistral or LLaMA 3 pulled: `ollama pull mistral`

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run headless

```bash
python main.py --ticks 1000 --agents 200 --llm-agents 10 --verbose
```

### Run with creator dashboard

```bash
streamlit run ui/app.py
```

Open the browser URL printed by Streamlit. The dashboard lets you watch the simulation live, inject world events, inspect individual agents, and toggle hands-off mode.

---

## Core Design Principles

### Simulation Hypothesis Constraints (architectural, not decorative)

- **Observer-dependent rendering** — Regions do not exist computationally until an agent perceives them. Unvisited regions are a `(seed, biome)` pair only.
- **Planck-style quantization** — The world is a discrete integer grid. Time is discrete ticks.
- **Speed-of-light proxy** — Events propagate at a defined max tile distance per tick. No instant global effects.
- **Lazy evaluation** — Nothing is computed until something needs it.

### LLM Calls Are Expensive

- Routine actions (move, eat, gather, rest) are handled by the rules engine only. No LLM call.
- LLM is invoked only for non-trivial decisions: agent encounters, dual critical starvation with no local resources.
- Per-agent cooldown: max 1 LLM call per 20 ticks per agent.
- Target: fewer than 1 LLM call per agent per simulated day under normal conditions.

---

## Architecture

```
sh-sim/
├── config/
│   └── world_config.yaml     # All world constants — grid, biomes, resources, physics
├── engine/
│   ├── world.py              # Grid, tick loop, LOD manager, SQLite schema, faction engine
│   ├── physics.py            # Speed-of-light event propagation
│   └── resources.py          # Resource types, per-tick regeneration
├── renderer/
│   ├── region.py             # Seed-based region instantiation (LLM flavor hook ready)
│   └── biomes.py             # Biome rules and validation
├── agents/
│   ├── agent.py              # SimAgent: needs vector, LLM gate, cooldown, Mesa integration
│   ├── behaviors.py          # Rules-based action selection and execution
│   ├── llm_interface.py      # Ollama wrapper, prompt builder, JSON validator, belief context
│   └── scheduler.py          # Mesa AgentScheduler: spawn, shuffle_do, DB persistence
├── ui/
│   ├── app.py                # Streamlit entry point, background thread, session state
│   ├── map_view.py           # Plotly world map (biome/food/water/render overlays)
│   └── controls.py           # Creator controls, agent inspector, event log
├── data/
│   └── world.db              # SQLite (auto-created on first run)
├── main.py                   # Headless CLI runner
└── verify_phase*.py          # Phase verification suites
```

### Four Layers

| Layer | Path | Responsibility |
|---|---|---|
| World Engine | `/engine/` | Grid, ticking, LOD, resource regeneration, faction emergence |
| Region Renderer | `/renderer/` | Instantiates regions on first observation; validates LLM flavor |
| Agent Reasoning | `/agents/` | Needs vector, rules behavior, LLM decisions, social graph |
| Creator Interface | `/ui/` | Streamlit dashboard, real-time map, intervention controls |

---

## Emergent Systems

### Trade
Agents detect complementary surplus/need when co-located and exchange resources. Initiated by the rules engine; LLM agents may also choose trade during encounters. Every trade is recorded in `agent_relations`.

### Faction Emergence
Pairwise affinity accumulates from repeated trades (+1.0), confrontations (-0.5), and flight (-0.25). Every 100 ticks the world re-clusters living agents by affinity using BFS connected components. Factions are not assigned — they emerge.

### Belief Structures
Each LLM agent's decision context includes a `known_agents` model derived from `agent_relations`: how many times they've traded, confronted, or fled from each known peer, and current affinity score. The LLM reasons about relationships, not just immediate needs.

---

## Database Schema

`data/world.db` — SQLite, auto-initialized, never recreated.

| Table | Contents |
|---|---|
| `regions` | Grid coords, seed, biome, render status, resource levels, last tick |
| `agents` | Position, needs vector, personality seed, faction, status |
| `agent_memory` | Per-agent event log with importance weights |
| `agent_relations` | Pairwise interaction counts and affinity scores |
| `events` | World events with origin, type, description, causal source |
| `world_state` | Global KV store (current tick, etc.) |

---

## Configuration

All world constants live in `config/world_config.yaml`. Key settings:

```yaml
world:
  grid_width: 200
  grid_height: 200
  seed: 42          # Change seed for a different world

simulation:
  agent_count: 200
  tick_duration: 0.0   # 0 = as fast as possible

llm:
  model: mistral        # or llama3
  endpoint: http://localhost:11434
```

---

## Hardware Target

- CPU: Ryzen 7 | RAM: 64GB | GPU: GTX 1080 (8GB VRAM)
- LLM: Mistral 7B or LLaMA 3 8B quantized Q4/Q5 via Ollama

---

## Verification

Each build phase has a verification suite:

```bash
python verify_phase1.py   # World foundation (10 checks)
python verify_phase2.py   # Agents without intelligence (10 checks)
python verify_phase3.py   # LLM integration (16 checks)
python verify_phase4.py   # Creator interface (21 checks)
python verify_phase5.py   # Scale and emergence (25 checks)
```

82 checks total, all passing.
