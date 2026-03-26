"""
SH-Sim — Headless simulation entry point.

Usage:
    python main.py                         # run 100 ticks, no agents
    python main.py --ticks 1000 --agents 50
    python main.py --ticks 10000 --verbose
"""

import argparse
import time

from engine.world import World
from agents.scheduler import AgentScheduler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SH-Sim headless runner")
    p.add_argument("--ticks",         type=int, default=100)
    p.add_argument("--agents",        type=int, default=0, help="Number of agents to spawn")
    p.add_argument("--llm-agents",    type=int, default=0, help="How many of those agents use LLM")
    p.add_argument("--config",        default="config/world_config.yaml")
    p.add_argument("--db",            default="data/world.db")
    p.add_argument("--save-interval", type=int, default=100)
    p.add_argument("--verbose",       action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=== SH-Sim ===")
    world = World(config_path=args.config, db_path=args.db)

    w, h = world.grid_size()
    print(f"World: {w}×{h} | Seed: {world.config['world']['seed']} | Tick: {world.current_tick}")

    scheduler = None
    if args.agents > 0:
        scheduler = AgentScheduler(world)
        spawned = scheduler.spawn_agents(args.agents, llm_count=args.llm_agents)
        print(f"Spawned {len(spawned)} agents")

    start = time.perf_counter()
    world.run(
        ticks=args.ticks,
        save_interval=args.save_interval,
        verbose=args.verbose,
        scheduler=scheduler,
    )
    elapsed = time.perf_counter() - start

    stats = world.stats(scheduler)
    print(f"\nDone. {args.ticks} ticks in {elapsed:.3f}s ({args.ticks / elapsed:.0f} ticks/sec)")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
