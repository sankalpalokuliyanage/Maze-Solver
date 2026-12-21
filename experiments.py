"""Vary one factor at a time, recording both interaction and computation costs."""
from statistics import median

from agents import DynaQAgent, QLearningAgent
from environment import MazeEnvironment
from main import save
from training import train


def experiment():
    env = MazeEnvironment()
    optimal = len(env.shortest_path()) - 1
    rows = []
    settings = [("standard", n) for n in (0, 5, 10, 50)]
    settings += [("sparse", 0), ("shaped", 0)]
    for mode, planning in settings:
        hits = []
        for seed in range(7, 12):
            agent = DynaQAgent(seed, planning) if planning else QLearningAgent(seed)
            history = train(env, agent, mode=mode)
            first = next((h for h in history if h["greedy_steps"] == optimal), {})
            if first:
                hits.append(first["interactions"])
            rows.append(dict(mode=mode, planning=planning, seed=seed,
                             first_optimal_episode=first.get("episode"),
                             first_optimal_moves=first.get("interactions"),
                             first_optimal_updates=first.get("updates"),
                             final_steps=history[-1]["greedy_steps"],
                             final_optimal=int(history[-1]["greedy_steps"] == optimal),
                             total_moves=history[-1]["interactions"],
                             total_updates=agent.updates))
        print(mode, planning, len(hits), "of 5 reached optimum, median moves:",
              median(hits) if hits else "n/a", "final optimal:", sum(r["final_optimal"] for r in rows[-5:]))
    save("experiments.csv", rows)


if __name__ == "__main__":
    experiment()
