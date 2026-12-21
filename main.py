"""Reproduce the baseline, training histories and final route comparisons."""
import csv
from pathlib import Path
from statistics import mean

from agents import DynaQAgent, QLearningAgent, RandomAgent
from environment import MazeEnvironment
from training import run, train

RESULTS = Path(__file__).resolve().parent / "results"


def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    env = MazeEnvironment()
    shortest = len(env.shortest_path()) - 1
    print("BFS shortest route:", shortest)
    trials = [run(env, RandomAgent(seed)) for seed in range(100)]
    save("random.csv", [dict(seed=i, steps=t.steps, success=int(t.success),
                             collisions=t.collisions, score=t.score) for i, t in enumerate(trials)])
    print("Random successes:", sum(t.success for t in trials), "/ 100")
    print("Mean steps including timeouts:", mean(t.steps for t in trials))
    history, scores = [], []
    for label, agent in [("Q-Learning", QLearningAgent(7)), ("Dyna-Q", DynaQAgent(7))]:
        history.extend(dict(agent=label, **h) for h in train(env, agent))
        t = run(env, agent)
        scores.append(dict(agent=label, success=int(t.success), steps=t.steps,
                           bfs_steps=shortest, score=t.score, collisions=t.collisions))
        print(scores[-1])
    save("training.csv", history)
    save("evaluation.csv", scores)


if __name__ == "__main__":
    main()
