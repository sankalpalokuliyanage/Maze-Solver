# Maze Solver

**Can a robot find the shortest route if it can only learn by moving?**

On this maze, the shortest route takes **22 moves**. A random walker reached the goal in just 11 of 100 attempts. Two agents learned the 22-move route without seeing the answer.

![Training snapshots of the two agents](results/learning.svg)

[Run the simulator](#play-the-maze) · [Compare results](#what-did-planning-buy) · [View the experiment data](results/experiments.csv)

If the preview stays still, download [the animation](results/learning.svg) and open it in a browser.

## Play the maze

Use Python 3.10 or newer with Tkinter. All code uses the Python standard library. Run these commands from the repository folder.

```bash
python simulator.py
```

1. Use **WASD** or the arrow keys to move the yellow robot to **G**. The green trail shows where you have been.
2. Switch to **Random** and press **Run**. Use **Pause** and **Step** to inspect individual decisions.
3. Choose **Q-Learning** or **Dyna-Q**. Each trains for 100 episodes the first time you select it on this map. Press **Run** to watch the learned route.
4. Turn on **BFS** to reveal a shortest path from the start. Compare move counts even if your route looks different.
5. **Replay** resets the run. **New maze** generates another layout and clears the learned tables. **Original** restores the benchmark.

Without Tkinter, play in the terminal with `python environment.py`.

## Build your own maze

```python
from environment import MazeEnvironment
from generator import generate_maze

env = MazeEnvironment(generate_maze(rows=9, cols=15, seed=42))
print(env.render())
print("Shortest route in moves", len(env.shortest_path()) - 1)
```

The generator starts with walls and carves passages to randomly chosen unvisited rooms. At a dead end it backs up until it finds another branch. This is randomized depth-first search. Reuse a seed to replay a layout. Both dimensions must be at least 3.

The environment checks that the exit is reachable. Breadth-first search (BFS) explores one layer of neighbors at a time, so the first route it finds to the goal uses the fewest moves. We use that length to grade the agents.

## How the robot learns

A **state** is a row and column. An **action** moves up, down, left or right. Each call to `env.step(action)` returns the new state, reward and a flag indicating whether the goal was reached.

| Outcome | Reward | What happens |
| --- | ---: | --- |
| Open passage | −1 | Move one cell |
| Wall or edge | −5 | Stay in place |
| Goal | +100 | End the episode |

A clean 22-move run earns **79 points** because the first 21 moves cost one point each and the last earns 100.

**Q-Learning** keeps four estimates per cell, one per action. After a move, it adjusts the chosen estimate halfway toward a new target.

```python
target = reward if done else reward + 0.95 * max(next_values)
estimate += 0.5 * (target - estimate)
```

A move into the goal starts at zero and rises to 50 on its first update. A previous cell can now learn from that 50. During training, the robot explores randomly 10% of the time. Evaluation freezes the table and follows the highest estimate.

**Dyna-Q** also remembers what happened for each observed cell and action. After a real move it samples past transitions and repeats the same update. This lets information travel back through the maze before the robot walks those corridors again.

[Q-Learning policy and heatmap](results/q-learning.svg) · [Dyna-Q policy and heatmap](results/dyna-q.svg)

![Dyna-Q learned policy and state values](results/dyna-q.svg)

## What did planning buy?

On the original map, both learners finished in **22 moves with zero collisions** after 100 training episodes with seed 7. The random baseline averaged 475.72 moves including timeouts at 500 moves across seeds 0–99.

For the planning experiment we checked the greedy route after each episode. The table shows median training effort up to the first shortest route across seeds 7–11. Evaluation moves are excluded.

| Planning updates per move | Real moves | Total Q updates |
| ---: | ---: | ---: |
| 0 (Q-Learning) | 1,978 | 1,978 |
| 5 | 638 | 3,828 |
| 10 | 499 | 5,489 |
| 50 | 235 | 11,985 |

More planning saved real moves but increased computation. These measurements cover one maze and five seeds. They do not predict wall-clock speed or performance on every new layout.

### Can a hint make learning harder?

With **sparse rewards**, only reaching the goal earns points. All five Q-Learning runs found a shortest path, taking a median of 15,427 training moves.

With **reward shaping**, we added `0.95 * potential(next) - potential(current)` to the sparse reward. The potential is the negative Manhattan distance to the goal. None of the five final greedy policies reached the exit within this training budget. A cell can look close to the goal while a wall forces a long detour. Try changing the episode budget or initial values to investigate this result.

The maze score always uses the original rules, so it stays comparable when the learning signal changes.

## Reproduce the results

| Command | Output |
| --- | --- |
| `python -m unittest -v` | Environment, generation, path, agent and training checks |
| `python agents.py` | Seeded random walk |
| `python main.py` | [Random trials](results/random.csv), [training history](results/training.csv) and [evaluation](results/evaluation.csv) |
| `python experiments.py` | [Planning and reward experiments](results/experiments.csv) |
| `python visualization.py` | Policy maps, value heatmaps and training animation |

Training and random walks stop after 500 moves per episode. A frozen greedy policy stops early if it revisits a cell, since it would repeat the same decisions forever on this deterministic map.
