"""Drivers receive positions and actions, never a map or reference path."""
from random import Random


class RandomAgent:
    def __init__(self, seed=None):
        self.rng = Random(seed)

    def choose_action(self, state, *, explore=True):
        return self.rng.randrange(4)


if __name__ == "__main__":
    from environment import MazeEnvironment

    env = MazeEnvironment()
    agent = RandomAgent(7)
    for _ in range(500):
        env.step(agent.choose_action(env.state))
        if env.done:
            break
    print(env.render())
    print(f"Steps {env.steps} | Collisions {env.collisions} | Exit {env.done}")


class QLearningAgent:
    def __init__(self, seed=None, alpha=0.5, gamma=0.95, epsilon=0.1):
        if not (0 < alpha <= 1 and 0 <= gamma < 1 and 0 <= epsilon <= 1):
            raise ValueError("Check learning rate, discount and exploration probability.")
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.rng = Random(seed)
        self.q = {}
        self.updates = 0

    def values(self, state):
        return self.q.get(state, (0.0,) * 4)

    def choose_action(self, state, *, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(4)
        row = self.values(state)
        best = max(row)
        if not explore:
            return row.index(best)
        return self.rng.choice([a for a, value in enumerate(row) if value == best])

    def _backup(self, state, action, reward, new, done):
        target = reward if done else reward + self.gamma * max(self.values(new))
        row = self.q.setdefault(state, [0.0] * 4)
        row[action] += self.alpha * (target - row[action])
        self.updates += 1

    def update(self, state, action, reward, new, done):
        self._backup(state, action, reward, new, done)
