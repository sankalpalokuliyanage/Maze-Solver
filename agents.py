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


class DynaQAgent(QLearningAgent):
    """Remember the most recent outcome for each observed position and move."""

    def __init__(self, seed=None, planning_steps=10, **kwargs):
        super().__init__(seed=seed, **kwargs)
        if type(planning_steps) is not int or planning_steps < 0:
            raise ValueError("Planning steps must be a nonnegative integer.")
        self.planning_steps = planning_steps
        self.model = {}
        self.keys = []
        # Planning must not consume the stream used for exploration.
        self.planner = Random(None if seed is None else seed + 1000000)

    def update(self, state, action, reward, new, done):
        self._backup(state, action, reward, new, done)
        key = (state, action)
        if key not in self.model:
            self.keys.append(key)
        self.model[key] = (reward, new, done)
        for _ in range(self.planning_steps):
            pair = self.planner.choice(self.keys)
            self._backup(*pair, *self.model[pair])
