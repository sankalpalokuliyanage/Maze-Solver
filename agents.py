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
