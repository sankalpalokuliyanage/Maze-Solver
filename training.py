"""Keep the learning signal separate from the maze's original score."""
from dataclasses import dataclass

from agents import RandomAgent

MODES = ("standard", "sparse", "shaped")


def signal(mode, state, new, done, reward, goal, gamma):
    if mode == "standard":
        return reward
    sparse = 100 if done else 0
    if mode == "sparse":
        return sparse
    if mode != "shaped":
        raise ValueError("Unknown reward mode")

    def potential(cell):
        return -sum(abs(x-y) for x, y in zip(cell, goal))

    return sparse + gamma * potential(new) - potential(state)


@dataclass
class Run:
    path: list
    success: bool
    score: int
    collisions: int
    learning_return: float

    @property
    def steps(self):
        return len(self.path) - 1


def run(env, agent, *, learn=False, limit=500, mode="standard"):
    if limit < 1 or mode not in MODES:
        raise ValueError("Supply a positive step limit and a valid reward mode.")
    path = [env.reset()]
    total = 0.0
    seen = set()
    for _ in range(limit):
        state = env.state
        # A frozen deterministic policy cannot escape a repeated state.
        if not learn and not isinstance(agent, RandomAgent):
            if state in seen:
                break
            seen.add(state)
        action = agent.choose_action(state, explore=learn)
        new, reward, done = env.step(action)
        path.append(new)
        value = signal(mode, state, new, done, reward, env.goal, getattr(agent, "gamma", 0.95))
        total += value
        if learn:
            agent.update(state, action, value, new, done)
        if done:
            break
    return Run(path, env.done, env.score, env.collisions, total)


def train(env, agent, episodes=100, mode="standard", limit=500, watch=None):
    if episodes < 1:
        raise ValueError("Train for at least one episode.")
    history = []
    interactions = 0
    for episode in range(1, episodes + 1):
        trial = run(env, agent, learn=True, mode=mode, limit=limit)
        interactions += trial.steps
        check = run(env, agent, limit=limit)
        history.append(dict(episode=episode, steps=trial.steps, score=trial.score,
                            collisions=trial.collisions, success=int(trial.success),
                            learning_return=round(trial.learning_return, 4),
                            interactions=interactions, updates=agent.updates,
                            greedy_steps=check.steps if check.success else None))
        if watch:
            watch(episode, agent, check)
    return history
