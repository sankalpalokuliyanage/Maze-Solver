import unittest

import agents


class AgentTests(unittest.TestCase):
    def test_random_replay(self):
        a, b = agents.RandomAgent(1), agents.RandomAgent(1)
        actions = [a.choose_action((0, 0)) for _ in range(100)]
        self.assertEqual(set(actions), set(range(4)))
        self.assertEqual(actions, [b.choose_action((1, 1)) for _ in actions])

    def test_real_updates(self):
        a = agents.QLearningAgent(alpha=1, gamma=0.9)
        a.update((0, 1), 3, 100, (0, 2), True)
        a.update((0, 0), 3, -1, (0, 1), False)
        self.assertEqual(a.values((0, 0))[3], 89)
        self.assertEqual(a.choose_action((0, 0), explore=False), 3)
        self.assertEqual(a.updates, 2)

    def test_planning(self):
        a = agents.DynaQAgent(seed=1, planning_steps=2)
        a.update((0, 0), 3, 100, (0, 1), True)
        self.assertEqual(a.values((0, 0))[3], 87.5)
        a.update((0, 0), 3, 100, (0, 1), True)
        self.assertEqual(len(a.keys), 1)
        self.assertEqual(a.updates, 6)
        with self.assertRaises(ValueError):
            agents.DynaQAgent(planning_steps=-1)
