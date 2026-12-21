import unittest

import agents


class AgentTests(unittest.TestCase):
    def test_random_replay(self):
        a, b = agents.RandomAgent(1), agents.RandomAgent(1)
        actions = [a.choose_action((0, 0)) for _ in range(100)]
        self.assertEqual(set(actions), set(range(4)))
        self.assertEqual(actions, [b.choose_action((1, 1)) for _ in actions])
