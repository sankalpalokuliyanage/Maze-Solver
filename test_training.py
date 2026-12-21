import unittest
from copy import deepcopy

from agents import DynaQAgent, QLearningAgent
from environment import MazeEnvironment
from training import run, signal, train


class TrainingTests(unittest.TestCase):
    def test_zero_planning_matches_q_learning(self):
        e = MazeEnvironment()
        a, b = QLearningAgent(7), DynaQAgent(7, planning_steps=0)
        self.assertEqual(train(e, a, 20), train(e, b, 20))
        self.assertEqual(a.q, b.q)

    def test_evaluation_and_exit(self):
        e, a = MazeEnvironment(), DynaQAgent(7)
        h = train(e, a)
        before = deepcopy(a.q)
        test = run(e, a)
        self.assertTrue(test.success)
        self.assertEqual(test.steps, len(e.shortest_path())-1)
        self.assertEqual(h[-1]["updates"], 11*h[-1]["interactions"])
        self.assertEqual(before, a.q)

    def test_timeout_and_cycle(self):
        e, a = MazeEnvironment(), QLearningAgent(7)
        self.assertFalse(run(e, a, learn=True, limit=1).success)
        self.assertEqual(run(e, QLearningAgent()).steps, 1)

    def test_shaping_telescopes(self):
        # A two-step route and a four-step detour have the same discounted bonus.
        for path in [[0, 1, 2], [0, 1, 0, 1, 2]]:
            bonus = 0
            for i, (x, y) in enumerate(zip(path, path[1:])):
                args = (x, 0), (y, 0), y == 2, -1, (2, 0), 0.95
                bonus += 0.95**i * (signal("shaped", *args)-signal("sparse", *args))
            self.assertAlmostEqual(bonus, 2)
