import unittest
from environment import MazeEnvironment
from generator import generate_maze


class PathTests(unittest.TestCase):
    def test_paths(self):
        for env in [MazeEnvironment(), MazeEnvironment(generate_maze(seed=4))]:
            path = env.shortest_path()
            self.assertEqual(path[0], env.start)
            self.assertEqual(path[-1], env.goal)
            self.assertEqual(env.steps, 0)
            for (r, c), (y, x) in zip(path, path[1:]):
                env.step(env.MOVES.index((y-r, x-c)))
            self.assertTrue(env.done)
            self.assertEqual(env.collisions, 0)

    def test_shortest_of_two_routes(self):
        self.assertEqual(len(MazeEnvironment(("S.G", "...")).shortest_path()), 3)
