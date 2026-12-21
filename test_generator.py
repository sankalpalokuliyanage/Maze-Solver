import unittest

from environment import MazeEnvironment
from generator import generate_maze


class GeneratorTests(unittest.TestCase):
    def test_connected_even_and_odd_shapes(self):
        for h, w in [(3, 3), (4, 5), (7, 6), (10, 10), (15, 23)]:
            for seed in range(20):
                env = MazeEnvironment(generate_maze(h, w, seed))
                self.assertEqual(env.goal, (h-1, w-1))
                seen = {env.start}
                stack = [env.start]
                while stack:
                    r, c = stack.pop()
                    for dr, dc in env.MOVES:
                        cell = r+dr, c+dc
                        if env.walkable(*cell) and cell not in seen:
                            seen.add(cell)
                            stack.append(cell)
                self.assertEqual(len(seen), env.num_walkable)

    def test_seed(self):
        self.assertEqual(generate_maze(seed=7), generate_maze(seed=7))
        self.assertNotEqual(generate_maze(seed=7), generate_maze(seed=8))

    def test_dimensions(self):
        for n in (2, -1, 3.5, True):
            with self.assertRaises(ValueError):
                generate_maze(cols=n)
