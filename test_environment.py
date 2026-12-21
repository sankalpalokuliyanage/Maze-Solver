import unittest

from environment import MazeEnvironment


class MazeTests(unittest.TestCase):
    def setUp(self):
        self.env = MazeEnvironment()

    def test_start(self):
        e = self.env
        self.assertEqual((e.rows, e.cols, e.num_states, e.num_actions), (10, 10, 100, 4))
        self.assertEqual(e.state, (0, 0))
        self.assertEqual(e.goal, (9, 9))
        self.assertTrue(e.is_solvable())
        self.assertEqual(e.steps, 0)

    def test_wall_and_edges(self):
        e = self.env
        for action in (e.DOWN, e.UP, e.LEFT):
            self.assertEqual(e.step(action), ((0, 0), -5, False))
        self.assertEqual((e.steps, e.collisions, e.score), (3, 3, -15))

    def test_move_and_render(self):
        e = self.env
        self.assertEqual(e.step(e.RIGHT), ((0, 1), -1, False))
        self.assertTrue(e.render().startswith("S R ."))
        self.assertEqual(e.state_id, 1)
        self.assertEqual(e.step(e.LEFT), ((0, 0), -1, False))

    def test_default_route(self):
        e = self.env
        for key in "RRDDLLDDRRRRRRDDRRRDDD":
            state, reward, done = e.step("UDLR".index(key))
        self.assertEqual((state, reward, done), ((9, 9), 100, True))
        self.assertEqual((e.steps, e.collisions, e.score), (22, 0, 79))
        with self.assertRaises(RuntimeError):
            e.step(e.UP)
        self.assertEqual(e.reset(), e.start)
        self.assertFalse(e.done)

    def test_reset(self):
        e = self.env
        e.step(e.DOWN)
        e.step(e.RIGHT)
        e.reset()
        self.assertEqual((e.steps, e.score, e.collisions, e.state_id), (0, 0, 0, 0))

    def test_custom_rectangular_maze(self):
        e = MazeEnvironment(("..G", "S##"))
        self.assertEqual(e.state_id, 3)
        for action in (e.UP, e.RIGHT, e.RIGHT):
            e.step(action)
        self.assertEqual(e.score, 98)
        self.assertTrue(e.done)

    def test_bad_maps(self):
        for maze in [(), ("",), ("SG", "."), ("S#G",), ("SSG",), ("G.",), ("S?G",)]:
            with self.subTest(maze=maze), self.assertRaises(ValueError):
                MazeEnvironment(maze)

    def test_invalid_actions(self):
        for action in (-1, 4):
            with self.assertRaises(ValueError):
                self.env.step(action)
        for action in (True, "up", 1.5):
            with self.assertRaises(TypeError):
                self.env.step(action)
        self.assertEqual(self.env.steps, 0)


if __name__ == "__main__":
    unittest.main()
