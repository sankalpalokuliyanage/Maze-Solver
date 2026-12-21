"""A deterministic maze. Run python environment.py to explore it."""
from collections import deque
from numbers import Integral

Position = tuple[int, int]

DEFAULT_MAZE = (
    "S..#......",
    "##.#.####.",
    ".....#....",
    ".#####.###",
    ".......#..",
    "######.#.#",
    ".....#....",
    ".###.####.",
    "...#......",
    "##...####G",
)


class MazeEnvironment:
    """States are (row, column). Only entering G ends an episode."""

    UP, DOWN, LEFT, RIGHT = range(4)
    MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
    num_actions = len(MOVES)
    STEP_REWARD, WALL_REWARD, GOAL_REWARD = -1, -5, 100

    def __init__(self, maze=DEFAULT_MAZE):
        if isinstance(maze, str):
            maze = maze.splitlines()
        self.maze = tuple(maze)
        if not self.maze or not all(isinstance(row, str) and row for row in self.maze):
            raise ValueError("Provide non-empty rows of text.")
        self.rows, self.cols = len(self.maze), len(self.maze[0])
        if any(len(row) != self.cols for row in self.maze):
            raise ValueError("All rows must have the same width.")
        cells = "".join(self.maze)
        if set(cells) - set("SG.#") or cells.count("S") != 1 or cells.count("G") != 1:
            raise ValueError("Use one S, one G, dots for paths and # for walls.")
        self.start = divmod(cells.index("S"), self.cols)
        self.goal = divmod(cells.index("G"), self.cols)
        # Reserve a row for every cell so IDs stay aligned with the map.
        self.num_states = self.rows * self.cols
        self.num_walkable = self.num_states - cells.count("#")
        if not self.is_solvable():
            raise ValueError("The goal is unreachable from the start.")
        self.reset()

    def walkable(self, row: int, col: int) -> bool:
        return (0 <= row < self.rows and 0 <= col < self.cols
                and self.maze[row][col] != "#")

    def is_solvable(self) -> bool:
        """Breadth-first search checks reachability without moving the robot."""
        return bool(self.shortest_path())

    def shortest_path(self) -> list[Position]:
        """Return a shortest route including both endpoints, or [] if blocked."""
        queue = deque([self.start])
        parent = {self.start: None}
        while queue:
            row, col = queue.popleft()
            if (row, col) == self.goal:
                path = []
                cell = self.goal
                while cell is not None:
                    path.append(cell)
                    cell = parent[cell]
                return path[::-1]
            for dr, dc in self.MOVES:
                neighbor = row + dr, col + dc
                if neighbor not in parent and self.walkable(*neighbor):
                    parent[neighbor] = (row, col)
                    queue.append(neighbor)
        return []

    def reset(self) -> Position:
        self.state = self.start
        self.steps = self.collisions = self.score = 0
        return self.state

    @property
    def state_id(self) -> int:
        row, col = self.state
        return row * self.cols + col

    @property
    def done(self) -> bool:
        return self.state == self.goal

    def step(self, action: int) -> tuple[Position, int, bool]:
        """Return (next position, reward, done). A blocked attempt counts as a step."""
        if self.done:
            raise RuntimeError("Exit reached. Call reset() to start again.")
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("Action must be an integer.")
        if not 0 <= action < self.num_actions:
            raise ValueError("Choose UP (0), DOWN (1), LEFT (2) or RIGHT (3).")

        row, col = self.state
        dr, dc = self.MOVES[action]
        target = row + dr, col + dc
        if self.walkable(*target):
            self.state = target
            reward = self.GOAL_REWARD if self.done else self.STEP_REWARD
        else:
            self.collisions += 1
            reward = self.WALL_REWARD
        self.steps += 1
        self.score += reward
        return self.state, reward, self.done

    def render(self) -> str:
        lines = list(self.maze)
        row, col = self.state
        lines[row] = lines[row][:col] + "R" + lines[row][col + 1:]
        return "\n".join(" ".join(line) for line in lines)


def play():
    env = MazeEnvironment()
    keys = {"w": env.UP, "s": env.DOWN, "a": env.LEFT, "d": env.RIGHT}
    print("R robot | S start | G exit | # wall | . path")
    while True:
        print(env.render())
        print(f"State {env.state} | Steps {env.steps} | Hits {env.collisions} | Score {env.score}")
        try:
            key = input("W/A/S/D move, R reset, Q quit: ").strip().lower()
        except EOFError:
            break
        if key == "q":
            break
        if key == "r":
            env.reset()
        elif env.done:
            print("Press R for another run.")
        elif key in keys:
            _, reward, done = env.step(keys[key])
            print(f"Reward {reward:+d}")
            if done:
                print("Exit reached!")
            elif reward == env.WALL_REWARD:
                print("Blocked!")
        else:
            print("Unknown key.")


if __name__ == "__main__":
    play()
