"""Carve a connected maze with randomized depth-first search."""
from random import Random

from environment import MazeEnvironment


def generate_maze(rows=10, cols=10, seed=None):
    """Return a tuple of rows accepted by MazeEnvironment."""
    if any(type(n) is not int or n < 3 for n in (rows, cols)):
        raise ValueError("Use integer dimensions of at least 3.")
    rng = Random(seed)
    grid = [["#"] * cols for _ in range(rows)]
    grid[0][0] = "."
    stack = [(0, 0)]
    while stack:
        r, c = stack[-1]
        # Jump over a wall to an unvisited room on the even-coordinate lattice.
        options = []
        for dr, dc in MazeEnvironment.MOVES:
            y, x = r + 2*dr, c + 2*dc
            if 0 <= y < rows and 0 <= x < cols and grid[y][x] == "#":
                options.append((y, x))
        if not options:
            stack.pop()
            continue
        y, x = rng.choice(options)
        grid[(r+y)//2][(c+x)//2] = grid[y][x] = "."
        stack.append((y, x))

    # Extend the last room to the corner on even-sized boards.
    r = 2 * ((rows-1)//2)
    grid[r][-1] = "."
    grid[0][0], grid[-1][-1] = "S", "G"
    return tuple("".join(row) for row in grid)


if __name__ == "__main__":
    print(MazeEnvironment(generate_maze()).render())
