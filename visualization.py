"""Draw policy, value and animated training reports with standard SVG."""
from xml.etree import ElementTree as ET

from agents import DynaQAgent, QLearningAgent
from environment import MazeEnvironment
from main import RESULTS
from training import train

NAVY, PAPER, GOLD, MINT = "#0b1930", "#f5f7fc", "#ffcd64", "#6ae6c6"


def text(g, x, y, content, size=16, color=PAPER):
    ET.SubElement(g, "text", x=str(x), y=str(y), fill=color,
                  **{"font-size": str(size), "text-anchor": "middle"}).text = str(content)


def tile(g, x, y, width, height, color):
    ET.SubElement(g, "rect", x=str(x), y=str(y), width=str(width),
                  height=str(height), rx="4", fill=color)


def heat(value):
    fraction = max(0, min(1, (value+20)/120))
    return "#%02x%02x%02x" % tuple(round(a+(b-a)*fraction)
                                   for a, b in zip((42, 44, 90), (12, 145, 126)))


def board(g, left, env, agent, run, values=False):
    for r, row in enumerate(env.maze):
        for c, cell in enumerate(row):
            state = r, c
            x, y = left+42*c, 133+42*r
            v = max(agent.values(state))
            color = heat(v) if values else "#243d59"
            if cell == "#":
                color = "#101f35"
            elif cell == "G":
                color = GOLD
            elif state not in agent.q:
                color = "#344157"
            elif not values and state in run.path:
                color = "#126958"
            tile(g, x, y, 39, 39, color)
            if cell == "#":
                continue
            if cell == "G":
                text(g, x+20, y+26, "G", 18, NAVY)
            elif state not in agent.q:
                text(g, x+20, y+25, "·")
            elif values:
                text(g, x+20, y+25, round(v), 14)
            else:
                move = agent.choose_action(state, explore=False)
                text(g, x+20, y+26, "↑↓←→"[move], 21)
            if cell == "S":
                ET.SubElement(g, "rect", x=str(x), y=str(y), width="39", height="39",
                              rx="4", fill="none", stroke=GOLD, **{"stroke-width": "2"})


def sheet(title):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                     viewBox="0 0 960 632", **{"font-family": "Arial, sans-serif"})
    ET.SubElement(svg, "title").text = title
    tile(svg, 0, 0, 960, 632, NAVY)
    text(svg, 480, 43, title, 28)
    return svg


def export():
    RESULTS.mkdir(exist_ok=True)
    env = MazeEnvironment()
    milestones = [0, 1, 2, 3, 5, 8, 12, 20, 40, 100]
    movie = sheet("Learning the maze   /   Seed 7")
    groups = {}
    for i, episode in enumerate(milestones):
        g = ET.SubElement(movie, "g", opacity="1" if episode == 100 else "0")
        groups[episode] = g
        frames = ["1" if j == i else "0" for j in range(len(milestones))]
        ET.SubElement(g, "animate", attributeName="opacity", calcMode="discrete",
                      values=";".join(frames), dur="18s", repeatCount="indefinite")
        text(g, 480, 78, f"After {episode} episodes", 19, GOLD)
    text(movie, 480, 584, "Green = greedy walk    /    Gold outline = start    /    G = exit    /    Dot = unseen")
    text(movie, 480, 610, "Arrows show the current policy. A repeated position stops the evaluation.", 15, MINT)
    from training import run
    for name, agent in [("Q-Learning", QLearningAgent(7)), ("Dyna-Q", DynaQAgent(7))]:
        left = 32 if name == "Q-Learning" else 510

        def snapshot(episode, driver, check):
            if episode in groups:
                g = groups[episode]
                result = f"{check.steps} steps" if check.success else "loop"
                text(g, left+209, 113, f"{name}   /   {result}", 20, MINT)
                board(g, left, env, driver, check)

        snapshot(0, agent, run(env, agent))
        train(env, agent, watch=snapshot)
        check = run(env, agent)
        svg = sheet(name + "   /   After 100 training episodes")
        text(svg, 241, 100, "Greedy policy", 21, MINT)
        text(svg, 719, 100, "Highest Q-value per cell", 21, MINT)
        board(svg, 32, env, agent, check)
        board(svg, 510, env, agent, check, values=True)
        text(svg, 480, 583, "Gold outline = start    /    Green path = greedy walk    /    G = exit    /    Dot = unseen")
        text(svg, 480, 610, "Values are rounded. Brighter teal indicates a higher estimated discounted return.", 15, MINT)
        ET.ElementTree(svg).write(RESULTS / (name.lower()+".svg"), encoding="utf-8")
    ET.ElementTree(movie).write(RESULTS / "learning.svg", encoding="utf-8")


if __name__ == "__main__":
    export()
