"""Explore a maze manually or replay a trained policy."""
import tkinter as tk
from tkinter import ttk

from agents import RandomAgent, QLearningAgent, DynaQAgent
from environment import MazeEnvironment
from generator import generate_maze
from training import train


class Simulator:
    def __init__(self, root):
        self.root = root
        root.title("Maze Solver")
        root.configure(bg="#10192c")
        self.timer = None
        self.seed = 0
        self.mode = tk.StringVar(value="Manual")
        self.hint = tk.BooleanVar()
        bar = ttk.Frame(root, padding=10)
        bar.pack(fill="x")
        options = ttk.Combobox(bar, textvariable=self.mode, state="readonly",
                               values=("Manual", "Random", "Q-Learning", "Dyna-Q"), width=13)
        options.pack(side="left")
        options.bind("<<ComboboxSelected>>", lambda _: self.reset())
        for label, callback in (("New maze", self.generate), ("Original", self.original),
                                ("Replay", self.reset), ("Step", self.step)):
            ttk.Button(bar, text=label, command=callback, width=9).pack(side="left")
        self.play = ttk.Button(bar, text="Run", command=self.toggle, width=8)
        self.play.pack(side="left")
        ttk.Checkbutton(bar, text="BFS", variable=self.hint, command=self.draw).pack(side="left")
        self.canvas = tk.Canvas(root, width=480, height=480, bg="#10192c", highlightthickness=0)
        self.canvas.pack(pady=12)
        self.info = tk.Label(root, bg="#10192c", fg="#95f1da", font=("Segoe UI", 12))
        self.info.pack(pady=10)
        root.bind("<KeyPress>", self.key)
        self.original()

    def original(self):
        self.load(MazeEnvironment(), "Original")

    def generate(self):
        self.seed += 1
        self.load(MazeEnvironment(generate_maze(seed=self.seed)), f"Seed {self.seed}")

    def load(self, env, name):
        self.env, self.name = env, name
        self.path = env.shortest_path()
        self.models = {}
        self.reset()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play.configure(text="Run")

    def reset(self):
        self.pause()
        mode = self.mode.get()
        if mode in ("Q-Learning", "Dyna-Q") and mode not in self.models:
            learner = QLearningAgent if mode == "Q-Learning" else DynaQAgent
            self.models[mode] = learner(seed=7)
            train(self.env, self.models[mode])
        self.agent = self.models.get(mode, RandomAgent(seed=7))
        self.trail = {self.env.reset()}
        self.finished = False
        self.draw()

    def key(self, event):
        keys = ("up", "down", "left", "right", "w", "s", "a", "d")
        key = event.keysym.lower()
        if self.mode.get() == "Manual" and key in keys:
            self.step(keys.index(key) % 4)
            return "break"

    def step(self, action=None):
        if self.finished:
            return
        if action is None:
            if self.mode.get() == "Manual":
                return
            action = self.agent.choose_action(self.env.state, explore=False)
        state, _, done = self.env.step(action)
        loop = self.mode.get() in self.models and state in self.trail
        self.trail.add(state)
        self.finished = done or loop or self.env.steps >= 500
        if self.finished:
            self.pause()
        self.draw()

    def toggle(self):
        if self.timer is not None:
            self.pause()
        elif not self.finished and self.mode.get() != "Manual":
            self.play.configure(text="Pause")
            self.tick()

    def tick(self):
        self.timer = None
        self.step()
        if not self.finished:
            self.timer = self.root.after(100, self.tick)

    def draw(self):
        c, env = self.canvas, self.env
        c.delete("all")
        for r, row in enumerate(env.maze):
            for col, tile in enumerate(row):
                x, y = 48 * col + 24, 48 * r + 24
                pos = (r, col)
                color = "#176763" if pos in self.trail else "#253956"
                if tile == "#":
                    color = "#0a1120"
                c.create_rectangle(x-22, y-22, x+22, y+22, fill=color, outline="")
                if pos == env.state:
                    c.create_oval(x-15, y-15, x+15, y+15, fill="#ffd06e", outline="")
                    for dx in (-6, 6):
                        c.create_oval(x+dx-2, y-4, x+dx+2, y+2, fill="#10192c")
                elif tile in "SG":
                    c.create_text(x, y, text=tile, fill="#86ffcd", font=("Segoe UI", 18, "bold"))
                elif self.hint.get() and pos in self.path:
                    c.create_oval(x-4, y-4, x+4, y+4, fill="#83caff", outline="")
        manual = self.mode.get() == "Manual"
        status = "WASD or arrow keys" if manual else "Step or Run"
        if self.finished:
            status = "Goal reached" if env.done else "Limit reached" if env.steps >= 500 else "Policy loop"
        enabled = "disabled" if manual or self.finished else "normal"
        self.play.configure(state=enabled)
        self.info.configure(text=f"{self.name}    /    BFS {len(self.path)-1}    /    {status}\n"
                                 f"Moves {env.steps}     Score {env.score}     Collisions {env.collisions}")


if __name__ == "__main__":
    window = tk.Tk()
    Simulator(window)
    window.mainloop()
