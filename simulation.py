import tkinter as tk
from pathlib import Path

import numpy as np
import torch

from battleship_env import BattleshipEnv
from dqn_agent import DQNAgent


MODEL_PATH = Path(__file__).resolve().parent / "battleship_dqn.pth"
DELAY_MS = 450


class BattleshipSimulation:
    def __init__(self, root):
        self.root = root
        self.root.title("Battleship RL - DQN Simulation")
        self.root.resizable(False, False)

        torch.set_num_threads(1)
        self.env = BattleshipEnv()
        self.agent = DQNAgent()
        self.agent.main_network.load_state_dict(
            torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        )
        self.agent.main_network.eval()

        self.timer = None
        self.cells = []
        self.stats = tk.StringVar()
        self.status = tk.StringVar()

        tk.Label(root, text="Battleship - Trained DQN",
                 font=("Arial", 18, "bold")).pack(pady=12)
        tk.Label(root, textvariable=self.stats,
                 font=("Arial", 11)).pack(pady=5)

        board = tk.Frame(root)
        board.pack(padx=20, pady=10)
        for row in range(5):
            for col in range(5):
                cell = tk.Label(board, width=7, height=3,
                                font=("Arial", 12, "bold"))
                cell.grid(row=row, column=col, padx=2, pady=2)
                self.cells.append(cell)

        tk.Label(root, text="? Unknown   |   X Miss   |   H Hit   |   S Sinking shot").pack()
        tk.Label(root, textvariable=self.status).pack(pady=10)

        controls = tk.Frame(root)
        controls.pack(pady=(0, 15))
        self.next_button = tk.Button(controls, text="Next Move", command=self.next_move)
        self.next_button.pack(side="left", padx=4)
        self.play_button = tk.Button(controls, text="Auto Play", command=self.toggle_play)
        self.play_button.pack(side="left", padx=4)
        tk.Button(controls, text="New Game", command=self.reset).pack(side="left", padx=4)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.reset()

    def reset(self):
        self.pause()
        self.state = self.env.reset()
        self.total_reward = 0
        self.status.set("New random board. Ready to play.")
        self.refresh()

    def refresh(self):
        styles = {
            0: ("?", "#e2e8f0", "#334155"),
            -1: ("X", "#ef4444", "white"),
            1: ("H", "#16a34a", "white"),
            2: ("S", "#2563eb", "white"),
        }
        for cell, value in zip(self.cells, self.state.ravel()):
            text, bg, fg = styles[int(value)]
            cell.config(text=text, bg=bg, fg=fg)

        sunk = int(np.count_nonzero(self.state == self.env.SINK))
        self.stats.set(f"Turns: {self.env.turns}   |   Reward: {self.total_reward}   |   Ships sunk: {sunk}/2")
        self.next_button.config(state="disabled" if self.env.done or self.timer is not None else "normal")
        self.play_button.config(state="disabled" if self.env.done else "normal")

    def next_move(self):
        if self.env.done:
            return

        action = self.agent.select_action(self.state, epsilon=0.0)
        self.state, reward, done = self.env.step(action)
        self.total_reward += reward
        row, col = divmod(action, 5)
        outcome = {-1: "Miss", 5: "Hit", 25: "Ship sunk"}[reward]
        self.status.set(f"Shot ({row + 1}, {col + 1}): {outcome} ({reward:+d})")

        if done:
            self.pause()
            self.status.set(f"Both ships sunk in {self.env.turns} turns!")
        self.refresh()

    def toggle_play(self):
        if self.timer is not None:
            self.pause()
            self.refresh()
        elif not self.env.done:
            self.play_button.config(text="Pause")
            self.timer = self.root.after(DELAY_MS, self.auto_move)
            self.refresh()

    def auto_move(self):
        self.timer = None
        self.next_move()
        if not self.env.done:
            self.timer = self.root.after(DELAY_MS, self.auto_move)
            self.refresh()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.config(text="Auto Play")

    def close(self):
        self.pause()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    BattleshipSimulation(root)
    root.mainloop()

# python simulation.py