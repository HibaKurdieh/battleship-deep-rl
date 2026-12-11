
import argparse
import random
from pathlib import Path

import numpy as np
import torch

from battleship_env import BattleshipEnv
from dqn_agent import DQNAgent


NUM_GAMES = 1000
BASE_DIR = Path(__file__).resolve().parent


def evaluate_random(seed):
    env = BattleshipEnv(seed=seed)
    rng = random.Random(seed + 1)

    turns = []

    for _ in range(NUM_GAMES):
        env.reset()

        while not env.done:
            action = rng.choice(env.legal_actions())
            env.step(action)

        turns.append(env.turns)

    return np.mean(turns)


def evaluate_dqn(model_path, seed):
    env = BattleshipEnv(seed=seed)
    agent = DQNAgent()

    agent.main_network.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )
    )

    agent.main_network.eval()
    turns = []

    for _ in range(NUM_GAMES):
        state = env.reset()

        while not env.done:
            action = agent.select_action(
                state, epsilon=0.0
            )

            state, _, _ = env.step(action)

        turns.append(env.turns)

    return np.mean(turns)


def evaluate(compare=False, seed=None):
    torch.set_num_threads(1)

    if seed is None:
        seed = random.SystemRandom().randrange(2**32)

    if compare:
        models = {
            "Gamma 0.90": "battleship_dqn_gamma09.pth",
            "Gamma 0.85": "battleship_dqn_gamma085.pth",
            "Gamma 0.80": "battleship_dqn_gamma08.pth"
        }
    else:
        models = {
            "Final DQN": "battleship_dqn.pth"
        }

    for filename in models.values():
        if not (BASE_DIR / filename).is_file():
            raise FileNotFoundError(filename)

    random_avg = evaluate_random(seed)

    print("\nEvaluation results")
    print(f"Boards per agent: {NUM_GAMES}")
    print(f"Evaluation seed: {seed}")
    print(f"Random average turns: {random_avg:.2f}")
    print("-" * 60)

    results = []

    for name, filename in models.items():
        dqn_avg = evaluate_dqn(
            BASE_DIR / filename, seed
        )

        improvement = (
            (random_avg - dqn_avg) / random_avg * 100
        )

        results.append((name, dqn_avg, improvement))

        print(
            f"{name} | "
            f"Avg turns: {dqn_avg:.2f} | "
            f"Improvement: {improvement:.2f}%"
        )

    if compare:
        best = min(results, key=lambda result: result[1])

        print("-" * 60)
        print(f"Best model: {best[0]}")
        print(f"Average turns: {best[1]:.2f}")
        print(f"Improvement: {best[2]:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    evaluate(compare=args.compare, seed=args.seed)
