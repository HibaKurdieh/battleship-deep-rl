
import argparse
from pathlib import Path

import numpy as np
import torch

from battleship_env import BattleshipEnv
from dqn_agent import DQNAgent


SEED = 11
EPISODES = 5000
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.999
PRINT_EVERY = 100
MODEL_PATH = Path(__file__).resolve().parent / "battleship_dqn.pth"


def train(episodes=EPISODES):

    # A small CNN can train efficiently with one CPU thread.
    torch.set_num_threads(1)

    env = BattleshipEnv(seed=SEED)
    agent = DQNAgent(seed=SEED, gamma=0.8)

    epsilon = EPSILON_START

    turns_history = []
    rewards_history = []

    for episode in range(1, episodes + 1):

        state = env.reset()
        done = False
        total_reward = 0

        while not done:

            # Choose an action
            action = agent.select_action(state, epsilon)

            # Execute the action
            next_state, reward, done = env.step(action)

            # Store the transition
            agent.remember(
                state, action, reward, next_state, done
            )

            # Train the network
            loss = agent.train_step()

            if loss is not None and not np.isfinite(loss):
                raise RuntimeError(
                    "Training loss is not finite."
                )

            state = next_state
            total_reward += reward

        turns_history.append(env.turns)
        rewards_history.append(total_reward)

        # Print training progress
        if episode % PRINT_EVERY == 0 or episode == episodes:

            print(
                f"Episode {episode}/{episodes} | "
                f"Epsilon: {epsilon:.3f} | "
                f"Avg turns: "
                f"{np.mean(turns_history[-PRINT_EVERY:]):.2f} | "
                f"Avg reward: "
                f"{np.mean(rewards_history[-PRINT_EVERY:]):.2f}",
                flush=True
            )

        # Reduce exploration
        epsilon = max(
            EPSILON_MIN, epsilon * EPSILON_DECAY
        )

    # Save the trained network
    torch.save(
        agent.main_network.state_dict(),
        MODEL_PATH
    )

    print("\nTraining completed.")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train the Battleship DQN agent."
    )

    parser.add_argument(
        "--episodes", type=int, default=EPISODES
    )

    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be positive.")

    train(args.episodes)
