
import random
from collections import deque

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    """CNN that predicts one Q-value for each board square."""

    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 64),
            nn.ReLU(),
            nn.Linear(64, 25)
        )

    @staticmethod
    def encode_observation(x):
        """Convert observations into four binary channels."""

        return torch.cat(
            [(x == value).float() for value in (0, -1, 1, 2)],
            dim=1
        )

    def forward(self, x):
        return self.layers(self.encode_observation(x))


class DQNAgent:

    def __init__(self, gamma=0.99, learning_rate=0.001,
                 batch_size=64, buffer_size=10000,
                 target_update_freq=200, seed=None):

        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.rng = random.Random(seed)
        self.augmentation_rng = random.Random(seed)

        if seed is not None:
            torch.manual_seed(seed)

        self.main_network = QNetwork()
        self.target_network = QNetwork()

        self.update_target_network()
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(
            self.main_network.parameters(),
            lr=learning_rate
        )

        self.loss_fn = nn.MSELoss()
        self.replay_buffer = deque(maxlen=buffer_size)
        self.training_steps = 0

    def update_target_network(self):
        """Copy main network weights to the target network."""

        self.target_network.load_state_dict(
            self.main_network.state_dict()
        )

    def select_action(self, observation, epsilon=0.0):
        """Choose a legal action using epsilon-greedy."""

        legal_actions = np.flatnonzero(
            observation.ravel() == 0
        )

        if len(legal_actions) == 0:
            raise ValueError("No legal actions available.")

        # Exploration
        if self.rng.random() < epsilon:
            return int(
                self.rng.choice(legal_actions.tolist())
            )

        # Exploitation
        state = torch.as_tensor(
            observation,
            dtype=torch.float32
        ).reshape(1, 1, 5, 5)

        with torch.no_grad():

            q_values = self.main_network(state).squeeze(0)

            # Mask previously attempted squares
            legal_mask = state.reshape(25) == 0

            q_values = q_values.masked_fill(
                ~legal_mask,
                -torch.inf
            )

        return int(q_values.argmax().item())

    def remember(self, state, action, reward, next_state, done):
        """Store an independent copy of a transition."""

        self.replay_buffer.append((
            state.copy(),
            action,
            reward,
            next_state.copy(),
            done
        ))

    @staticmethod
    def transform_transition(transition, k, flip):
        """Apply board symmetry to states and action."""

        state, action, reward, next_state, done = transition

        # Rotate both observations
        state = np.rot90(state, k)
        next_state = np.rot90(next_state, k)

        # Rotate the action
        row, col = divmod(action, 5)

        for _ in range(k):
            row, col = 4 - col, row

        # Optional horizontal reflection
        if flip:
            state = np.fliplr(state)
            next_state = np.fliplr(next_state)
            col = 4 - col

        return (
            state.copy(),
            row * 5 + col,
            reward,
            next_state.copy(),
            done
        )

    def train_step(self):
        """Sample a minibatch and perform one DQN update."""

        if len(self.replay_buffer) < self.batch_size:
            return None

        # Sample experiences
        batch = self.rng.sample(
            self.replay_buffer,
            self.batch_size
        )

        # Data augmentation using eight board symmetries
        batch = [
            self.transform_transition(
                transition,
                self.augmentation_rng.randrange(4),
                self.augmentation_rng.choice([False, True])
            )
            for transition in batch
        ]

        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert experiences to tensors
        states = torch.as_tensor(
            np.stack(states),
            dtype=torch.float32
        ).unsqueeze(1)

        next_states = torch.as_tensor(
            np.stack(next_states),
            dtype=torch.float32
        ).unsqueeze(1)

        actions = torch.tensor(
            actions,
            dtype=torch.long
        )

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32
        )

        dones = torch.tensor(
            dones,
            dtype=torch.bool
        )

        # Predicted Q-values for selected actions
        predictions = self.main_network(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # Calculate targets using the target network
        with torch.no_grad():

            next_values = self.target_network(next_states)

            # Ignore illegal next actions
            legal_mask = next_states.reshape(-1, 25) == 0

            next_values = next_values.masked_fill(
                ~legal_mask,
                -torch.inf
            )

            best_next = next_values.max(dim=1).values

            # Terminal states have no future reward
            best_next = torch.where(
                dones,
                torch.zeros_like(best_next),
                best_next
            )

            targets = rewards + self.gamma * best_next

        # Calculate prediction error
        loss = self.loss_fn(predictions, targets)

        # Update main network weights
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.training_steps += 1

        # Periodically synchronize the target network
        if self.training_steps % self.target_update_freq == 0:
            self.update_target_network()

        return loss.item()


if __name__ == "__main__":

    agent = DQNAgent(seed=11)

    observation = np.zeros(
        (5, 5),
        dtype=np.float32
    )

    state = torch.from_numpy(
        observation
    ).reshape(1, 1, 5, 5)

    with torch.no_grad():
        q_values = agent.main_network(state)

    print("Network output shape:", q_values.shape)
    print("Selected action:", agent.select_action(observation))
    print("DQN agent initialized successfully.")
