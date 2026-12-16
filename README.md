# Battleship RL

A reinforcement learning agent trained to play a simplified version of Battleship using Deep Q-Learning (DQN) and PyTorch.

## Project Overview

The agent learns to locate and sink two hidden ships on a 5×5 board while minimizing the number of turns.

Ship positions are randomly generated for each episode. The agent learns entirely from its interactions with the environment, without access to hidden ship locations or handcrafted playing strategies.

## Features

- Custom Battleship environment
- Deep Q-Network with a CNN architecture without pooling
- Multi-channel board representation
- Experience Replay and Target Network
- Epsilon-Greedy exploration
- Symmetry-based Data Augmentation
- Random baseline evaluation
- Interactive GUI simulation
- Environment unit tests

## Model Architecture

The network receives four binary channels representing unknown squares, misses, hits, and sinking shots.

| Layer | Configuration |
|---|---|
| Input | 4 × 5 × 5 |
| Conv2D + ReLU | 16 filters, 3 × 3 |
| Conv2D + ReLU | 32 filters, 3 × 3 |
| Flatten | 800 |
| Fully Connected + ReLU | 64 neurons |
| Output | 25 Q-values |

## Training Configuration

| Parameter | Value |
|---|---|
| Algorithm | DQN |
| Framework | PyTorch |
| Training Episodes | 5,000 |
| Discount Factor | 0.8 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | MSE |
| Batch Size | 64 |
| Replay Buffer | 10,000 |
| Target Network Update | Every 200 training steps |
| Data Augmentation | 8 board symmetries |

## Final Results

The final model was evaluated on 5,000 newly generated random boards.

| Agent | Average Turns |
|---|---:|
| Random Agent | 22.76 |
| Trained DQN Agent | 11.75 |

**The trained agent achieved approximately 48.39% fewer turns compared to the random baseline.**

## Model Improvements

Several experiments were conducted to improve training performance:

- Discount factor tuning
- Symmetry-based Data Augmentation
- Multi-channel state representation
- Learning rate decay

The final model uses a fixed learning rate, as learning rate decay did not improve performance in the comparison experiment.

## Project Diagrams

### Project Overview

![Project Overview](diagrams/Project_Overview.png)

### DQN Architecture and Training

![DQN Architecture](diagrams/DQN_Architecture_and_Training.png)

### Training Lifecycle

![Training Lifecycle](diagrams/Training_Lifecycle.png)


## Installation

`pip install -r requirements.txt`

## Usage

**Train the agent**

`python train.py --episodes 5000`

**Evaluate the trained model**

`python evaluate.py`

**Launch the simulation**

`python simulation.py`

**Run unit tests**

`python -m unittest test_environment -v`

## Limitations

Although the trained agent significantly outperforms the random baseline, it does not always select the optimal action. Its decisions are based on learned Q-values rather than explicit logical rules.

## Academic Context

Developed as part of the Reinforcement Learning in AI course at Azrieli – Jerusalem College of Engineering.

**Author:** Hiba Kurdieh

**Lecturer:** Dr. Zur Luria