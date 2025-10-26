# DQN-Tic-Tac-Toe

This Python script trains a Deep Q-Network (DQN) agent to play Tic-Tac-Toe.

It consists of three main parts:

1. `TicTacToeEnv`: A class that defines the game's rules, board state, and rewards.

2. `DQNAgent`: A class that contains the neural network (built with Keras) and the Q-learning logic, including an experience replay buffer.

3. `main` block: The training loop that runs 50,000 games, pitting the agent against a random opponent to learn. After training, it allows you to play against the trained AI.

Requirements:
- `numpy`
- `tensorflow`

## How to Run
Simply execute the script from your terminal:
python tic_tac_toe_dqn.py

The script will first go through the training phase, which may take a few minutes. It will print progress every 1,000 games. After training, it will prompt you to play against the AI.
