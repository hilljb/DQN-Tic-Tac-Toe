import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input  # <-- MODIFIED: Added Input
from tensorflow.keras.optimizers import Adam  # <-- MODIFIED: Removed .legacy
import random
from collections import deque
import time

# --- Part 1: The Game Environment ---

class TicTacToeEnv:
    """
    A simple Tic-Tac-Toe game environment.
    State: 9-element list (0=empty, 1=AI, -1=Opponent)
    Reward: 1 for AI win, -1 for Opponent win, 0 for draw/ongoing
    """
    def __init__(self):
        self.board = np.zeros(9, dtype=int)
        self.winning_combinations = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
            [0, 4, 8], [2, 4, 6]             # Diagonals
        ]

    def reset(self):
        """Resets the board to an empty state."""
        self.board = np.zeros(9, dtype=int)
        return self.board

    def get_possible_moves(self):
        """Returns a list of indices for empty squares."""
        return [i for i, square in enumerate(self.board) if square == 0]

    def check_game_over(self):
        """
        Checks if the game has ended.
        Returns: (is_over, reward)
        """
        # Check for wins
        for combo in self.winning_combinations:
            if self.board[combo[0]] == self.board[combo[1]] == self.board[combo[2]] != 0:
                reward = 1 if self.board[combo[0]] == 1 else -1
                return True, reward

        # Check for draw (no moves left)
        if len(self.get_possible_moves()) == 0:
            return True, 0  # 0 for a draw

        # Game is not over
        return False, 0

    def step(self, action, player):
        """
        Makes a move on the board.
        'player' is 1 for AI, -1 for Opponent.
        'action' is an index 0-8.
        Returns: (next_state, reward, done)
        """
        # Check for invalid move
        if self.board[action] != 0:
            # This should ideally not be reached if agent.act() is filtering moves,
            # but it's a safeguard, especially for the opponent.
            # We punish the AI heavily if it attempts an illegal move.
            reward = -5
            done = True
            return self.board, reward, done

        # Make the move
        self.board[action] = player
        
        # Check if the game has ended
        done, reward = self.check_game_over()
        
        return self.board, reward, done

    def print_board(self):
        """Prints a human-readable version of the board."""
        symbols = {1: 'X', -1: 'O', 0: ' '}
        board_str = ""
        for i in range(9):
            board_str += f" {symbols[self.board[i]]} "
            if (i + 1) % 3 == 0:
                board_str += "\n"
                if i < 8:
                    board_str += "---+---+---\n"
        print(board_str)

# --- Part 2: The DQN Agent ---

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size      # 9
        self.action_size = action_size    # 9
        
        # Replay buffer
        self.memory = deque(maxlen=10000) # Store 10,000 "experiences"
        
        # Hyperparameters
        self.gamma = 0.95                 # Discount factor for future rewards
        self.epsilon = 1.0                # Initial exploration rate (100% random)
        self.epsilon_min = 0.01           # Minimum exploration rate
        self.epsilon_decay = 0.999        # Decay rate for exploration
        self.learning_rate = 0.001        # Adam optimizer learning rate
        
        self.model = self._build_model()

    def _build_model(self):
        """Builds a simple feed-forward neural network."""
        model = Sequential()
        # MODIFIED: Use Input layer instead of input_dim in the first Dense layer
        model.add(Input(shape=(self.state_size,)))
        model.add(Dense(64, activation='relu'))
        model.add(Dense(64, activation='relu'))
        model.add(Dense(self.action_size, activation='linear')) # Linear output for Q-values
        
        model.compile(loss='mse', # Mean Squared Error for Q-value regression
                      optimizer=Adam(learning_rate=self.learning_rate))
        return model

    def remember(self, state, action, reward, next_state, done):
        """Stores an experience tuple in the replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state, possible_moves):
        """
        Chooses an action using an epsilon-greedy policy.
        """
        if not possible_moves:
            return None # Should not happen if game logic is correct

        # Epsilon-greedy: Explore or Exploit
        if np.random.rand() <= self.epsilon:
            # Explore: choose a random valid move
            return random.choice(possible_moves)
        
        # Exploit: choose the best valid move predicted by the NN
        act_values = self.model.predict(state, verbose=0)
        
        # Filter to only include possible moves
        # We set the Q-value of all *invalid* moves to -infinity
        # so they will never be chosen by argmax.
        valid_q_values = {m: act_values[0][m] for m in possible_moves}
        
        # Return the action (index) with the highest Q-value
        return max(valid_q_values, key=valid_q_values.get)

    def replay(self, batch_size):
        """Trains the network by replaying experiences from memory."""
        # Sample a random mini-batch from the memory
        minibatch = random.sample(self.memory, batch_size)
        
        # We will train in a vectorized way for speed.
        # Get the Q-values for the current states and next states
        states = np.array([s[0] for s in minibatch]).reshape(-1, self.state_size)
        next_states = np.array([s[3] for s in minibatch]).reshape(-1, self.state_size)

        q_current = self.model.predict(states, verbose=0)
        q_next = self.model.predict(next_states, verbose=0)
        
        # This is where the Bellman equation is applied
        for i, (state, action, reward, next_state, done) in enumerate(minibatch):
            if done:
                target = reward
            else:
                # Q(s,a) = r + gamma * max_a'(Q(s',a'))
                target = reward + self.gamma * np.amax(q_next[i])
            
            # Update the Q-value for the specific action taken
            q_current[i][action] = target
            
        # Train the model on the entire batch
        self.model.fit(states, q_current, epochs=1, verbose=0)
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# --- Part 3: The Training Loop ---

if __name__ == "__main__":
    
    EPISODES = 50000
    BATCH_SIZE = 64 # How many experiences to train on at once
    
    env = TicTacToeEnv()
    state_size = 9
    action_size = 9
    agent = DQNAgent(state_size, action_size)
    
    print(f"Starting training for {EPISODES} games...")
    start_time = time.time()
    
    wins = 0
    losses = 0
    draws = 0

    for e in range(EPISODES):
        # MODIFIED: Use `state_current` for 1D state
        state_current = env.reset()
        # MODIFIED: Use `state` for 2D state (for the NN)
        state = np.reshape(state_current, [1, state_size])
        done = False

        while not done:
            # --- AI's Move (Player 1) ---
            possible_moves = env.get_possible_moves()
            action = agent.act(state, possible_moves)
            
            # MODIFIED: Get 1D `next_state_current` from env
            next_state_current, reward, done = env.step(action, 1)
            # MODIFIED: Create 2D `next_state` for NN
            next_state = np.reshape(next_state_current, [1, state_size])
            
            # The AI's reward is given at the end of the game.
            # We also need to store the *opponent's* move, as it
            # changes the state before the AI's *next* turn.
            
            if done:
                # Game ended on AI's move
                if reward == 1: wins += 1
                # MODIFIED: Store the 1D `state_current` and `next_state_current`
                agent.remember(state_current, action, reward, next_state_current, done)
                break

            # --- Opponent's Move (Player -1) ---
            # We use a simple random opponent for training
            opp_possible_moves = env.get_possible_moves()
            if not opp_possible_moves:
                # This should only happen if AI move led to a draw
                done = True
                draws += 1
                break
                
            opp_action = random.choice(opp_possible_moves)
            # MODIFIED: Get 1D `next_state_opp_current`
            next_state_opp_current, reward_opp, done_opp = env.step(opp_action, -1)
            
            # The AI doesn't get a reward/punishment for the opponent's
            # winning move, but it needs to know the game is over.
            if done_opp:
                if reward_opp == -1: losses += 1
                if reward_opp == 0: draws += 1
                
                # We update the *previous* experience (AI's last move)
                # with the final game-ending reward.
                # Since the opponent won, the reward for the AI's
                # last move is -1.
                # MODIFIED: Store 1D states. The "next state" from AI's perspective
                # is the board *after* the opponent's winning move.
                agent.remember(state_current, action, reward_opp, next_state_opp_current, done_opp)
                done = True
            else:
                # The game is not over. We store the AI's move.
                # The reward is 0 because the game is ongoing.
                # MODIFIED: Store 1D states. The "next state" is after the opponent's move.
                agent.remember(state_current, action, 0, next_state_opp_current, False)
                # MODIFIED: Update both 1D and 2D state variables for the next loop
                state_current = next_state_opp_current
                state = np.reshape(state_current, [1, state_size])

        # Train the agent by replaying from memory
        if len(agent.memory) > BATCH_SIZE:
            agent.replay(BATCH_SIZE)

        if (e + 1) % 1000 == 0:
            print(f"Episode: {e + 1}/{EPISODES} | Time: {time.time() - start_time:.2f}s | "
                  f"Epsilon: {agent.epsilon:.4f} | "
                  f"Stats (last 1k): W/L/D: {wins}/{losses}/{draws}")
            wins, losses, draws = 0, 0, 0
            
    print(f"--- Training Finished in {time.time() - start_time:.2f} seconds ---")

    # --- Part 4: Play Against the Trained AI ---
    
    print("\n--- Playing against the trained AI! ---")
    print("You are 'O'. Enter a number 0-8 to make your move.")
    
    # Set agent to pure exploitation mode (no more exploring)
    agent.epsilon = 0.0
    
    while True:
        state = env.reset()
        state = np.reshape(state, [1, state_size])
        env.print_board()
        done = False
        
        while not done:
            # --- Human's Move (Player -1) ---
            possible_moves = env.get_possible_moves()
            if not possible_moves:
                print("Game is a Draw!")
                break
                
            move = -1
            while move not in possible_moves:
                try:
                    move = int(input("Your move (0-8): "))
                    if move not in possible_moves:
                        print("Invalid move. Square is taken or out of bounds.")
                except ValueError:
                    print("Invalid input. Please enter a number.")
            
            state, reward, done = env.step(move, -1)
            state = np.reshape(state, [1, state_size])
            env.print_board()

            if done:
                if reward == -1:
                    print("🎉 You Win! 🎉")
                else:
                    print("Game is a Draw!")
                break
            
            # --- AI's Move (Player 1) ---
            print("AI is thinking...")
            possible_moves = env.get_possible_moves()
            if not possible_moves:
                print("Game is a Draw!")
                break

            action = agent.act(state, possible_moves)
            state, reward, done = env.step(action, 1)
            state = np.reshape(state, [1, state_size])
            
            print(f"AI chooses square {action}")
            env.print_board()
            
            if done:
                if reward == 1:
                    print("🤖 AI Wins! 🤖")
                else:
                    print("Game is a Draw!")
                break
        
        play_again = input("Play again? (y/n): ").lower()
        if play_again != 'y':
            break
