"""
DQN Agent
=========
The core learning agent. Combines the neural network and replay buffer
to implement the Deep Q-Learning algorithm.

Key responsibilities:
  - Choose actions using an epsilon-greedy policy (explore vs exploit)
  - Store experiences in the replay buffer
  - Train the network using the Bellman equation
  - Use a target network for stable learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

from agent.network import DQN
from agent.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        state_size=11,
        action_size=3,
        hidden_size=256,
        lr=0.001,
        gamma=0.9,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        batch_size=1000,
        buffer_capacity=100_000,
        target_update_freq=10,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma                 # discount factor for future rewards
        self.epsilon = epsilon_start       # exploration rate
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.learn_step = 0

        # Use GPU if available (Apple Silicon "mps", else CPU)
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        # Main network (learns) and target network (provides stable targets)
        self.policy_net = DQN(state_size, hidden_size, action_size).to(self.device)
        self.target_net = DQN(state_size, hidden_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

        self.memory = ReplayBuffer(capacity=buffer_capacity)

    def act(self, state, training=True):
        """Choose an action using epsilon-greedy policy."""
        # Explore: random action with probability epsilon
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)

        # Exploit: pick action with highest Q-value
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return torch.argmax(q_values).item()

    def remember(self, state, action, reward, next_state, done):
        """Store an experience in replay memory."""
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self):
        """Train the network on one batch sampled from replay memory."""
        if not self.memory.is_ready(self.batch_size):
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)

        # Current Q-values for the actions actually taken
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values using the Bellman equation:
        #   target = reward + gamma * max(Q_target(next_state))
        # If the episode ended (done=1), there is no future reward.
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            targets = rewards + self.gamma * next_q_values * (1 - dones)

        loss = self.criterion(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Periodically sync target network with the policy network
        self.learn_step += 1
        if self.learn_step % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def decay_epsilon(self):
        """Reduce exploration rate over time (more exploitation as agent learns)."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, file_name="best_model.pth", folder="outputs"):
        self.policy_net.save(file_name, folder)

    def load(self, file_name="best_model.pth", folder="outputs"):
        loaded = self.policy_net.load(file_name, folder)
        if loaded:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return loaded


if __name__ == "__main__":
    agent = DQNAgent()
    print("DQN Agent created!")
    print("Device:", agent.device)
    print("Epsilon (exploration rate):", agent.epsilon)

    # Test action selection on a fake state
    fake_state = np.random.rand(11).astype(np.float32)
    action = agent.act(fake_state)
    print("Chosen action for fake state:", action)

    # Test remembering and training
    for _ in range(1500):
        s = np.random.rand(11).astype(np.float32)
        a = random.randint(0, 2)
        r = random.choice([10.0, -10.0, 0.0])
        ns = np.random.rand(11).astype(np.float32)
        d = random.choice([True, False])
        agent.remember(s, a, r, ns, d)

    loss = agent.train_step()
    print("Training step ran. Loss:", round(loss, 4))
    print("Test passed! DQN Agent works correctly.")