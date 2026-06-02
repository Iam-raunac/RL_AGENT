"""
Replay Buffer for DQN Agent
===========================
Yeh agent ki 'memory' hai. Har experience (state, action, reward, next_state, done)
yahan store hota hai. Training ke time, random batch nikaal ke usse seekha jaata hai.

Kyun zaroori hai?
  - Agar agent sirf latest experience se seekhe, training unstable ho jaati hai
    (kyunki consecutive moves bahut similar hote hain — correlated data).
  - Random batch se seekhne se yeh correlation toot jaati hai aur training stable hoti hai.
  - Ek hi experience se kai baar seekha ja sakta hai (sample efficiency).

Yeh technique "Experience Replay" kehlati hai — DQN ki sabse important ideas mein se ek.
"""

import random
import numpy as np
from collections import deque, namedtuple


# Ek single experience ko clean tarike se store karne ke liye
Experience = namedtuple(
    "Experience",
    ["state", "action", "reward", "next_state", "done"]
)


class ReplayBuffer:
    """
    Fixed-size memory jo experiences store karti hai.

    Internally ek deque (double-ended queue) use karte hain with maxlen.
    Jab buffer bhar jaata hai, sabse purana experience automatically hat jaata hai
    (FIFO — First In, First Out). Isse memory control mein rehti hai.
    """

    def __init__(self, capacity=100_000):
        """
        Args:
            capacity: maximum kitne experiences store kar sakte hain.
                      100,000 ek acha default hai snake jaise game ke liye.
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity

    def push(self, state, action, reward, next_state, done):
        """
        Ek naya experience memory mein add karta hai.

        Args:
            state:      current game state (11 numbers ka array)
            action:     jo action liya (0, 1, ya 2)
            reward:     us action se mila reward (+10, -10, ya 0)
            next_state: action ke baad ki state
            done:       game over hua ya nahi (True/False)
        """
        experience = Experience(state, action, reward, next_state, done)
        self.buffer.append(experience)

    def sample(self, batch_size):
        """
        Memory se random experiences ka batch nikaalta hai.

        Args:
            batch_size: kitne experiences ek saath chahiye (e.g. 1000)

        Returns:
            5 numpy arrays: states, actions, rewards, next_states, dones
            (training ke liye yeh format chahiye hota hai)
        """
        # Random experiences uthao (bina repeat ke)
        experiences = random.sample(self.buffer, batch_size)

        # Har field ko alag array mein convert karo
        states = np.array([e.state for e in experiences], dtype=np.float32)
        actions = np.array([e.action for e in experiences], dtype=np.int64)
        rewards = np.array([e.reward for e in experiences], dtype=np.float32)
        next_states = np.array([e.next_state for e in experiences], dtype=np.float32)
        dones = np.array([e.done for e in experiences], dtype=np.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        """
        Buffer mein abhi kitne experiences hain — yeh batata hai.
        (len(buffer) likhne pe yeh chalta hai)
        """
        return len(self.buffer)

    def is_ready(self, batch_size):
        """
        Check karta hai ki training shuru karne ke liye kaafi experiences hain ya nahi.
        Batch nikaalne se pehle buffer mein kam se kam batch_size experiences hone chahiye.
        """
        return len(self.buffer) >= batch_size


# ── Test code — file ko seedha run karne pe yeh chalega ──
if __name__ == "__main__":
    # Buffer banao (chhota capacity test ke liye)
    buffer = ReplayBuffer(capacity=1000)
    print("Replay Buffer ban gaya! Capacity:", buffer.capacity)
    print("Abhi buffer mein experiences:", len(buffer))

    # Kuch fake experiences add karo
    for i in range(500):
        fake_state = np.random.rand(11).astype(np.float32)
        fake_action = random.randint(0, 2)
        fake_reward = random.choice([10, -10, 0])
        fake_next_state = np.random.rand(11).astype(np.float32)
        fake_done = random.choice([True, False])
        buffer.push(fake_state, fake_action, fake_reward, fake_next_state, fake_done)

    print("\n500 experiences add karne ke baad:")
    print("Buffer mein experiences:", len(buffer))
    print("Training ke liye ready (batch=100)?", buffer.is_ready(100))

    # Ek batch nikaal ke dekho
    states, actions, rewards, next_states, dones = buffer.sample(batch_size=100)
    print("\nEk batch nikaala (size=100):")
    print("  States shape:", states.shape)        # (100, 11)
    print("  Actions shape:", actions.shape)       # (100,)
    print("  Rewards shape:", rewards.shape)       # (100,)
    print("  Next states shape:", next_states.shape)  # (100, 11)
    print("  Dones shape:", dones.shape)           # (100,)
    print("\nTest pass! Replay buffer perfectly kaam kar raha hai.")