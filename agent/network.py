"""
Neural Network for DQN Agent
============================
Yeh agent ka 'dimaag' hai. Ek simple feed-forward neural network jo:
  - Input leta hai: 11 numbers (game state)
  - Output deta hai: 3 numbers (har action ki Q-value / score)

PyTorch se banaya gaya hai.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os


class DQN(nn.Module):
    """
    Deep Q-Network — ek simple neural network.

    Architecture:
        Input (11)  ->  Hidden (256)  ->  Hidden (256)  ->  Output (3)

    Do hidden layers use ki hain taaki network thoda complex patterns
    seekh sake (sirf ek layer se snake achha nahi khelta).
    """

    def __init__(self, input_size=11, hidden_size=256, output_size=3):
        super().__init__()

        # Layer 1: input se hidden tak
        self.linear1 = nn.Linear(input_size, hidden_size)
        # Layer 2: hidden se hidden tak
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        # Layer 3: hidden se output tak (3 Q-values)
        self.linear3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        Forward pass — data network ke andar se guzarta hai.

        ReLU activation function har layer ke baad lagaya hai.
        ReLU ka kaam: negative values ko 0 kar deta hai, positive ko waise rehne deta.
        Isse network non-linear patterns seekh paata hai.
        """
        x = F.relu(self.linear1(x))   # layer 1 + ReLU
        x = F.relu(self.linear2(x))   # layer 2 + ReLU
        x = self.linear3(x)           # last layer (Q-values — koi activation nahi)
        return x

    def save(self, file_name="best_model.pth", folder="outputs"):
        """Trained model ko file mein save karta hai."""
        if not os.path.exists(folder):
            os.makedirs(folder)
        file_path = os.path.join(folder, file_name)
        torch.save(self.state_dict(), file_path)
        print(f"Model saved: {file_path}")

    def load(self, file_name="best_model.pth", folder="outputs"):
        """Saved model ko file se load karta hai."""
        file_path = os.path.join(folder, file_name)
        if os.path.exists(file_path):
            self.load_state_dict(torch.load(file_path))
            self.eval()   # evaluation mode (training nahi)
            print(f"Model loaded: {file_path}")
            return True
        else:
            print(f"Model nahi mila: {file_path}")
            return False


# ── Test code — file ko seedha run karne pe yeh chalega ──
if __name__ == "__main__":
    # Network banao
    model = DQN(input_size=11, hidden_size=256, output_size=3)
    print("Neural Network ban gaya!")
    print(model)

    # Ek fake state banake test karo
    fake_state = torch.randn(11)   # 11 random numbers
    q_values = model(fake_state)
    print("\nInput (11 numbers):", fake_state.shape)
    print("Output Q-values (3 actions):", q_values)
    print("Best action (highest Q-value):", torch.argmax(q_values).item())