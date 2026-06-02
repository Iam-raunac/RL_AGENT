# RL Agent — Snake Game

I built this to understand how DQN actually works, not just read about it. The agent starts completely clueless — it doesn't know what a wall is, what food is, or even which direction it's moving. After ~500 games it figures it out on its own.

No dataset. No labels. Just rewards and a lot of dying.

**Results after 500 episodes (4.7 min on CPU):**
- Best score during training: 32
- Best score during inference: 75
- Average across inference runs: ~45

---

## What's actually happening

The snake has no idea what it's doing at the start. It picks random directions, hits walls immediately, gets -10, and the game resets. After a few hundred games of this, it starts noticing patterns — food is usually to the right, walls exist, turning into yourself is bad.

The algorithm behind this is DQN (Deep Q-Network). The same algorithm DeepMind used to beat Atari games in 2015. The core idea: instead of hardcoding rules, you train a neural network to predict "if I take this action right now, how much reward will I get in the long run?"

Two things make DQN actually work in practice:

**Experience Replay** — instead of learning from each game move immediately, the agent saves everything into a memory buffer and trains on random samples from it later. This stops it from forgetting old lessons while learning new ones.

**Target Network** — two copies of the neural network. One learns constantly, one stays frozen. Without this, training oscillates because you're chasing a moving target. The frozen copy gives stable ground to learn from.

---

## Project structure

```
RL_AGENT/
├── env/
│   └── snake_env.py        # The game itself (Gymnasium interface)
├── agent/
│   ├── network.py          # Neural network: 11 inputs → 256 → 256 → 3 outputs
│   ├── replay_buffer.py    # Memory bank (stores 100K past experiences)
│   └── dqn_agent.py        # The agent — ties everything together
├── utils/
│   ├── config.py           # All hyperparameters in one place
│   └── plotter.py          # Training graphs
├── train.py                # Run this to train
├── play.py                 # Run this to watch it play
└── requirements.txt
```

The state the agent sees is just 11 numbers — not pixels. Things like "is there a wall directly ahead", "is food to my left", "which way am I moving". Keeping the state small means it trains fast even on a laptop CPU.

---

## Setup

Tested on macOS with Python 3.13. Should work on Linux too. Windows might need minor tweaks.

```bash
git clone https://github.com/raunakkumar/RL_AGENT.git
cd RL_AGENT

python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## Train it yourself

```bash
python train.py
```

You'll see a live progress bar. Every 10 episodes it prints a summary line showing score, best score, epsilon (exploration rate), and loss.

Training runs for 500 episodes by default (~5 minutes on CPU). The best model saves automatically to `outputs/best_model.pth` whenever a new high score is hit.

To change any settings — episodes, learning rate, network size — edit `utils/config.py`. Everything is in one place, no need to dig through agent code.

**To watch it train in real time** (slower but satisfying):
```python
# in utils/config.py
RENDER_TRAINING = True
```

**To monitor via TensorBoard** (open a second terminal):
```bash
tensorboard --logdir=logs
# then open http://localhost:6006 in browser
```

---

## Watch it play

After training finishes:

```bash
python play.py
```

Opens a Pygame window showing the trained snake. Runs 5 games by default and prints scores for each.

If the snake moves too fast to follow:
```python
# in play.py, last line
play(episodes=5, slow_down=True)
```

---

## What the numbers mean

The agent gets +10 for eating food and -10 for dying. That's the entire reward signal — no other hints. Everything it learned came from just those two numbers repeated across thousands of game steps.

The score variance between games (15 to 75 in the same run) is mostly food placement luck. The agent's strategy is fixed after training — it's the random starting position and food spawns that cause the spread.

---

## Tech

- Python 3.13
- PyTorch — neural network and training
- Gymnasium — environment interface
- Pygame — rendering
- TensorBoard — training visualization
- NumPy — state arrays

---

## Things I'd try next

- Train for longer (1000+ episodes) — score would likely push past 100
- Double DQN — reduces Q-value overestimation
- Prioritized Experience Replay — focus training on surprising experiences
- Bigger grid — current is 32×24, theoretical max score is 765
