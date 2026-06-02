"""
Play script — loads the trained model and runs the agent visually.

Run from project root:
    python play.py
"""

import time
import numpy as np

from env.snake_env import SnakeEnv
from agent.dqn_agent import DQNAgent
from utils.config import Config


def play(episodes=5, slow_down=False):
    cfg = Config()

    env = SnakeEnv(
        width=cfg.GAME_WIDTH,
        height=cfg.GAME_HEIGHT,
        render_mode="human",
    )

    agent = DQNAgent(
        state_size=cfg.STATE_SIZE,
        action_size=cfg.ACTION_SIZE,
        hidden_size=cfg.HIDDEN_SIZE,
    )

    loaded = agent.load(file_name=cfg.MODEL_NAME, folder=cfg.MODEL_DIR)
    if not loaded:
        print("No trained model found. Run train.py first.")
        env.close()
        return

    print("=" * 50)
    print("Watching trained agent play Snake")
    print(f"Episodes to watch: {episodes}")
    print("Close the game window to quit anytime.")
    print("=" * 50)

    scores = []

    for ep in range(1, episodes + 1):
        state, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = agent.act(state, training=False)   # no exploration, pure policy
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward

            if slow_down:
                time.sleep(0.05)    # slow down so you can watch clearly

        score = info.get("score", 0)
        scores.append(score)
        print(f"Episode {ep:2d} | Score: {score:3d} | Total reward: {total_reward:.0f}")

    env.close()

    print("=" * 50)
    print(f"Average score: {np.mean(scores):.1f}")
    print(f"Best score:    {max(scores)}")
    print(f"Worst score:   {min(scores)}")
    print("=" * 50)


if __name__ == "__main__":
    play(episodes=5, slow_down=True)