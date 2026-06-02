"""
Main training script for the DQN agent on the Snake environment.

Run from the project root:
    python train.py

Outputs:
    outputs/best_model.pth          — best model weights saved during training
    outputs/training_progress.png   — final reward/loss curves
    logs/                           — TensorBoard logs
"""

import os
import time
import numpy as np
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from env.snake_env import SnakeEnv
from agent.dqn_agent import DQNAgent
from utils.config import Config
from utils.plotter import TrainingPlotter


def train():
    cfg = Config()

    print("=" * 60)
    print("DQN Training — Snake Environment")
    print("=" * 60)

    # ── Setup ──
    env = SnakeEnv(
        width=cfg.GAME_WIDTH,
        height=cfg.GAME_HEIGHT,
        render_mode="human" if cfg.RENDER_TRAINING else None,
    )

    agent = DQNAgent(
        state_size=cfg.STATE_SIZE,
        action_size=cfg.ACTION_SIZE,
        hidden_size=cfg.HIDDEN_SIZE,
        lr=cfg.LEARNING_RATE,
        gamma=cfg.GAMMA,
        epsilon_start=cfg.EPSILON_START,
        epsilon_min=cfg.EPSILON_MIN,
        epsilon_decay=cfg.EPSILON_DECAY,
        batch_size=cfg.BATCH_SIZE,
        buffer_capacity=cfg.BUFFER_CAPACITY,
        target_update_freq=cfg.TARGET_UPDATE_FREQ,
    )

    plotter = TrainingPlotter(save_dir=cfg.PLOT_DIR, show_live=False)
    writer = SummaryWriter(log_dir=cfg.LOG_DIR)

    print(f"Device:           {agent.device}")
    print(f"Episodes:         {cfg.NUM_EPISODES}")
    print(f"Batch size:       {cfg.BATCH_SIZE}")
    print(f"Learning rate:    {cfg.LEARNING_RATE}")
    print(f"Gamma:            {cfg.GAMMA}")
    print(f"Render training:  {cfg.RENDER_TRAINING}")
    print("=" * 60)

    best_score = 0
    total_steps = 0
    start_time = time.time()

    pbar = tqdm(range(1, cfg.NUM_EPISODES + 1), desc="Training", ncols=100)

    for episode in pbar:
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = []
        steps = 0
        done = False

        while not done and steps < cfg.MAX_STEPS_PER_EPISODE:
            # 1. Agent picks an action
            action = agent.act(state, training=True)

            # 2. Env executes action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # 3. Store experience
            agent.remember(state, action, reward, next_state, done)

            # 4. Train on a batch
            if cfg.TRAIN_EVERY_STEP:
                loss = agent.train_step()
                if loss is not None:
                    episode_loss.append(loss)

            state = next_state
            episode_reward += reward
            steps += 1
            total_steps += 1

        # End of episode
        score = info.get("score", 0)
        agent.decay_epsilon()

        avg_loss = float(np.mean(episode_loss)) if episode_loss else 0.0
        plotter.update(score, avg_loss if avg_loss > 0 else None)

        # TensorBoard logging
        writer.add_scalar("Reward/episode", episode_reward, episode)
        writer.add_scalar("Score/episode", score, episode)
        writer.add_scalar("Epsilon", agent.epsilon, episode)
        writer.add_scalar("Loss/avg_per_episode", avg_loss, episode)
        writer.add_scalar("Steps/episode", steps, episode)

        # Save best model
        if score > best_score:
            best_score = score
            agent.save(file_name=cfg.MODEL_NAME, folder=cfg.MODEL_DIR)

        # Progress bar info
        recent_avg = np.mean(plotter.scores[-50:]) if plotter.scores else 0
        pbar.set_postfix({
            "score": score,
            "best": best_score,
            "avg50": f"{recent_avg:.1f}",
            "eps": f"{agent.epsilon:.3f}",
        })

        # Periodic console print
        if episode % cfg.PRINT_EVERY == 0:
            elapsed = time.time() - start_time
            print(f"\nEp {episode:4d} | score={score:3d} | best={best_score:3d} "
                  f"| avg50={recent_avg:.1f} | eps={agent.epsilon:.3f} "
                  f"| loss={avg_loss:.4f} | time={elapsed:.0f}s")

    # ── Done ──
    pbar.close()
    env.close()
    writer.close()

    plotter.save("training_progress.png")
    plotter.close()

    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best score:       {best_score}")
    print(f"Total episodes:   {cfg.NUM_EPISODES}")
    print(f"Total steps:      {total_steps:,}")
    print(f"Total time:       {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"Model saved at:   {cfg.MODEL_DIR}/{cfg.MODEL_NAME}")
    print(f"Plot saved at:    {cfg.PLOT_DIR}/training_progress.png")
    print(f"TensorBoard logs: {cfg.LOG_DIR}/")
    print("\nTo view live training graphs in browser, run:")
    print(f"    tensorboard --logdir={cfg.LOG_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    train()