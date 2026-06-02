"""
Central configuration for the RL training pipeline.
All hyperparameters live here — change values here, not inside agent/env code.
"""


class Config:
    # ── Environment ──
    GAME_WIDTH = 640
    GAME_HEIGHT = 480
    BLOCK_SIZE = 20

    # ── Network ──
    STATE_SIZE = 11           # 11 binary values from env._get_state()
    ACTION_SIZE = 3           # straight, right, left
    HIDDEN_SIZE = 256

    # ── DQN agent ──
    LEARNING_RATE = 0.001     # Adam optimizer step size
    GAMMA = 0.9               # discount factor for future rewards
    EPSILON_START = 1.0       # start fully exploratory
    EPSILON_MIN = 0.01        # never fully stop exploring
    EPSILON_DECAY = 0.995     # multiplied each episode
    BATCH_SIZE = 1000         # samples per training step
    BUFFER_CAPACITY = 100_000
    TARGET_UPDATE_FREQ = 10   # sync target net every N training steps

    # ── Training loop ──
    NUM_EPISODES = 500        # total episodes to train
    MAX_STEPS_PER_EPISODE = 2000
    PRINT_EVERY = 10          # print stats every N episodes
    SAVE_EVERY = 50           # save checkpoint every N episodes
    TRAIN_EVERY_STEP = True   # train after every env.step() (vs end of episode)

    # ── Paths ──
    MODEL_DIR = "outputs"
    MODEL_NAME = "best_model.pth"
    LOG_DIR = "logs"
    PLOT_DIR = "outputs"

    # ── Rendering ──
    RENDER_TRAINING = False   # set True to watch training (slower)
    RENDER_PLAY = True        # always render when running play.py


if __name__ == "__main__":
    cfg = Config()
    print("Config loaded. Key values:")
    print(f"  Episodes:        {cfg.NUM_EPISODES}")
    print(f"  Learning rate:   {cfg.LEARNING_RATE}")
    print(f"  Gamma:           {cfg.GAMMA}")
    print(f"  Batch size:      {cfg.BATCH_SIZE}")
    print(f"  Hidden size:     {cfg.HIDDEN_SIZE}")
    print(f"  Buffer capacity: {cfg.BUFFER_CAPACITY:,}")