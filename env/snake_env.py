"""
Snake Game Environment for Reinforcement Learning
==================================================
Yeh ek custom Gymnasium environment hai jisme ek DQN agent
Snake game khelna seekhega — bina kisi rules bataye.

Author: Raunak Kumar
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import random
from collections import namedtuple
from enum import Enum


# Direction ko number ke roop mein store karne ke liye
class Direction(Enum):
    RIGHT = 0
    LEFT = 1
    UP = 2
    DOWN = 3


# Ek point (x, y) ko aasani se store karne ke liye
Point = namedtuple('Point', 'x, y')

# ── Game ke colors (RGB format) ──
WHITE = (255, 255, 255)
RED = (220, 50, 50)
GREEN1 = (0, 200, 100)
GREEN2 = (0, 255, 130)
BLACK = (20, 20, 30)
GREY = (50, 50, 60)

# ── Game settings ──
BLOCK_SIZE = 20      # Har grid cell ka size (pixels mein)
SPEED = 40           # Game ki speed (jab dekhenge tab)


class SnakeEnv(gym.Env):
    """
    Snake Environment — Gymnasium ke standard format mein.

    Iske 3 main functions hain (jo har gym env mein hote hain):
      - reset()  : naya game shuru karta hai
      - step()   : ek action leta hai, naya state aur reward deta hai
      - render() : game ko screen pe dikhata hai
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": SPEED}

    def __init__(self, width=640, height=480, render_mode=None):
        super().__init__()

        self.width = width
        self.height = height
        self.render_mode = render_mode

        # ── ACTION SPACE ──
        # Agent 3 actions le sakta hai:
        #   0 = straight (seedha)
        #   1 = right turn (daaye mudo)
        #   2 = left turn  (baaye mudo)
        self.action_space = spaces.Discrete(3)

        # ── OBSERVATION SPACE (STATE) ──
        # Agent ko 11 numbers dikhte hain (sab 0 ya 1):
        #   [danger straight, danger right, danger left,
        #    moving left, moving right, moving up, moving down,
        #    food left, food right, food up, food down]
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(11,), dtype=np.float32
        )

        # Pygame related (sirf render ke liye)
        self.display = None
        self.clock = None
        self.font = None

    # ─────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        """Naya game shuru karta hai. Initial state return karta hai."""
        super().reset(seed=seed)

        # Snake center mein, right direction mein
        self.direction = Direction.RIGHT
        self.head = Point(self.width // 2, self.height // 2)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - (2 * BLOCK_SIZE), self.head.y),
        ]

        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0   # kitne steps ho gaye (loop rokne ke liye)

        observation = self._get_state()
        info = {"score": self.score}
        return observation, info

    # ─────────────────────────────────────────────────────────────
    def _place_food(self):
        """Food ko random jagah pe rakhta hai (snake ke body pe nahi)."""
        x = random.randint(0, (self.width - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.height - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        self.food = Point(x, y)
        # Agar food snake ke upar aa gaya, dobara try karo
        if self.food in self.snake:
            self._place_food()

    # ─────────────────────────────────────────────────────────────
    def step(self, action):
        """
        Ek action leta hai aur game ko ek step aage badhata hai.
        Return karta hai: (state, reward, terminated, truncated, info)
        """
        self.frame_iteration += 1

        # 1. Action ko direction mein convert karke snake move karo
        self._move(action)
        self.snake.insert(0, self.head)

        # 2. Reward calculate karo aur check karo game over hua ya nahi
        reward = 0
        terminated = False
        truncated = False

        # Game over: wall se takraya, khud se takraya, ya bahut der ho gayi
        if self._is_collision() or self.frame_iteration > 100 * len(self.snake):
            terminated = True
            reward = -10   # marne pe penalty
            observation = self._get_state()
            return observation, reward, terminated, truncated, {"score": self.score}

        # 3. Food khaaya?
        if self.head == self.food:
            self.score += 1
            reward = 10        # food khaane pe reward
            self._place_food()
        else:
            self.snake.pop()   # food nahi khaaya, toh tail hatao (length same rahe)

        # 4. Render (agar human mode hai)
        if self.render_mode == "human":
            self.render()

        observation = self._get_state()
        info = {"score": self.score}
        return observation, reward, terminated, truncated, info

    # ─────────────────────────────────────────────────────────────
    def _is_collision(self, point=None):
        """Check karta hai ki diya gaya point wall ya body se takraya."""
        if point is None:
            point = self.head

        # Wall se takraya?
        if (point.x > self.width - BLOCK_SIZE or point.x < 0 or
                point.y > self.height - BLOCK_SIZE or point.y < 0):
            return True
        # Khud ke body se takraya?
        if point in self.snake[1:]:
            return True
        return False

    # ─────────────────────────────────────────────────────────────
    def _move(self, action):
        """
        Action ko nayi direction mein convert karta hai.
        action: 0=straight, 1=right turn, 2=left turn
        """
        # Clockwise order: RIGHT -> DOWN -> LEFT -> UP
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if action == 0:          # straight — direction same
            new_dir = clock_wise[idx]
        elif action == 1:        # right turn — clockwise
            new_dir = clock_wise[(idx + 1) % 4]
        else:                    # left turn — counter-clockwise
            new_dir = clock_wise[(idx - 1) % 4]

        self.direction = new_dir

        # Direction ke hisaab se head ki nayi position
        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)

    # ─────────────────────────────────────────────────────────────
    def _get_state(self):
        """
        Game ki current state ko 11 numbers mein convert karta hai.
        Yahi agent ko 'dikhta' hai.
        """
        head = self.snake[0]

        # Head ke aas-paas ke points (collision check ke liye)
        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)

        # Current direction (kis taraf ja raha hai)
        dir_l = self.direction == Direction.LEFT
        dir_r = self.direction == Direction.RIGHT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN

        state = [
            # Danger straight (seedhe khatra hai?)
            (dir_r and self._is_collision(point_r)) or
            (dir_l and self._is_collision(point_l)) or
            (dir_u and self._is_collision(point_u)) or
            (dir_d and self._is_collision(point_d)),

            # Danger right (daaye khatra hai?)
            (dir_u and self._is_collision(point_r)) or
            (dir_d and self._is_collision(point_l)) or
            (dir_l and self._is_collision(point_u)) or
            (dir_r and self._is_collision(point_d)),

            # Danger left (baaye khatra hai?)
            (dir_d and self._is_collision(point_r)) or
            (dir_u and self._is_collision(point_l)) or
            (dir_r and self._is_collision(point_u)) or
            (dir_l and self._is_collision(point_d)),

            # Move direction (kis taraf ja raha hai)
            dir_l, dir_r, dir_u, dir_d,

            # Food location (food kis taraf hai)
            self.food.x < head.x,   # food left
            self.food.x > head.x,   # food right
            self.food.y < head.y,   # food up
            self.food.y > head.y,   # food down
        ]

        return np.array(state, dtype=np.float32)

    # ─────────────────────────────────────────────────────────────
    def render(self):
        """Game ko pygame window mein dikhata hai."""
        if self.display is None:
            pygame.init()
            self.display = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Snake RL — AI Learning to Play")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("arial", 25)

        # Window band karne wale events handle karo
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        # Background
        self.display.fill(BLACK)

        # Snake draw karo
        for pt in self.snake:
            pygame.draw.rect(self.display, GREEN1,
                             pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, GREEN2,
                             pygame.Rect(pt.x + 4, pt.y + 4, 12, 12))

        # Food draw karo
        pygame.draw.rect(self.display, RED,
                         pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))

        # Score dikhao
        text = self.font.render(f"Score: {self.score}", True, WHITE)
        self.display.blit(text, [10, 10])

        pygame.display.flip()
        self.clock.tick(SPEED)

    # ─────────────────────────────────────────────────────────────
    def close(self):
        """Pygame window band karta hai."""
        if self.display is not None:
            pygame.quit()
            self.display = None


# ── Test code — file ko seedha run karne pe yeh chalega ──
if __name__ == "__main__":
    # Random agent test (training nahi, sirf check ki environment kaam karti hai)
    env = SnakeEnv(render_mode="human")
    obs, info = env.reset()
    print("Environment ban gaya! State shape:", obs.shape)
    print("State:", obs)

    for _ in range(100):
        action = env.action_space.sample()   # random action
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            print(f"Game Over! Score: {info['score']}")
            obs, info = env.reset()

    env.close()