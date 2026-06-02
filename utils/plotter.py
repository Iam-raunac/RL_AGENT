"""
Live training plotter — shows reward and mean reward curves
while training runs. Saves final plot to disk at the end.
"""

import os
import matplotlib.pyplot as plt
import numpy as np


class TrainingPlotter:
    def __init__(self, save_dir="outputs", show_live=True):
        self.save_dir = save_dir
        self.show_live = show_live
        os.makedirs(save_dir, exist_ok=True)

        self.scores = []
        self.mean_scores = []
        self.losses = []

        if show_live:
            plt.ion()                           # interactive mode for live updates
            self.fig, self.axes = plt.subplots(1, 2, figsize=(12, 4))
            self.fig.suptitle("DQN Training Progress", fontsize=14, fontweight="bold")

    def update(self, score, loss=None):
        """Call after every episode to add a new data point."""
        self.scores.append(score)
        self.mean_scores.append(np.mean(self.scores[-50:]))   # rolling mean (last 50)
        if loss is not None:
            self.losses.append(loss)

        if self.show_live:
            self._redraw()

    def _redraw(self):
        # Left plot: scores
        ax1 = self.axes[0]
        ax1.clear()
        ax1.plot(self.scores, label="Score per episode", color="#3B82F6", alpha=0.4, linewidth=1)
        ax1.plot(self.mean_scores, label="Mean score (last 50)", color="#1E40AF", linewidth=2)
        ax1.set_xlabel("Episode")
        ax1.set_ylabel("Score")
        ax1.set_title("Reward Curve")
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=0.3)

        # Right plot: loss
        ax2 = self.axes[1]
        ax2.clear()
        if self.losses:
            ax2.plot(self.losses, color="#DC2626", linewidth=1)
            ax2.set_xlabel("Training step")
            ax2.set_ylabel("Loss (MSE)")
            ax2.set_title("Training Loss")
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, "No loss data yet", ha="center", va="center",
                     transform=ax2.transAxes, color="gray")

        plt.tight_layout()
        plt.pause(0.001)                        # tiny pause for the GUI to refresh

    def save(self, filename="training_progress.png"):
        """Save the final plot to a PNG file."""
        if not self.show_live:
            self.fig, self.axes = plt.subplots(1, 2, figsize=(12, 4))
            self.fig.suptitle("DQN Training Progress", fontsize=14, fontweight="bold")
            self._redraw()

        path = os.path.join(self.save_dir, filename)
        self.fig.savefig(path, dpi=120, bbox_inches="tight")
        print(f"Plot saved: {path}")

    def close(self):
        if self.show_live:
            plt.ioff()
            plt.close(self.fig)


if __name__ == "__main__":
    # Quick test with fake training data
    import time
    plotter = TrainingPlotter(show_live=False)

    for ep in range(100):
        fake_score = int(ep * 0.3 + np.random.randn() * 5)
        fake_loss = max(0.1, 50 - ep * 0.4 + np.random.randn() * 3)
        plotter.update(fake_score, fake_loss)

    plotter.save("test_plot.png")
    plotter.close()
    print("Plotter test passed! Check outputs/test_plot.png")