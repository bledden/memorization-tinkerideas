"""RL End-of-Episode trainer for memorization."""

import torch
from typing import Dict, Any, Tuple

from .base import BaseTrainer


class RLEndOfEpisodeTrainer(BaseTrainer):
    """
    Train memorization model with RL (end-of-episode reward).

    Uses REINFORCE with reward only at episode end.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        env,  # MemorizationEnv
        learning_rate: float = 0.01,
        baseline_momentum: float = 0.99,
        temperature: float = 1.0,
    ):
        super().__init__(model, learning_rate)
        self.env = env
        self.baseline_momentum = baseline_momentum
        self.temperature = temperature

        # Running baseline for variance reduction
        self.baseline = 0.0

    def train_step(self) -> Dict[str, float]:
        """Single RL training step."""
        self.model.train()

        # Sample prediction
        prediction, log_prob = self.model.predict(self.temperature)

        # Get reward
        reward, _ = self.env.step(prediction)

        # Update baseline
        self.baseline = (
            self.baseline_momentum * self.baseline +
            (1 - self.baseline_momentum) * reward
        )

        # REINFORCE loss
        advantage = reward - self.baseline
        loss = -log_prob * advantage

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            "reward": reward,
            "loss": loss.item(),
            "baseline": self.baseline,
        }

    def evaluate(self, n_samples: int = 100) -> float:
        """Evaluate accuracy over multiple samples."""
        self.model.eval()
        correct = 0

        with torch.no_grad():
            for _ in range(n_samples):
                prediction, _ = self.model.predict(temperature=0)
                if prediction == self.env.target:
                    correct += 1

        return correct / n_samples
