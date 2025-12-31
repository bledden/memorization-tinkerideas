"""RL Per-Step trainer for memorization with shaped rewards."""

import torch
from typing import Dict, Any

from .base import BaseTrainer


class RLPerStepTrainer(BaseTrainer):
    """
    Train memorization model with RL (per-step shaped reward).

    Uses shaped reward that gives partial credit for being close.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        env,  # MemorizationEnv
        learning_rate: float = 0.01,
        temperature: float = 1.0,
    ):
        super().__init__(model, learning_rate)
        self.env = env
        self.temperature = temperature

        # Override to distance-based reward for shaped feedback
        self.env.config.reward_type = "distance"
        self.baseline = 0.5  # Expected reward under uniform policy

    def train_step(self) -> Dict[str, float]:
        """Single training step with shaped reward."""
        self.model.train()

        prediction, log_prob = self.model.predict(self.temperature)
        reward, _ = self.env.step(prediction)

        # Shaped advantage
        advantage = reward - self.baseline

        loss = -log_prob * advantage

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            "reward": reward,
            "loss": loss.item(),
        }

    def evaluate(self) -> float:
        """Evaluate accuracy (binary correct/incorrect)."""
        self.model.eval()

        # Temporarily switch to binary reward for evaluation
        original_type = self.env.config.reward_type
        self.env.config.reward_type = "binary"

        with torch.no_grad():
            prediction, _ = self.model.predict(temperature=0)
            accuracy = 1.0 if prediction == self.env.target else 0.0

        self.env.config.reward_type = original_type
        return accuracy
