"""Supervised learning trainer for memorization."""

import torch
import torch.nn as nn
from typing import Dict, Any

from .base import BaseTrainer


class SupervisedTrainer(BaseTrainer):
    """
    Train memorization model with supervised learning.

    Simply trains the model to output the target value directly.
    """

    def __init__(
        self,
        model: nn.Module,
        target: int,
        learning_rate: float = 0.01,
    ):
        super().__init__(model, learning_rate)
        self.target = target
        self.target_idx = target - 1  # 0-indexed
        self.criterion = nn.CrossEntropyLoss()

    def train_step(self) -> Dict[str, float]:
        """Single training step."""
        self.model.train()

        logits = self.model.forward()
        target_tensor = torch.tensor([self.target_idx])

        loss = self.criterion(logits.unsqueeze(0), target_tensor)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"loss": loss.item()}

    def evaluate(self) -> float:
        """Evaluate current accuracy."""
        self.model.eval()
        with torch.no_grad():
            prediction, _ = self.model.predict(temperature=0)
        return 1.0 if prediction == self.target else 0.0
