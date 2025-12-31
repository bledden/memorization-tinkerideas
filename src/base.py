"""Base trainer class with shared functionality."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import torch


class BaseTrainer(ABC):
    """
    Abstract base class for memorization trainers.

    Provides common functionality:
    - Training loop structure
    - History tracking
    - Evaluation interface
    """

    def __init__(
        self,
        model: torch.nn.Module,
        learning_rate: float = 0.01,
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.history: List[Dict[str, Any]] = []

    @abstractmethod
    def train_step(self) -> Dict[str, float]:
        """
        Execute a single training step.

        Returns:
            Dict with metrics (e.g., loss, reward)
        """
        pass

    @abstractmethod
    def evaluate(self) -> float:
        """
        Evaluate current model performance.

        Returns:
            Accuracy (0.0 to 1.0)
        """
        pass

    def train(
        self,
        n_episodes: int,
        eval_every: int = 10,
        target_accuracy: float = 0.99,
    ) -> Dict[str, Any]:
        """
        Train until convergence or max episodes.

        Args:
            n_episodes: Maximum training episodes
            eval_every: Evaluation frequency
            target_accuracy: Target accuracy for early stopping

        Returns:
            Training history and metrics
        """
        for episode in range(n_episodes):
            metrics = self.train_step()

            if episode % eval_every == 0:
                accuracy = self.evaluate()
                record = {
                    "episode": episode,
                    "accuracy": accuracy,
                    **metrics,
                }
                self.history.append(record)

                # Only check convergence after at least 1 episode
                if episode > 0 and accuracy >= target_accuracy:
                    print(f"Converged at episode {episode}")
                    break

        return {
            "episodes_to_converge": episode + 1,  # 1-indexed episode count
            "history": self.history,
            "final_accuracy": self.evaluate(),
        }

    def get_history(self) -> List[Dict[str, Any]]:
        """Return training history."""
        return self.history

    def reset_history(self) -> None:
        """Clear training history."""
        self.history = []
