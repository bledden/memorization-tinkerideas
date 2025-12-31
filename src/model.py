"""Neural network model for memorization task."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class MemorizationModel(nn.Module):
    """
    Simple model for memorization task.

    Input: A fixed "query" embedding (or empty)
    Output: Distribution over possible values
    """

    def __init__(
        self,
        n_values: int,
        hidden_dim: int = 64,
        n_layers: int = 2,
    ):
        super().__init__()

        self.n_values = n_values

        # Learnable "memory" embedding
        self.memory = nn.Parameter(torch.randn(hidden_dim))

        # MLP to produce output distribution
        layers = []
        for i in range(n_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(hidden_dim, n_values))

        self.mlp = nn.Sequential(*layers)

    def forward(self) -> torch.Tensor:
        """
        Forward pass.

        Returns:
            Logits over possible values (shape: [n_values])
        """
        return self.mlp(self.memory)

    def predict(self, temperature: float = 1.0) -> Tuple[int, torch.Tensor]:
        """
        Sample a prediction.

        Args:
            temperature: Sampling temperature (0 = greedy)

        Returns:
            (prediction, log_prob) where prediction is 1-indexed
        """
        logits = self.forward()

        if temperature > 0:
            probs = F.softmax(logits / temperature, dim=-1)
            # Use torch.multinomial for efficiency (avoids Categorical object creation)
            idx = torch.multinomial(probs, 1).squeeze()
            log_prob = F.log_softmax(logits, dim=-1)[idx]
        else:
            # Greedy
            idx = logits.argmax()
            log_prob = F.log_softmax(logits, dim=-1)[idx]

        # Convert to 1-indexed value
        prediction = idx.item() + 1

        return prediction, log_prob

    def log_prob(self, value: int) -> torch.Tensor:
        """
        Compute log probability of a specific value.

        Args:
            value: 1-indexed value

        Returns:
            Log probability
        """
        logits = self.forward()
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs[value - 1]  # Convert to 0-indexed

    def get_distribution(self) -> torch.Tensor:
        """
        Get the full probability distribution.

        Returns:
            Probabilities over all values (shape: [n_values])
        """
        logits = self.forward()
        return F.softmax(logits, dim=-1)
