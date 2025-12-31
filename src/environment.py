"""
Memorization environment for empirical study.

The agent must learn to output a specific random number to maximize reward.
This tests information acquisition rates under different learning paradigms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass
import random


@dataclass
class MemorizationConfig:
    """Configuration for memorization experiments."""
    n_values: int = 100  # Range of values [1, n_values]
    n_targets: int = 1  # Number of targets to memorize (can test multiple)
    seed: int = 42
    reward_type: str = "binary"  # "binary", "distance", "log_distance"


class MemorizationEnv:
    """
    Environment where agent must memorize a random target value.

    The target is a random integer in [1, n_values].
    Agent receives reward for outputting the correct value.
    """

    def __init__(self, config: MemorizationConfig):
        self.config = config
        self.n_values = config.n_values

        # Set seed for reproducibility (including CUDA for GPU determinism)
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Generate random target(s)
        self.targets = [
            random.randint(1, config.n_values)
            for _ in range(config.n_targets)
        ]
        self.current_target_idx = 0

    @property
    def target(self) -> int:
        """Current target to memorize."""
        return self.targets[self.current_target_idx]

    @property
    def entropy(self) -> float:
        """Entropy of the target distribution (bits)."""
        return np.log2(self.n_values)

    def reward(self, prediction: int) -> float:
        """
        Compute reward for a prediction.

        Args:
            prediction: Agent's predicted value

        Returns:
            Reward based on reward_type config
        """
        if self.config.reward_type == "binary":
            return 1.0 if prediction == self.target else 0.0

        elif self.config.reward_type == "distance":
            # Negative distance (closer = higher reward)
            distance = abs(prediction - self.target)
            max_distance = self.n_values - 1
            return 1.0 - (distance / max_distance)

        elif self.config.reward_type == "log_distance":
            # Log-scaled distance
            distance = abs(prediction - self.target)
            if distance == 0:
                return 1.0
            return 1.0 / (1.0 + np.log(distance + 1))

        else:
            raise ValueError(f"Unknown reward type: {self.config.reward_type}")

    def step(self, prediction: int) -> Tuple[float, bool]:
        """
        Take a step in the environment.

        Args:
            prediction: Agent's predicted value

        Returns:
            (reward, done) tuple
        """
        reward = self.reward(prediction)
        done = True  # Single-step episodes
        return reward, done

    def reset(self) -> None:
        """Reset environment (for multi-target experiments)."""
        pass  # No state to reset for memorization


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
            if i == 0:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
            else:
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
            temperature: Sampling temperature

        Returns:
            (prediction, log_prob) where prediction is 1-indexed
        """
        logits = self.forward()

        if temperature > 0:
            probs = F.softmax(logits / temperature, dim=-1)
            dist = torch.distributions.Categorical(probs)
            idx = dist.sample()
            log_prob = dist.log_prob(idx)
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


class SupervisedTrainer:
    """
    Train memorization model with supervised learning.

    Simply trains the model to output the target value directly.
    """

    def __init__(
        self,
        model: MemorizationModel,
        target: int,
        learning_rate: float = 0.01,
    ):
        self.model = model
        self.target = target
        self.target_idx = target - 1  # 0-indexed

        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()

        self.history = []

    def train_step(self) -> float:
        """Single training step."""
        self.model.train()

        logits = self.model.forward()
        target_tensor = torch.tensor([self.target_idx])

        loss = self.criterion(logits.unsqueeze(0), target_tensor)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def evaluate(self) -> float:
        """Evaluate current accuracy."""
        self.model.eval()
        with torch.no_grad():
            prediction, _ = self.model.predict(temperature=0)
        return 1.0 if prediction == self.target else 0.0

    def train(
        self,
        n_episodes: int,
        eval_every: int = 1,
        target_accuracy: float = 0.99,
    ) -> dict:
        """
        Train until convergence or max episodes.

        Returns:
            Training history and metrics
        """
        for episode in range(n_episodes):
            loss = self.train_step()

            if episode % eval_every == 0:
                accuracy = self.evaluate()
                self.history.append({
                    "episode": episode,
                    "loss": loss,
                    "accuracy": accuracy,
                })

                # Check convergence after at least 1 episode
                if episode > 0 and accuracy >= target_accuracy:
                    return {
                        "episodes_to_converge": episode + 1,
                        "history": self.history,
                        "final_accuracy": accuracy,
                        "converged": True,
                    }

        return {
            "episodes_to_converge": n_episodes,  # Did not converge
            "history": self.history,
            "final_accuracy": self.evaluate(),
            "converged": False,
        }


class RLEndOfEpisodeTrainer:
    """
    Train memorization model with RL (end-of-episode reward).

    Uses REINFORCE with reward only at episode end.
    """

    def __init__(
        self,
        model: MemorizationModel,
        env: MemorizationEnv,
        learning_rate: float = 0.01,
        baseline_momentum: float = 0.99,
    ):
        self.model = model
        self.env = env

        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        # Running baseline for variance reduction
        self.baseline = 0.0
        self.baseline_momentum = baseline_momentum

        self.history = []

    def train_step(self, temperature: float = 1.0) -> Tuple[float, float]:
        """
        Single RL training step.

        Returns:
            (reward, loss)
        """
        self.model.train()

        # Sample prediction
        prediction, log_prob = self.model.predict(temperature)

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

        return reward, loss.item()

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

    def train(
        self,
        n_episodes: int,
        eval_every: int = 10,
        temperature: float = 1.0,
        target_accuracy: float = 0.99,
    ) -> dict:
        """Train with RL."""
        for episode in range(n_episodes):
            reward, loss = self.train_step(temperature)

            if episode % eval_every == 0:
                accuracy = self.evaluate()
                self.history.append({
                    "episode": episode,
                    "reward": reward,
                    "loss": loss,
                    "accuracy": accuracy,
                    "baseline": self.baseline,
                })

                # Check convergence after at least 1 episode
                if episode > 0 and accuracy >= target_accuracy:
                    return {
                        "episodes_to_converge": episode + 1,
                        "history": self.history,
                        "final_accuracy": accuracy,
                        "converged": True,
                    }

        return {
            "episodes_to_converge": n_episodes,  # Did not converge
            "history": self.history,
            "final_accuracy": self.evaluate(),
            "converged": False,
        }


class RLPerStepTrainer:
    """
    Train memorization model with RL (per-step shaped reward).

    Uses shaped reward that gives partial credit for being close.
    """

    def __init__(
        self,
        model: MemorizationModel,
        env: MemorizationEnv,
        learning_rate: float = 0.01,
    ):
        self.model = model
        self.env = env

        # Override to distance-based reward
        self.env.config.reward_type = "distance"

        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.baseline = 0.5  # Expected reward under uniform policy

        self.history = []

    def train_step(self, temperature: float = 1.0) -> Tuple[float, float]:
        """Single training step with shaped reward."""
        self.model.train()

        prediction, log_prob = self.model.predict(temperature)
        reward, _ = self.env.step(prediction)

        # Shaped advantage
        advantage = reward - self.baseline

        loss = -log_prob * advantage

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return reward, loss.item()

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

    def train(
        self,
        n_episodes: int,
        eval_every: int = 10,
        temperature: float = 1.0,
        target_accuracy: float = 0.99,
    ) -> dict:
        """Train with shaped reward RL."""
        for episode in range(n_episodes):
            reward, loss = self.train_step(temperature)

            if episode % eval_every == 0:
                accuracy = self.evaluate()
                self.history.append({
                    "episode": episode,
                    "reward": reward,
                    "loss": loss,
                    "accuracy": accuracy,
                })

                # Check convergence after at least 1 episode
                if episode > 0 and accuracy >= target_accuracy:
                    return {
                        "episodes_to_converge": episode + 1,
                        "history": self.history,
                        "final_accuracy": accuracy,
                        "converged": True,
                    }

        return {
            "episodes_to_converge": n_episodes,  # Did not converge
            "history": self.history,
            "final_accuracy": self.evaluate(),
            "converged": False,
        }


def run_comparison(
    n_values: int = 100,
    n_seeds: int = 5,
    max_episodes_supervised: int = 1000,
    max_episodes_rl: int = 10000,
) -> dict:
    """
    Run comparison across all training methods.

    Args:
        n_values: Range of possible values
        n_seeds: Number of random seeds
        max_episodes_supervised: Max episodes for supervised
        max_episodes_rl: Max episodes for RL methods

    Returns:
        Results for all methods
    """
    results = {
        "n_values": n_values,
        "entropy_bits": np.log2(n_values),
        "supervised": [],
        "rl_eoe": [],
        "rl_step": [],
    }

    for seed in range(n_seeds):
        print(f"\n=== Seed {seed} ===")

        config = MemorizationConfig(n_values=n_values, seed=seed)
        env = MemorizationEnv(config)

        print(f"Target: {env.target}, Entropy: {env.entropy:.2f} bits")

        # Supervised
        model_sup = MemorizationModel(n_values)
        trainer_sup = SupervisedTrainer(model_sup, env.target)
        result_sup = trainer_sup.train(max_episodes_supervised)
        results["supervised"].append(result_sup["episodes_to_converge"])
        print(f"Supervised: {result_sup['episodes_to_converge']} episodes")

        # RL End-of-Episode
        model_rl_eoe = MemorizationModel(n_values)
        trainer_rl_eoe = RLEndOfEpisodeTrainer(model_rl_eoe, env)
        result_rl_eoe = trainer_rl_eoe.train(max_episodes_rl)
        results["rl_eoe"].append(result_rl_eoe["episodes_to_converge"])
        print(f"RL-EoE: {result_rl_eoe['episodes_to_converge']} episodes")

        # RL Per-Step
        env_step = MemorizationEnv(config)  # Fresh env
        model_rl_step = MemorizationModel(n_values)
        trainer_rl_step = RLPerStepTrainer(model_rl_step, env_step)
        result_rl_step = trainer_rl_step.train(max_episodes_rl)
        results["rl_step"].append(result_rl_step["episodes_to_converge"])
        print(f"RL-Step: {result_rl_step['episodes_to_converge']} episodes")

    # Compute averages
    results["supervised_mean"] = np.mean(results["supervised"])
    results["rl_eoe_mean"] = np.mean(results["rl_eoe"])
    results["rl_step_mean"] = np.mean(results["rl_step"])

    # Compare to theory (avoid divide by zero)
    theoretical = results["entropy_bits"]
    results["supervised_efficiency"] = theoretical / max(1, results["supervised_mean"])
    results["rl_eoe_efficiency"] = theoretical / max(1, results["rl_eoe_mean"])
    results["rl_step_efficiency"] = theoretical / max(1, results["rl_step_mean"])

    return results


if __name__ == "__main__":
    # Quick test
    results = run_comparison(n_values=10, n_seeds=3, max_episodes_rl=5000)

    print("\n=== Results ===")
    print(f"N values: {results['n_values']}")
    print(f"Entropy: {results['entropy_bits']:.2f} bits")
    print(f"Supervised: {results['supervised_mean']:.1f} episodes (efficiency: {results['supervised_efficiency']:.2f})")
    print(f"RL-EoE: {results['rl_eoe_mean']:.1f} episodes (efficiency: {results['rl_eoe_efficiency']:.2f})")
    print(f"RL-Step: {results['rl_step_mean']:.1f} episodes (efficiency: {results['rl_step_efficiency']:.2f})")
