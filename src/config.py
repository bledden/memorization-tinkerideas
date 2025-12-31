"""Configuration for memorization experiments."""

from dataclasses import dataclass, field
from typing import List, Literal
from enum import Enum


class RewardType(str, Enum):
    """Types of reward functions for the memorization task."""
    BINARY = "binary"
    DISTANCE = "distance"
    LOG_DISTANCE = "log_distance"


@dataclass(frozen=True)
class MemorizationConfig:
    """
    Configuration for memorization experiments.

    Immutable (frozen) to prevent accidental mutation.
    """
    n_values: int = 100  # Range of values [1, n_values]
    n_targets: int = 1  # Number of targets to memorize
    seed: int = 42
    reward_type: RewardType = RewardType.BINARY


@dataclass(frozen=True)
class TrainerConfig:
    """Configuration for training."""
    learning_rate: float = 0.01
    baseline_momentum: float = 0.99
    temperature: float = 1.0


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for running experiments."""
    n_seeds: int = 5
    n_values_list: List[int] = field(default_factory=lambda: [10, 100, 1000])
    max_episodes_supervised: int = 1000
    max_episodes_rl: int = 10000
    eval_every: int = 10
    target_accuracy: float = 0.99
    output_dir: str = "./results"
