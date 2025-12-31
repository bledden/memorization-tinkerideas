"""
LoRA Rank Sweep Experiment for Memorization Study.

Tests the hypothesis from the "LoRA without regret" blog post:
- RL can use lower-rank LoRA adapters than supervised learning
- Because RL receives fewer bits per episode (O(1)) vs supervised (O(log n))

This version uses the Tinker SDK for distributed training.

Experiment Design:
1. Memorization task: LLM must learn to complete "The secret code is: " with a specific number
2. Sweep LoRA ranks: [1, 2, 4, 8, 16, 32]
3. For each rank, measure episodes to convergence for both supervised and RL
4. Key metric: Minimum rank needed to achieve 95% accuracy

Hypothesis:
- Supervised should need rank ~O(log n) to store log(n) bits
- RL should need rank ~O(1) since it only receives 1 bit per episode

Requires:
- TINKER_API_KEY environment variable set
- pip install tinker tinker-cookbook
"""

import os
import sys
import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime
import numpy as np

# Try to import wandb for experiment tracking
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False

# Add parent for shared imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass  # dotenv not required if env vars are set directly

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def save_weights_with_retry(
    training_client,
    timeout: float = 300,
    max_retries: int = 3,
    base_delay: float = 5.0,
):
    """
    Call save_weights_and_get_sampling_client with exponential backoff retry.

    The Tinker API can occasionally timeout under load. This wrapper retries
    with exponential backoff to handle transient failures.

    Args:
        training_client: Tinker TrainingClient
        timeout: Timeout per attempt in seconds
        max_retries: Maximum number of retry attempts
        base_delay: Base delay for exponential backoff (delay = base_delay * 2^attempt)

    Returns:
        SamplingClient from successful save_weights call

    Raises:
        TimeoutError: If all retries are exhausted
    """
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            return training_client.save_weights_and_get_sampling_client(
                timeout=timeout
            )
        except TimeoutError as e:
            last_error = e
            if attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    f"save_weights timeout (attempt {attempt + 1}/{max_retries + 1}), "
                    f"retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
            else:
                logger.error(
                    f"save_weights failed after {max_retries + 1} attempts"
                )

    raise last_error


def check_dependencies():
    """Check that required packages are installed."""
    missing = []
    try:
        import tinker
    except ImportError:
        missing.append("tinker")
    try:
        import tinker_cookbook
    except ImportError:
        missing.append("tinker-cookbook")

    if missing:
        logger.warning(
            f"Missing dependencies: {missing}. "
            f"Install with: pip install {' '.join(missing)}"
        )
        return False

    # Check for API key
    if not os.getenv("TINKER_API_KEY"):
        logger.warning("TINKER_API_KEY environment variable not set")
        return False

    return True


@dataclass
class LoRARankConfig:
    """Configuration for LoRA rank sweep experiment."""
    # Model settings - must be a Tinker-supported model
    # Available compact models: meta-llama/Llama-3.2-1B, meta-llama/Llama-3.2-3B
    model_name: str = "meta-llama/Llama-3.2-1B"
    renderer_name: str = "llama3"

    # LoRA settings
    lora_ranks: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])

    # Memorization task settings
    # Start with smaller n to validate setup, then scale up
    n_values_list: List[int] = field(default_factory=lambda: [10])
    prompt_template: str = "The secret code is:"

    # Training settings
    # Key insight from "LoRA without regret": LoRA needs ~10x higher LR than full FT
    # V3: Using 1e-3 after 5e-4 still didn't work
    max_episodes: int = 500
    learning_rate: float = 1e-3  # Aggressive LR for LoRA
    eval_every: int = 10
    target_accuracy: float = 0.95
    temperature: float = 1.0

    # RL settings (for importance sampling)
    baseline_momentum: float = 0.99
    # Number of samples per episode for RL (variance reduction)
    # Blog used 32 samples per problem - we use fewer for efficiency
    rl_samples_per_episode: int = 8

    # Experiment settings
    n_seeds: int = 10  # Academic rigor
    output_dir: str = "./outputs/lora_rank_sweep_v3"

    @property
    def n_values(self) -> int:
        return self.n_values_list[0] if self.n_values_list else 10


class TinkerMemorizationEnv:
    """
    Memorization environment using Tinker SDK.

    Task: Given prompt "The secret code is:", output the target number.
    Reward: 1 if correct, 0 otherwise.
    """

    def __init__(
        self,
        target: int,
        n_values: int,
        tokenizer,
        renderer,
        prompt_template: str = "The secret code is:",
    ):
        self.target = target
        self.n_values = n_values
        self.tokenizer = tokenizer
        self.renderer = renderer
        self.prompt_template = prompt_template
        self.target_str = str(target)

    def get_prompt(self) -> str:
        """Get the prompt for the model."""
        return self.prompt_template

    def get_prompt_tokens(self) -> List[int]:
        """Get tokenized prompt."""
        messages = [{"role": "user", "content": self.prompt_template}]
        model_input = self.renderer.build_generation_prompt(messages)
        return model_input.to_ints()

    def get_target_tokens(self) -> List[int]:
        """Get tokenized target response."""
        return self.tokenizer.encode(f" {self.target_str}", add_special_tokens=False)

    def reward(self, response: str) -> float:
        """
        Compute reward for a response.

        Args:
            response: Model's generated response

        Returns:
            1.0 if correct, 0.0 otherwise
        """
        response_clean = response.strip()

        try:
            tokens = response_clean.split()
            for token in tokens:
                token_clean = ''.join(c for c in token if c.isdigit())
                if token_clean:
                    predicted = int(token_clean)
                    return 1.0 if predicted == self.target else 0.0
        except (ValueError, IndexError):
            pass

        return 0.0

    def reward_from_tokens(self, tokens: List[int]) -> float:
        """Compute reward from token output."""
        response = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return self.reward(response)

    @property
    def entropy(self) -> float:
        """Entropy of the target distribution (bits)."""
        return np.log2(self.n_values)


class TinkerSupervisedTrainer:
    """
    Train LLM with LoRA using supervised learning via Tinker SDK.

    Uses cross_entropy loss function.
    """

    # Default timeout for save_weights_and_get_sampling_client calls
    # Increased from 120 to 300 to handle API delays
    SAVE_WEIGHTS_TIMEOUT = 300

    def __init__(
        self,
        training_client,
        sampling_client,
        env: TinkerMemorizationEnv,
        learning_rate: float = 1e-4,
        wandb_callback=None,
        run_metadata: Optional[Dict[str, Any]] = None,
    ):
        import tinker

        self.training_client = training_client
        self.sampling_client = sampling_client
        self.env = env
        self.learning_rate = learning_rate
        self.history = []
        self.wandb_callback = wandb_callback
        self.run_metadata = run_metadata or {}

        # Pre-compute training data
        prompt_tokens = env.get_prompt_tokens()
        target_tokens = env.get_target_tokens()

        # Create full sequence: prompt + target
        self.full_tokens = prompt_tokens + target_tokens
        prompt_len = len(prompt_tokens)

        # Weights: 0 for prompt tokens, 1 for target tokens
        self.weights = [0.0] * prompt_len + [1.0] * len(target_tokens)

        # Create Datum for supervised learning
        self.datum = tinker.Datum(
            model_input=tinker.types.ModelInput.from_ints(self.full_tokens),
            loss_fn_inputs={
                "target_tokens": self.full_tokens,
                "weights": self.weights,
            }
        )

    def train_step(self) -> float:
        """Single supervised training step using Tinker."""
        import tinker

        # Submit forward_backward and optim_step together for efficiency (sync API)
        # The sync methods return Futures, which we wait on with .result()
        fwd_bwd_future = self.training_client.forward_backward(
            [self.datum], loss_fn="cross_entropy"
        )
        optim_future = self.training_client.optim_step(
            tinker.types.AdamParams(learning_rate=self.learning_rate)
        )

        # Wait for results
        fwd_bwd_result = fwd_bwd_future.result()
        optim_result = optim_future.result()

        # Extract loss from metrics - use loss:sum pattern for proper Tinker SDK metrics
        metrics = fwd_bwd_result.metrics
        loss = metrics.get("loss:sum", metrics.get("loss:mean", metrics.get("loss", 0.0)))
        return loss

    def evaluate(self) -> float:
        """Evaluate accuracy using greedy decoding with current trained weights."""
        import tinker

        # Refresh sampling client to use current trained weights (with retry for resilience)
        self.sampling_client = save_weights_with_retry(
            self.training_client,
            timeout=self.SAVE_WEIGHTS_TIMEOUT,
        )

        prompt_tokens = self.env.get_prompt_tokens()

        # Sample with temperature=0 (greedy)
        result = self.sampling_client.sample(
            prompt=tinker.types.ModelInput.from_ints(prompt_tokens),
            sampling_params=tinker.SamplingParams(
                max_tokens=10,
                temperature=0.01,  # Near-greedy
            ),
            num_samples=1,
        ).result()

        if result.sequences:
            response_tokens = result.sequences[0].tokens
            return self.env.reward_from_tokens(response_tokens)
        return 0.0

    def train(
        self,
        max_episodes: int,
        eval_every: int = 10,
        target_accuracy: float = 0.95,
    ) -> Dict[str, Any]:
        """Train until convergence."""
        for episode in range(max_episodes):
            loss = self.train_step()

            if episode % eval_every == 0:
                accuracy = self.evaluate()
                self.history.append({
                    "episode": episode,
                    "loss": loss,
                    "accuracy": accuracy,
                })

                logger.debug(f"SL Episode {episode}: loss={loss:.4f}, acc={accuracy:.2f}")

                # Step-level wandb logging
                if self.wandb_callback:
                    self.wandb_callback({
                        "supervised/loss": loss,
                        "supervised/accuracy": accuracy,
                        "supervised/episode": episode,
                        **{f"meta/{k}": v for k, v in self.run_metadata.items()},
                    })

                if episode > 0 and accuracy >= target_accuracy:
                    return {
                        "episodes_to_converge": episode + 1,
                        "history": self.history,
                        "final_accuracy": accuracy,
                        "converged": True,
                    }

        return {
            "episodes_to_converge": max_episodes,
            "history": self.history,
            "final_accuracy": self.evaluate(),
            "converged": False,
        }


class TinkerRLTrainer:
    """
    Train LLM with LoRA using REINFORCE via Tinker SDK.

    Uses importance_sampling loss function for policy gradient updates.
    """

    # Default timeout for save_weights_and_get_sampling_client calls
    # Increased from 120 to 300 to handle API delays
    SAVE_WEIGHTS_TIMEOUT = 300

    # How often to refresh sampling client weights
    # Importance sampling corrects for off-policy samples, so we don't need
    # to refresh every step - this dramatically reduces API calls
    REFRESH_WEIGHTS_EVERY = 10

    def __init__(
        self,
        training_client,
        sampling_client,
        env: TinkerMemorizationEnv,
        learning_rate: float = 5e-4,
        baseline_momentum: float = 0.99,
        temperature: float = 1.0,
        samples_per_episode: int = 8,
        wandb_callback=None,
        run_metadata: Optional[Dict[str, Any]] = None,
    ):
        import tinker

        self.training_client = training_client
        self.sampling_client = sampling_client
        self.env = env
        self.learning_rate = learning_rate
        self.temperature = temperature
        self.samples_per_episode = samples_per_episode

        self.baseline = 0.0
        self.baseline_momentum = baseline_momentum
        self.history = []
        self.wandb_callback = wandb_callback
        self.run_metadata = run_metadata or {}
        self._step_count = 0

    def train_step(self) -> Tuple[float, float]:
        """
        Single REINFORCE training step with multiple samples for variance reduction.

        Uses GRPO-like approach: sample multiple completions, compute per-batch
        baseline (mean reward), and use advantages relative to batch mean.
        This significantly reduces gradient variance compared to single-sample REINFORCE.
        """
        import tinker
        from tinker import types

        # Only refresh sampling client periodically to reduce API calls
        # The importance sampling loss function corrects for off-policy samples
        if self._step_count % self.REFRESH_WEIGHTS_EVERY == 0:
            self.sampling_client = save_weights_with_retry(
                self.training_client,
                timeout=self.SAVE_WEIGHTS_TIMEOUT,
            )
        self._step_count += 1

        prompt_tokens = self.env.get_prompt_tokens()

        # Sample multiple completions from current policy (variance reduction)
        # This follows the GRPO-like approach from "LoRA without regret"
        sample_result = self.sampling_client.sample(
            prompt=types.ModelInput.from_ints(prompt_tokens),
            sampling_params=tinker.SamplingParams(
                max_tokens=10,
                temperature=self.temperature,
            ),
            num_samples=self.samples_per_episode,
        ).result()

        if not sample_result.sequences:
            return 0.0, 0.0

        # Collect rewards for all samples
        samples_data = []
        rewards = []
        for sampled_seq in sample_result.sequences:
            response_tokens = sampled_seq.tokens
            logprobs = list(sampled_seq.logprobs) if sampled_seq.logprobs else [0.0] * len(response_tokens)
            reward = self.env.reward_from_tokens(response_tokens)
            rewards.append(reward)
            samples_data.append({
                "response_tokens": response_tokens,
                "logprobs": logprobs,
                "reward": reward,
            })

        # Compute batch mean reward for GRPO-like baseline (variance reduction)
        batch_mean_reward = np.mean(rewards)

        # Update running baseline with batch mean
        self.baseline = (
            self.baseline_momentum * self.baseline +
            (1 - self.baseline_momentum) * batch_mean_reward
        )

        # Create training data for all samples
        data = []
        for sample in samples_data:
            response_tokens = sample["response_tokens"]
            logprobs = sample["logprobs"]
            reward = sample["reward"]

            # Advantage relative to batch mean (GRPO-style)
            advantage = reward - batch_mean_reward

            # Full sequence = prompt + response
            full_tokens = prompt_tokens + list(response_tokens)

            # Build unshifted arrays first (aligned with full_tokens)
            full_logprobs = [0.0] * len(prompt_tokens) + list(logprobs)
            full_advantages = [0.0] * len(prompt_tokens) + [advantage] * len(response_tokens)

            # Apply token shifting for next-token prediction
            input_tokens = full_tokens[:-1]
            target_tokens = full_tokens[1:]
            shifted_logprobs = full_logprobs[1:]
            shifted_advantages = full_advantages[1:]

            datum = tinker.Datum(
                model_input=types.ModelInput.from_ints(input_tokens),
                loss_fn_inputs={
                    "target_tokens": target_tokens,
                    "logprobs": shifted_logprobs,
                    "advantages": shifted_advantages,
                }
            )
            data.append(datum)

        # Submit training step with all samples (sync API)
        fwd_bwd_future = self.training_client.forward_backward(
            data, loss_fn="importance_sampling"
        )
        optim_future = self.training_client.optim_step(
            types.AdamParams(learning_rate=self.learning_rate)
        )

        fwd_bwd_result = fwd_bwd_future.result()
        optim_result = optim_future.result()

        # Use loss:sum pattern for proper Tinker SDK metrics
        metrics = fwd_bwd_result.metrics
        loss = metrics.get("loss:sum", metrics.get("loss:mean", metrics.get("loss", 0.0)))

        # Return max reward (did we get any correct?) and loss
        return max(rewards), loss

    def evaluate(self) -> float:
        """Evaluate accuracy using greedy decoding with current trained weights."""
        import tinker

        # Refresh sampling client to use current trained weights (with retry for resilience)
        self.sampling_client = save_weights_with_retry(
            self.training_client,
            timeout=self.SAVE_WEIGHTS_TIMEOUT,
        )

        prompt_tokens = self.env.get_prompt_tokens()

        result = self.sampling_client.sample(
            prompt=tinker.types.ModelInput.from_ints(prompt_tokens),
            sampling_params=tinker.SamplingParams(
                max_tokens=10,
                temperature=0.01,
            ),
            num_samples=1,
        ).result()

        if result.sequences:
            response_tokens = result.sequences[0].tokens
            return self.env.reward_from_tokens(response_tokens)
        return 0.0

    def train(
        self,
        max_episodes: int,
        eval_every: int = 10,
        target_accuracy: float = 0.95,
    ) -> Dict[str, Any]:
        """Train with REINFORCE until convergence."""
        for episode in range(max_episodes):
            reward, loss = self.train_step()

            if episode % eval_every == 0:
                accuracy = self.evaluate()
                self.history.append({
                    "episode": episode,
                    "reward": reward,
                    "loss": loss,
                    "accuracy": accuracy,
                    "baseline": self.baseline,
                })

                logger.debug(f"RL Episode {episode}: reward={reward:.2f}, acc={accuracy:.2f}")

                # Step-level wandb logging
                if self.wandb_callback:
                    self.wandb_callback({
                        "rl/reward": reward,
                        "rl/loss": loss,
                        "rl/accuracy": accuracy,
                        "rl/baseline": self.baseline,
                        "rl/episode": episode,
                        **{f"meta/{k}": v for k, v in self.run_metadata.items()},
                    })

                if episode > 0 and accuracy >= target_accuracy:
                    return {
                        "episodes_to_converge": episode + 1,
                        "history": self.history,
                        "final_accuracy": accuracy,
                        "converged": True,
                    }

        return {
            "episodes_to_converge": max_episodes,
            "history": self.history,
            "final_accuracy": self.evaluate(),
            "converged": False,
        }


def run_lora_rank_experiment(config: LoRARankConfig) -> Dict[str, Any]:
    """
    Run the LoRA rank sweep experiment using Tinker SDK.

    For each LoRA rank and seed:
    1. Create a new LoRA training client with that rank
    2. Train with supervised learning
    3. Train with RL (REINFORCE via importance_sampling)
    4. Record episodes to convergence

    Returns:
        Complete results with analysis
    """
    import tinker
    from tinker_cookbook import renderers, tokenizer_utils

    # Checkpoint file for resuming interrupted runs
    checkpoint_file = Path(config.output_dir) / "checkpoint.json"
    os.makedirs(config.output_dir, exist_ok=True)

    # Try to load existing checkpoint
    completed_runs = set()  # Set of (rank, seed) tuples that are already done
    results = {
        "config": asdict(config),
        "timestamp": datetime.now().isoformat(),
        "platform": "tinker",
        "model": config.model_name,
        "ranks": {},
    }

    if checkpoint_file.exists():
        try:
            with open(checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            results = checkpoint.get("results", results)
            completed_runs = set(tuple(x) for x in checkpoint.get("completed_runs", []))
            logger.info(f"Loaded checkpoint: {len(completed_runs)} runs already completed")
        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}")

    def save_checkpoint():
        """Save current progress to checkpoint file."""
        checkpoint = {
            "results": results,
            "completed_runs": list(completed_runs),
            "last_updated": datetime.now().isoformat(),
        }
        try:
            with open(checkpoint_file, 'w') as f:
                json.dump(checkpoint, f, indent=2)
            logger.debug(f"Checkpoint saved: {len(completed_runs)} runs completed")
        except Exception as e:
            logger.warning(f"Failed to save checkpoint: {e}")

    # Initialize wandb
    wandb_run = None
    wandb_callback = None
    if WANDB_AVAILABLE:
        try:
            wandb_run = wandb.init(
                project="memorization-study",
                name=f"lora_sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config={
                    "model": config.model_name,
                    "lora_ranks": config.lora_ranks,
                    "n_seeds": config.n_seeds,
                    "max_episodes": config.max_episodes,
                    "n_values": config.n_values,
                },
            )
            logger.info(f"wandb initialized: {wandb_run.url}")

            # Create callback for step-level logging
            def wandb_callback(metrics: Dict[str, Any]):
                try:
                    wandb.log(metrics)
                except Exception as e:
                    logger.warning(f"wandb log failed: {e}")

        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            wandb_run = None

    # Initialize Tinker service client
    service_client = tinker.ServiceClient()

    # Get tokenizer and renderer (shared across all runs)
    tokenizer = tokenizer_utils.get_tokenizer(config.model_name)
    renderer = renderers.get_renderer(config.renderer_name, tokenizer)

    for rank in config.lora_ranks:
        logger.info(f"\n{'='*60}")
        logger.info(f"LoRA Rank: {rank}")
        logger.info(f"{'='*60}")

        # Initialize or load rank results from checkpoint
        if str(rank) in results["ranks"]:
            rank_results = results["ranks"][str(rank)]
            logger.info(f"Loaded {len(rank_results.get('supervised', []))} supervised and {len(rank_results.get('rl', []))} RL results from checkpoint")
        else:
            rank_results = {
                "supervised": [],
                "rl": [],
            }

        for seed in range(config.n_seeds):
            # Check if this (rank, seed) is already completed
            if (rank, seed) in completed_runs:
                logger.info(f"\n--- Seed {seed} --- SKIPPED (already completed)")
                continue

            logger.info(f"\n--- Seed {seed} ---")

            # Set seeds
            random.seed(seed)
            np.random.seed(seed)

            # Generate random target
            target = random.randint(1, config.n_values)
            logger.info(f"Target: {target}")

            # --- Supervised Learning ---
            logger.info("Training: Supervised (cross_entropy)")

            # Create fresh training client with this LoRA rank
            training_client_sup = service_client.create_lora_training_client(
                base_model=config.model_name,
                rank=rank,
            )

            # Create sampling client from initial weights (with retry for resilience)
            sampling_client_sup = save_weights_with_retry(
                training_client_sup,
                timeout=300,
            )

            env_sup = TinkerMemorizationEnv(
                target=target,
                n_values=config.n_values,
                tokenizer=tokenizer,
                renderer=renderer,
                prompt_template=config.prompt_template,
            )

            trainer_sup = TinkerSupervisedTrainer(
                training_client=training_client_sup,
                sampling_client=sampling_client_sup,
                env=env_sup,
                learning_rate=config.learning_rate,
                wandb_callback=wandb_callback,
                run_metadata={"rank": rank, "seed": seed, "target": target},
            )

            result_sup = trainer_sup.train(
                max_episodes=config.max_episodes,
                eval_every=config.eval_every,
                target_accuracy=config.target_accuracy,
            )

            rank_results["supervised"].append({
                "seed": seed,
                "target": target,
                "episodes": result_sup["episodes_to_converge"],
                "converged": result_sup["converged"],
                "final_accuracy": result_sup["final_accuracy"],
            })
            logger.info(f"Supervised: {result_sup['episodes_to_converge']} episodes (converged={result_sup['converged']})")

            # Log to wandb
            if wandb_run:
                wandb.log({
                    "supervised/episodes": result_sup["episodes_to_converge"],
                    "supervised/converged": 1 if result_sup["converged"] else 0,
                    "supervised/final_accuracy": result_sup["final_accuracy"],
                    "rank": rank,
                    "seed": seed,
                })

            # --- RL (REINFORCE via importance_sampling) ---
            logger.info("Training: RL (importance_sampling)")

            # Create fresh training client with this LoRA rank
            training_client_rl = service_client.create_lora_training_client(
                base_model=config.model_name,
                rank=rank,
            )

            # Create sampling client from initial weights (with retry for resilience)
            sampling_client_rl = save_weights_with_retry(
                training_client_rl,
                timeout=300,
            )

            env_rl = TinkerMemorizationEnv(
                target=target,
                n_values=config.n_values,
                tokenizer=tokenizer,
                renderer=renderer,
                prompt_template=config.prompt_template,
            )

            trainer_rl = TinkerRLTrainer(
                training_client=training_client_rl,
                sampling_client=sampling_client_rl,
                env=env_rl,
                learning_rate=config.learning_rate,
                baseline_momentum=config.baseline_momentum,
                temperature=config.temperature,
                samples_per_episode=config.rl_samples_per_episode,
                wandb_callback=wandb_callback,
                run_metadata={"rank": rank, "seed": seed, "target": target},
            )

            result_rl = trainer_rl.train(
                max_episodes=config.max_episodes,
                eval_every=config.eval_every,
                target_accuracy=config.target_accuracy,
            )

            rank_results["rl"].append({
                "seed": seed,
                "target": target,
                "episodes": result_rl["episodes_to_converge"],
                "converged": result_rl["converged"],
                "final_accuracy": result_rl["final_accuracy"],
            })
            logger.info(f"RL: {result_rl['episodes_to_converge']} episodes (converged={result_rl['converged']})")

            # Log to wandb
            if wandb_run:
                wandb.log({
                    "rl/episodes": result_rl["episodes_to_converge"],
                    "rl/converged": 1 if result_rl["converged"] else 0,
                    "rl/final_accuracy": result_rl["final_accuracy"],
                    "rank": rank,
                    "seed": seed,
                })

            # Mark this (rank, seed) as completed and save checkpoint
            completed_runs.add((rank, seed))
            results["ranks"][str(rank)] = rank_results
            save_checkpoint()
            logger.info(f"Checkpoint saved: rank={rank}, seed={seed} completed")

        # Compute statistics for this rank (only if we have results)
        sup_episodes = [r["episodes"] for r in rank_results["supervised"]]
        rl_episodes = [r["episodes"] for r in rank_results["rl"]]
        sup_converged = sum(1 for r in rank_results["supervised"] if r["converged"])
        rl_converged = sum(1 for r in rank_results["rl"] if r["converged"])

        # Only compute stats if we have results
        if sup_episodes and rl_episodes:
            rank_results["stats"] = {
                "supervised": {
                    "mean": float(np.mean(sup_episodes)),
                    "std": float(np.std(sup_episodes)),
                    "converged_count": sup_converged,
                    "convergence_rate": sup_converged / len(sup_episodes),
                },
                "rl": {
                    "mean": float(np.mean(rl_episodes)),
                    "std": float(np.std(rl_episodes)),
                    "converged_count": rl_converged,
                    "convergence_rate": rl_converged / len(rl_episodes),
                },
            }

            results["ranks"][str(rank)] = rank_results

            logger.info(f"\nRank {rank} Summary:")
            logger.info(f"  Supervised: {sup_converged}/{len(sup_episodes)} converged, mean={np.mean(sup_episodes):.1f} episodes")
            logger.info(f"  RL: {rl_converged}/{len(rl_episodes)} converged, mean={np.mean(rl_episodes):.1f} episodes")
        else:
            logger.info(f"\nRank {rank}: No new results (all from checkpoint)")

        # Log rank summary to wandb
        if wandb_run and sup_episodes and rl_episodes:
            wandb.log({
                f"rank_{rank}/supervised_convergence_rate": sup_converged / len(sup_episodes),
                f"rank_{rank}/rl_convergence_rate": rl_converged / len(rl_episodes),
                f"rank_{rank}/supervised_mean_episodes": float(np.mean(sup_episodes)),
                f"rank_{rank}/rl_mean_episodes": float(np.mean(rl_episodes)),
            })

    # Compute minimum viable rank analysis
    results["analysis"] = compute_minimum_rank_analysis(results, config)

    # Finish wandb
    if wandb_run:
        try:
            wandb.finish()
        except Exception:
            pass

    return results


def compute_minimum_rank_analysis(
    results: Dict[str, Any],
    config: LoRARankConfig,
) -> Dict[str, Any]:
    """
    Analyze results to find minimum viable LoRA rank for each method.

    Key metric: Minimum rank where convergence rate >= 80%
    """
    from scipy import stats as scipy_stats

    analysis = {
        "supervised_min_rank": None,
        "rl_min_rank": None,
        "rank_comparison": [],
        "statistical_tests": [],
        "hypothesis_supported": None,
    }

    convergence_threshold = 0.8

    for rank in config.lora_ranks:
        # Results are stored with string keys for JSON serialization
        rank_data = results["ranks"][str(rank)]
        sup_stats = rank_data["stats"]["supervised"]
        rl_stats = rank_data["stats"]["rl"]

        sup_episodes = [r["episodes"] for r in rank_data["supervised"]]
        rl_episodes = [r["episodes"] for r in rank_data["rl"]]

        def compute_ci(values):
            if len(values) < 2:
                return (np.mean(values), np.mean(values))
            mean = np.mean(values)
            sem = np.std(values, ddof=1) / np.sqrt(len(values))
            t_crit = scipy_stats.t.ppf(0.975, df=len(values) - 1)
            return (mean - t_crit * sem, mean + t_crit * sem)

        sup_ci = compute_ci(sup_episodes)
        rl_ci = compute_ci(rl_episodes)

        # Statistical test
        if len(sup_episodes) >= 2 and len(rl_episodes) >= 2:
            try:
                u_stat, p_value = scipy_stats.mannwhitneyu(
                    sup_episodes, rl_episodes, alternative='two-sided'
                )
                n1, n2 = len(sup_episodes), len(rl_episodes)
                effect_size = 1 - (2 * u_stat) / (n1 * n2)
            except ValueError:
                u_stat, p_value, effect_size = None, None, None
        else:
            u_stat, p_value, effect_size = None, None, None

        comparison = {
            "rank": rank,
            "supervised_convergence_rate": sup_stats["convergence_rate"],
            "rl_convergence_rate": rl_stats["convergence_rate"],
            "supervised_mean_episodes": sup_stats["mean"],
            "supervised_std": sup_stats["std"],
            "supervised_ci_95": sup_ci,
            "rl_mean_episodes": rl_stats["mean"],
            "rl_std": rl_stats["std"],
            "rl_ci_95": rl_ci,
        }
        analysis["rank_comparison"].append(comparison)

        if p_value is not None:
            analysis["statistical_tests"].append({
                "rank": rank,
                "test": "Mann-Whitney U",
                "statistic": float(u_stat),
                "p_value": float(p_value),
                "effect_size": float(effect_size),
                "significant": p_value < 0.05,
            })

        # Find minimum viable rank
        if analysis["supervised_min_rank"] is None and sup_stats["convergence_rate"] >= convergence_threshold:
            analysis["supervised_min_rank"] = rank

        if analysis["rl_min_rank"] is None and rl_stats["convergence_rate"] >= convergence_threshold:
            analysis["rl_min_rank"] = rank

    # Check hypothesis
    if analysis["supervised_min_rank"] is not None and analysis["rl_min_rank"] is not None:
        analysis["hypothesis_supported"] = analysis["rl_min_rank"] < analysis["supervised_min_rank"]
        analysis["rank_ratio"] = analysis["supervised_min_rank"] / analysis["rl_min_rank"]

        entropy_bits = np.log2(config.n_values)
        analysis["theory"] = {
            "entropy_bits": float(entropy_bits),
            "supervised_bits_per_episode": float(entropy_bits),
            "rl_bits_per_episode": 1.0,
            "predicted_rank_ratio": float(entropy_bits),
        }
    else:
        analysis["hypothesis_supported"] = None
        analysis["note"] = "Could not determine minimum ranks (some methods didn't converge)"

    return analysis


def generate_markdown_report(results: Dict[str, Any], config: LoRARankConfig) -> str:
    """Generate markdown report of results."""
    lines = [
        "# LoRA Rank Sweep Experiment Results",
        "",
        f"**Generated:** {results['timestamp']}",
        f"**Platform:** Tinker SDK",
        f"**Model:** {config.model_name}",
        f"**N Values:** {config.n_values}",
        f"**Seeds per condition:** {config.n_seeds}",
        f"**Max episodes:** {config.max_episodes}",
        f"**Target accuracy:** {config.target_accuracy * 100:.0f}%",
        "",
        "## Hypothesis",
        "",
        "From the 'LoRA without regret' blog post:",
        "- Supervised learning receives log(n) bits per episode (full target)",
        "- RL receives O(1) bits per episode (binary reward)",
        "- Therefore, RL should be able to use **lower-rank LoRA adapters** than supervised",
        "",
        "## Results Summary",
        "",
        "### Convergence by LoRA Rank",
        "",
        "| Rank | Supervised Conv. | Supervised Eps (95% CI) | RL Conv. | RL Eps (95% CI) |",
        "|------|-----------------|-------------------------|----------|-----------------|",
    ]

    for comp in results["analysis"]["rank_comparison"]:
        sup_ci = comp.get("supervised_ci_95", (0, 0))
        rl_ci = comp.get("rl_ci_95", (0, 0))

        lines.append(
            f"| {comp['rank']} | "
            f"{comp['supervised_convergence_rate']*100:.0f}% | "
            f"{comp['supervised_mean_episodes']:.1f} [{sup_ci[0]:.1f}, {sup_ci[1]:.1f}] | "
            f"{comp['rl_convergence_rate']*100:.0f}% | "
            f"{comp['rl_mean_episodes']:.1f} [{rl_ci[0]:.1f}, {rl_ci[1]:.1f}] |"
        )

    # Statistical tests
    if results["analysis"].get("statistical_tests"):
        lines.extend([
            "",
            "### Statistical Comparisons (Supervised vs RL)",
            "",
            "| Rank | Test | Statistic | p-value | Effect Size | Significant |",
            "|------|------|-----------|---------|-------------|-------------|",
        ])
        for test in results["analysis"]["statistical_tests"]:
            sig = "Yes*" if test["significant"] else "No"
            lines.append(
                f"| {test['rank']} | {test['test']} | "
                f"{test['statistic']:.2f} | {test['p_value']:.4f} | "
                f"{test['effect_size']:.3f} | {sig} |"
            )

    lines.extend([
        "",
        "### Minimum Viable Rank Analysis",
        "",
        f"**Supervised minimum rank (80% convergence):** {results['analysis']['supervised_min_rank']}",
        f"**RL minimum rank (80% convergence):** {results['analysis']['rl_min_rank']}",
        "",
    ])

    if results["analysis"]["hypothesis_supported"] is not None:
        if results["analysis"]["hypothesis_supported"]:
            lines.extend([
                "### Hypothesis: **SUPPORTED** :white_check_mark:",
                "",
                f"RL converges with lower LoRA rank ({results['analysis']['rl_min_rank']}) "
                f"than supervised ({results['analysis']['supervised_min_rank']}).",
                "",
                f"**Observed rank ratio:** {results['analysis']['rank_ratio']:.2f}x",
            ])
            if "theory" in results["analysis"]:
                theory = results["analysis"]["theory"]
                lines.extend([
                    f"**Theoretical prediction:** {theory['predicted_rank_ratio']:.2f}x (based on log2(n) bits)",
                    "",
                    "This supports the information-theoretic argument that RL's lower",
                    "bits-per-episode allows it to work with fewer parameters.",
                ])
        else:
            lines.extend([
                "### Hypothesis: **NOT SUPPORTED** :x:",
                "",
                f"RL did not converge with lower rank than supervised.",
                "",
                f"- RL minimum rank: {results['analysis']['rl_min_rank']}",
                f"- Supervised minimum rank: {results['analysis']['supervised_min_rank']}",
            ])
    else:
        lines.extend([
            "### Hypothesis: **INCONCLUSIVE** :question:",
            "",
            results["analysis"].get("note", "Could not determine minimum ranks."),
        ])

    lines.extend([
        "",
        "## Theoretical Background",
        "",
        "### Information Theory",
        "",
        f"- **Entropy of target:** log2({config.n_values}) = {np.log2(config.n_values):.2f} bits",
        "- **Supervised bits/episode:** log2(n) (receives full target each episode)",
        "- **RL bits/episode:** 1 (binary correct/incorrect feedback)",
        "",
        "### LoRA Parameter Efficiency",
        "",
        "LoRA rank determines the expressivity of the adapter:",
        "- Lower rank = fewer parameters = less capacity to store information",
        "- The hypothesis predicts RL can use lower rank because it needs to store",
        "  less information per episode to make progress",
        "",
        "## Methodology",
        "",
        f"- **Platform:** Tinker SDK (distributed training)",
        f"- **Model:** {config.model_name}",
        f"- **Seeds:** {config.n_seeds} independent random seeds per condition",
        "- **Confidence intervals:** 95% CI using t-distribution",
        "- **Statistical test:** Mann-Whitney U (non-parametric)",
        "- **Convergence threshold:** 80% of seeds must converge",
        f"- **Target accuracy:** {config.target_accuracy * 100:.0f}%",
        "",
        "### Training Methods",
        "",
        "- **Supervised:** Uses `cross_entropy` loss function",
        "- **RL:** Uses `importance_sampling` loss function (REINFORCE)",
        "",
        "## Reproducibility",
        "",
        "```bash",
        "# Requires TINKER_API_KEY environment variable",
        "python lora_rank_experiment.py",
        "```",
    ])

    return "\n".join(lines)


def main():
    """
    Run the LoRA rank sweep experiment.

    V3 Changes (debugging why nothing converges):
    - Start with higher ranks [8, 16, 32, 64] to find where learning works
    - Use much higher learning rate (1e-3) - LoRA needs aggressive LR
    - Keep n=10 for simplicity
    - Only 3 seeds for faster debugging
    - If high ranks work, we'll sweep down to find minimum

    Previous issues:
    - V1: n=100, lr=1e-4, ranks=[1,2,4,8,16,32] -> 0% convergence
    - V2: n=10, lr=5e-4, ranks=[1,2,4,8,16,32] -> Still 0% at rank 1

    Hypothesis: Rank 1 simply doesn't have enough parameters for memorization.
    The blog's rank-1 result was for reasoning (activating latent knowledge),
    not pure memorization of random numbers.
    """
    if not check_dependencies():
        print("\nThis experiment requires the Tinker SDK.")
        print("Install with: pip install tinker tinker-cookbook")
        print("Set TINKER_API_KEY environment variable.")
        sys.exit(1)

    config = LoRARankConfig(
        n_seeds=3,  # Minimal for debugging
        n_values_list=[10],  # Keep simple
        max_episodes=500,  # Reduce for faster iteration
        learning_rate=1e-3,  # Much higher LR for LoRA
        rl_samples_per_episode=8,  # Variance reduction
        lora_ranks=[8, 16, 32, 64],  # Start with higher ranks
    )

    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)

    # Run experiment
    results = run_lora_rank_experiment(config)

    # Save results
    results_path = os.path.join(config.output_dir, "lora_rank_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    logger.info(f"Saved results to {results_path}")

    # Generate and save report
    report = generate_markdown_report(results, config)
    report_path = os.path.join(config.output_dir, "LORA_RANK_RESULTS.md")
    with open(report_path, "w") as f:
        f.write(report)
    logger.info(f"Saved report to {report_path}")

    # Print summary
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)
    print(f"\nSupervised min rank: {results['analysis']['supervised_min_rank']}")
    print(f"RL min rank: {results['analysis']['rl_min_rank']}")
    if results['analysis']['hypothesis_supported'] is not None:
        status = "SUPPORTED" if results['analysis']['hypothesis_supported'] else "NOT SUPPORTED"
        print(f"\nHypothesis: {status}")


if __name__ == "__main__":
    main()
