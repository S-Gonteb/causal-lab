"""Vectorized A/A peeking bias and sequential alpha-spending simulator."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class PeekingSimulationResult:
    """Results from simulating repeated peeking under a true null hypothesis."""

    fixed_fpr: float
    naive_peeking_fpr: float
    sequential_fpr: float
    peek_indices: np.ndarray
    naive_cumulative_fpr: np.ndarray
    sequential_cumulative_fpr: np.ndarray
    sample_p_paths: np.ndarray
    alpha_spending_thresholds: np.ndarray


def simulate_peeking(
    n_simulations: int = 3000,
    n_peeks: int = 10,
    sample_size_per_arm: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> PeekingSimulationResult:
    """Simulate A/A tests with repeated peeking under Y_A, Y_B ~ N(0, 1).

    Uses exact batch-sum increments between evenly spaced checkpoints so
    simulations run in milliseconds without materializing per-observation arrays.
    """
    if n_simulations < 1:
        raise ValueError("n_simulations must be at least 1")
    if n_peeks < 1:
        raise ValueError("n_peeks must be at least 1")
    if sample_size_per_arm < n_peeks:
        raise ValueError("sample_size_per_arm must be >= n_peeks")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")

    checkpoint_sizes = np.linspace(
        sample_size_per_arm / n_peeks,
        sample_size_per_arm,
        n_peeks,
        dtype=int,
    )
    checkpoint_sizes[-1] = sample_size_per_arm
    batch_sizes = np.diff(np.concatenate(([0], checkpoint_sizes)))

    rng = np.random.default_rng(seed)
    batch_diffs = rng.normal(
        loc=0.0,
        scale=np.sqrt(2.0 * batch_sizes),
        size=(n_simulations, n_peeks),
    )
    cum_diffs = np.cumsum(batch_diffs, axis=1)
    z_stats = cum_diffs / np.sqrt(2.0 * checkpoint_sizes)
    p_values = 2.0 * norm.sf(np.abs(z_stats))

    fixed_fpr = float(np.mean(p_values[:, -1] < alpha))

    naive_hits = np.maximum.accumulate(p_values < alpha, axis=1)
    naive_cumulative_fpr = np.mean(naive_hits, axis=0)
    naive_peeking_fpr = float(naive_cumulative_fpr[-1])

    info_fractions = checkpoint_sizes / sample_size_per_arm
    z_alpha_half = float(norm.isf(alpha / 2.0))
    cum_spend = 2.0 * norm.sf(z_alpha_half / np.sqrt(info_fractions))
    cum_spend[-1] = alpha
    alpha_spending_thresholds = np.diff(np.concatenate(([0.0], cum_spend)))

    sequential_hits = np.maximum.accumulate(
        p_values < alpha_spending_thresholds,
        axis=1,
    )
    sequential_cumulative_fpr = np.mean(sequential_hits, axis=0)
    sequential_fpr = float(sequential_cumulative_fpr[-1])

    return PeekingSimulationResult(
        fixed_fpr=fixed_fpr,
        naive_peeking_fpr=naive_peeking_fpr,
        sequential_fpr=sequential_fpr,
        peek_indices=np.arange(1, n_peeks + 1),
        naive_cumulative_fpr=naive_cumulative_fpr,
        sequential_cumulative_fpr=sequential_cumulative_fpr,
        sample_p_paths=p_values[:15].copy(),
        alpha_spending_thresholds=alpha_spending_thresholds,
    )
