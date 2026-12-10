"""Tests for the peeking bias simulation engine."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_lab.peeking import simulate_peeking


def test_single_peek_all_fprs_equal() -> None:
    """With a single peek, fixed, naive, and sequential FPRs must match."""
    result = simulate_peeking(n_simulations=3000, n_peeks=1, alpha=0.05, seed=42)
    assert result.fixed_fpr == result.naive_peeking_fpr
    assert result.fixed_fpr == result.sequential_fpr


def test_peeking_inflation_and_obrien_fleming_control() -> None:
    """With 10 peeks, naive peeking inflates FPR while O'Brien-Fleming controls it."""
    result = simulate_peeking(
        n_simulations=3000,
        n_peeks=10,
        sample_size_per_arm=2000,
        alpha=0.05,
        seed=42,
    )
    assert 0.035 <= result.fixed_fpr <= 0.065
    assert result.naive_peeking_fpr > 0.14
    assert result.sequential_fpr <= 0.06
