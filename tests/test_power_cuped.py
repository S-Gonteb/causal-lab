import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_lab.cuped import simulate_cuped_experiment
from causal_lab.power import compute_two_proportion_power, run_power_analysis


def test_power_monotonic_and_reaches_target() -> None:
    baseline_rate = 0.10
    relative_mde = 0.10
    target_power = 0.80
    alpha = 0.05
    allocation_ratio = 1.0

    result = run_power_analysis(
        baseline_rate=baseline_rate,
        relative_mde=relative_mde,
        alpha=alpha,
        target_power=target_power,
        allocation_ratio=allocation_ratio,
        daily_traffic=2000,
    )

    for label, curve in result.power_curves.items():
        assert np.all(np.diff(curve) >= 0.0), f"Power curve {label} is not monotonic"

    achieved_power = compute_two_proportion_power(
        baseline_rate=baseline_rate,
        relative_mde=relative_mde,
        n_control=result.required_n_control,
        allocation_ratio=allocation_ratio,
        alpha=alpha,
    )
    assert achieved_power >= target_power

    if result.required_n_control > 1:
        below_power = compute_two_proportion_power(
            baseline_rate=baseline_rate,
            relative_mde=relative_mde,
            n_control=result.required_n_control - 1,
            allocation_ratio=allocation_ratio,
            alpha=alpha,
        )
        assert below_power < target_power


def test_cuped_high_correlation_variance_reduction_and_unbiased_ate() -> None:
    true_lift = 1.5
    result = simulate_cuped_experiment(
        n_per_arm=5000,
        rho=0.7,
        true_lift=true_lift,
        baseline_mean=100.0,
        std=25.0,
        alpha=0.05,
        seed=42,
    )
    assert abs(result.empirical_var_reduction - 0.49) <= 0.06
    assert abs(result.cuped_ate - true_lift) <= 3.0 * result.cuped_se
    assert result.cuped_se < result.raw_se


def test_cuped_zero_correlation_minimal_reduction() -> None:
    result = simulate_cuped_experiment(
        n_per_arm=5000,
        rho=0.0,
        true_lift=1.5,
        baseline_mean=100.0,
        std=25.0,
        alpha=0.05,
        seed=42,
    )
    assert result.empirical_var_reduction < 0.03
