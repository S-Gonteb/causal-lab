from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class PowerAnalysisResult:
    required_n_control: int
    required_n_treatment: int
    total_required_n: int
    days_to_run: float
    sample_sizes: np.ndarray
    power_curves: dict[str, np.ndarray]


def compute_two_proportion_power(
    baseline_rate: float,
    relative_mde: float,
    n_control: float,
    allocation_ratio: float = 1.0,
    alpha: float = 0.05,
) -> float:
    if not (0.0 < baseline_rate < 1.0):
        raise ValueError("baseline_rate must be strictly between 0 and 1")
    if relative_mde == 0.0:
        raise ValueError("relative_mde must be non-zero")
    if n_control <= 0.0:
        raise ValueError("n_control must be positive")
    if allocation_ratio <= 0.0:
        raise ValueError("allocation_ratio must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")

    p1 = float(baseline_rate)
    p2 = p1 * (1.0 + float(relative_mde))
    if not (0.0 < p2 < 1.0):
        raise ValueError("treatment rate baseline_rate * (1 + relative_mde) must be in (0, 1)")

    n1 = float(n_control)
    n2 = n1 * float(allocation_ratio)

    p_pool = (n1 * p1 + n2 * p2) / (n1 + n2)
    se_null = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    se_alt = np.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2)

    z_crit = float(norm.isf(alpha / 2.0))
    delta = abs(p2 - p1)

    upper_tail = float(norm.sf((z_crit * se_null - delta) / se_alt))
    lower_tail = float(norm.cdf((-z_crit * se_null - delta) / se_alt))
    return float(np.clip(upper_tail + lower_tail, 0.0, 1.0))


def _solve_required_n_control(
    baseline_rate: float,
    relative_mde: float,
    alpha: float,
    target_power: float,
    allocation_ratio: float,
) -> int:
    p1 = float(baseline_rate)
    p2 = p1 * (1.0 + float(relative_mde))
    r = float(allocation_ratio)
    p_pool = (p1 + r * p2) / (1.0 + r)

    z_alpha = float(norm.isf(alpha / 2.0))
    z_beta = float(norm.ppf(target_power))
    delta = abs(p2 - p1)

    num = z_alpha * np.sqrt(p_pool * (1.0 - p_pool) * (1.0 + 1.0 / r)) + z_beta * np.sqrt(
        p1 * (1.0 - p1) + p2 * (1.0 - p2) / r
    )
    approx_n = max(2, int(np.ceil((num / delta) ** 2)))

    low = 1
    high = max(approx_n * 2, 16)
    while compute_two_proportion_power(baseline_rate, relative_mde, high, allocation_ratio, alpha) < target_power:
        low = high
        high *= 2

    while low < high:
        mid = (low + high) // 2
        if compute_two_proportion_power(baseline_rate, relative_mde, mid, allocation_ratio, alpha) >= target_power:
            high = mid
        else:
            low = mid + 1
    return int(low)


def run_power_analysis(
    baseline_rate: float,
    relative_mde: float,
    alpha: float = 0.05,
    target_power: float = 0.80,
    allocation_ratio: float = 1.0,
    daily_traffic: int = 2000,
) -> PowerAnalysisResult:
    if not (0.0 < target_power < 1.0):
        raise ValueError("target_power must be between 0 and 1")
    if daily_traffic < 1:
        raise ValueError("daily_traffic must be at least 1")

    required_n_control = _solve_required_n_control(
        baseline_rate=baseline_rate,
        relative_mde=relative_mde,
        alpha=alpha,
        target_power=target_power,
        allocation_ratio=allocation_ratio,
    )
    required_n_treatment = int(np.ceil(required_n_control * allocation_ratio))
    total_required_n = required_n_control + required_n_treatment
    days_to_run = float(total_required_n / daily_traffic)

    min_total_n = max(20, int(0.05 * total_required_n))
    max_total_n = max(int(2.2 * total_required_n), total_required_n + 500)
    sample_sizes = np.unique(np.linspace(min_total_n, max_total_n, 100, dtype=int))

    mde_multipliers = {
        "0.5x MDE": 0.5 * relative_mde,
        "1x MDE": 1.0 * relative_mde,
        "1.5x MDE": 1.5 * relative_mde,
    }
    power_curves: dict[str, np.ndarray] = {}
    for label, mde_val in mde_multipliers.items():
        effective_mde = mde_val
        if baseline_rate * (1.0 + effective_mde) >= 1.0:
            effective_mde = (0.9999 / baseline_rate) - 1.0
        curves = [
            compute_two_proportion_power(
                baseline_rate=baseline_rate,
                relative_mde=effective_mde,
                n_control=float(total_n) / (1.0 + allocation_ratio),
                allocation_ratio=allocation_ratio,
                alpha=alpha,
            )
            for total_n in sample_sizes
        ]
        power_curves[label] = np.asarray(curves, dtype=float)

    return PowerAnalysisResult(
        required_n_control=required_n_control,
        required_n_treatment=required_n_treatment,
        total_required_n=total_required_n,
        days_to_run=days_to_run,
        sample_sizes=sample_sizes,
        power_curves=power_curves,
    )
