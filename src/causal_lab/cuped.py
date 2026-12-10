from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t


@dataclass(frozen=True)
class CupedResult:
    raw_ate: float
    raw_se: float
    raw_ci: tuple[float, float]
    raw_p_value: float
    cuped_ate: float
    cuped_se: float
    cuped_ci: tuple[float, float]
    cuped_p_value: float
    theta: float
    empirical_var_reduction: float
    theoretical_var_reduction: float
    effective_sample_multiplier: float
    y_raw: np.ndarray
    y_cuped: np.ndarray
    treatment: np.ndarray


def _welch_two_sample(
    y_treat: np.ndarray,
    y_ctrl: np.ndarray,
    alpha: float,
) -> tuple[float, float, tuple[float, float], float]:
    n1 = len(y_treat)
    n0 = len(y_ctrl)
    if n1 < 2 or n0 < 2:
        raise ValueError("each arm must contain at least 2 observations")

    ate = float(np.mean(y_treat) - np.mean(y_ctrl))
    v1 = float(np.var(y_treat, ddof=1))
    v0 = float(np.var(y_ctrl, ddof=1))
    se_sq = v1 / n1 + v0 / n0
    se = float(np.sqrt(se_sq))

    if se == 0.0:
        return ate, 0.0, (ate, ate), (1.0 if ate == 0.0 else 0.0)

    df_num = se_sq ** 2
    df_den = ((v1 / n1) ** 2) / (n1 - 1) + ((v0 / n0) ** 2) / (n0 - 1)
    df = float(df_num / df_den)

    t_stat = ate / se
    p_value = float(2.0 * student_t.sf(abs(t_stat), df=df))
    t_crit = float(student_t.isf(alpha / 2.0, df=df))
    ci = (ate - t_crit * se, ate + t_crit * se)
    return ate, se, ci, p_value


def run_cuped(
    y: np.ndarray,
    x: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
) -> CupedResult:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")

    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)

    if not (y_arr.shape == x_arr.shape == t_arr.shape):
        raise ValueError("y, x, and treatment must have identical shapes")
    if y_arr.ndim != 1:
        raise ValueError("y, x, and treatment must be 1D arrays")

    treat_mask = t_arr == 1
    ctrl_mask = t_arr == 0
    if not np.all(treat_mask | ctrl_mask):
        raise ValueError("treatment must contain only 0 and 1")

    x_var = float(np.var(x_arr, ddof=1))
    if x_var == 0.0:
        theta = 0.0
    else:
        cov_yx = float(np.cov(y_arr, x_arr, ddof=1)[0, 1])
        theta = cov_yx / x_var

    y_cuped = y_arr - theta * (x_arr - float(np.mean(x_arr)))

    raw_ate, raw_se, raw_ci, raw_p_value = _welch_two_sample(
        y_arr[treat_mask], y_arr[ctrl_mask], alpha=alpha
    )
    cuped_ate, cuped_se, cuped_ci, cuped_p_value = _welch_two_sample(
        y_cuped[treat_mask], y_cuped[ctrl_mask], alpha=alpha
    )

    if raw_se > 0.0:
        empirical_var_reduction = float(1.0 - (cuped_se / raw_se) ** 2)
    else:
        empirical_var_reduction = 0.0

    y_centered = y_arr.copy()
    y_centered[treat_mask] -= float(np.mean(y_arr[treat_mask]))
    y_centered[ctrl_mask] -= float(np.mean(y_arr[ctrl_mask]))
    if np.std(y_centered) > 0.0 and np.std(x_arr) > 0.0:
        within_corr = float(np.corrcoef(y_centered, x_arr)[0, 1])
        theoretical_var_reduction = float(within_corr ** 2)
    else:
        theoretical_var_reduction = 0.0

    denom = 1.0 - empirical_var_reduction
    effective_sample_multiplier = float(1.0 / denom) if denom > 1e-12 else float("inf")

    return CupedResult(
        raw_ate=raw_ate,
        raw_se=raw_se,
        raw_ci=raw_ci,
        raw_p_value=raw_p_value,
        cuped_ate=cuped_ate,
        cuped_se=cuped_se,
        cuped_ci=cuped_ci,
        cuped_p_value=cuped_p_value,
        theta=float(theta),
        empirical_var_reduction=empirical_var_reduction,
        theoretical_var_reduction=theoretical_var_reduction,
        effective_sample_multiplier=effective_sample_multiplier,
        y_raw=y_arr,
        y_cuped=y_cuped,
        treatment=t_arr,
    )


def simulate_cuped_experiment(
    n_per_arm: int = 2000,
    rho: float = 0.7,
    true_lift: float = 1.5,
    baseline_mean: float = 100.0,
    std: float = 25.0,
    alpha: float = 0.05,
    seed: int = 42,
) -> CupedResult:
    if n_per_arm < 2:
        raise ValueError("n_per_arm must be at least 2")
    if not (-1.0 < rho < 1.0):
        raise ValueError("rho must be strictly between -1 and 1")
    if std <= 0.0:
        raise ValueError("std must be positive")

    rng = np.random.default_rng(seed)
    n_total = 2 * n_per_arm
    treatment = np.concatenate([np.zeros(n_per_arm, dtype=int), np.ones(n_per_arm, dtype=int)])

    x = rng.normal(loc=baseline_mean, scale=std, size=n_total)
    eps = rng.normal(loc=0.0, scale=std, size=n_total)
    y = (
        baseline_mean
        + rho * (x - baseline_mean)
        + np.sqrt(1.0 - rho ** 2) * eps
        + treatment * true_lift
    )

    result = run_cuped(y=y, x=x, treatment=treatment, alpha=alpha)
    return CupedResult(
        raw_ate=result.raw_ate,
        raw_se=result.raw_se,
        raw_ci=result.raw_ci,
        raw_p_value=result.raw_p_value,
        cuped_ate=result.cuped_ate,
        cuped_se=result.cuped_se,
        cuped_ci=result.cuped_ci,
        cuped_p_value=result.cuped_p_value,
        theta=result.theta,
        empirical_var_reduction=result.empirical_var_reduction,
        theoretical_var_reduction=float(rho ** 2),
        effective_sample_multiplier=result.effective_sample_multiplier,
        y_raw=result.y_raw,
        y_cuped=result.y_cuped,
        treatment=result.treatment,
    )
