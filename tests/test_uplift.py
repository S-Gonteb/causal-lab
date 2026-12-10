import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_lab.data import generate_synthetic_uplift_data
from causal_lab.uplift import (
    SYNTHETIC_FEATURE_COLS,
    SYNTHETIC_SEGMENT_COLS,
    compute_qini_curve,
    evaluate_uplift_dataframe,
    run_uplift_analysis,
)


def test_uplift_learners_positive_qini_and_beat_response_baseline() -> None:
    result = run_uplift_analysis(
        dataset_name="synthetic",
        learner="x_learner",
        seed=42,
    )

    assert result.t_learner_qini_coef > 0.0
    assert result.x_learner_qini_coef > 0.0
    assert result.t_learner_qini_coef > result.response_model_qini_coef
    assert result.x_learner_qini_coef > result.response_model_qini_coef
    assert result.test_size == 3600
    assert 0.0 < result.positive_rate < 1.0
    assert result.model_used == "x_learner"
    assert list(result.qini_curves.columns) == [
        "fraction_targeted",
        "t_learner",
        "x_learner",
        "response_model",
        "random",
    ]
    assert np.isclose(result.qini_curves["fraction_targeted"].iloc[0], 0.0)
    assert np.isclose(result.qini_curves["fraction_targeted"].iloc[-1], 1.0)


def test_predicted_cate_correlates_with_true_cate_and_persona_signs() -> None:
    synth_df, true_cate = generate_synthetic_uplift_data(n=12000, seed=42)
    result, test_idx, t_scores, x_scores = evaluate_uplift_dataframe(
        df=synth_df,
        feature_cols=SYNTHETIC_FEATURE_COLS,
        treatment_col="treatment",
        outcome_col="outcome",
        segment_cols=SYNTHETIC_SEGMENT_COLS,
        learner="x_learner",
        seed=42,
    )

    held_out_true_cate = true_cate[test_idx]
    t_corr = float(np.corrcoef(t_scores, held_out_true_cate)[0, 1])
    x_corr = float(np.corrcoef(x_scores, held_out_true_cate)[0, 1])

    assert t_corr > 0.55
    assert x_corr > 0.55

    persona_df = result.segment_cate["segment_persona"].set_index("segment")
    assert persona_df.loc["Persuadables", "mean_pred_cate"] > 0.15
    assert persona_df.loc["Persuadables", "observed_ate"] > 0.15
    assert persona_df.loc["Sleeping Dogs", "mean_pred_cate"] < -0.05
    assert persona_df.loc["Sleeping Dogs", "observed_ate"] < -0.05


def test_decile_one_observed_uplift_exceeds_decile_ten() -> None:
    for learner_name in ("x_learner", "t_learner"):
        result = run_uplift_analysis(
            dataset_name="synthetic",
            learner=learner_name,
            seed=42,
        )
        deciles = result.decile_uplift.set_index("decile")
        assert list(result.decile_uplift["decile"]) == list(range(1, 11))
        assert deciles.loc[1, "observed_uplift"] > deciles.loc[10, "observed_uplift"]
        assert deciles.loc[1, "mean_pred_uplift"] > deciles.loc[10, "mean_pred_uplift"]


def test_compute_qini_curve_boundaries_and_random_vs_oracle() -> None:
    synth_df, true_cate = generate_synthetic_uplift_data(n=4000, seed=7)
    y = synth_df["outcome"].to_numpy(dtype=int)
    t = synth_df["treatment"].to_numpy(dtype=int)

    fractions, oracle_gains, oracle_qini = compute_qini_curve(
        y_true=y,
        treatment=t,
        scores=true_cate,
        n_points=50,
    )
    rng = np.random.default_rng(7)
    _, _, random_qini = compute_qini_curve(
        y_true=y,
        treatment=t,
        scores=rng.random(len(y)),
        n_points=50,
    )

    assert len(fractions) == 50
    assert len(oracle_gains) == 50
    assert fractions[0] == 0.0
    assert fractions[-1] == 1.0
    assert oracle_gains[0] == 0.0
    assert oracle_qini > 0.01
    assert oracle_qini > random_qini


def test_evaluate_uplift_dataframe_handles_pandas_string_dtype() -> None:
    synth_df, _ = generate_synthetic_uplift_data(n=2000, seed=42)
    rng = np.random.default_rng(42)
    df = synth_df.copy()
    df["history_segment"] = rng.choice(
        ["1) $0 - $100", "2) $100 - $200", "3) $200 - $350", "5) $500 - $750"],
        size=len(df),
    )
    df["zip_code"] = rng.choice(["Urban", "Suburban", "Rural"], size=len(df))
    df["channel"] = rng.choice(["Phone", "Web", "Multichannel"], size=len(df))

    string_cols = ["history_segment", "zip_code", "channel", "segment_persona"]
    for col in string_cols:
        df[col] = df[col].astype("string")

    feature_cols = [
        *SYNTHETIC_FEATURE_COLS,
        "history_segment",
        "zip_code",
        "channel",
    ]
    segment_cols = ["history_segment", "zip_code", "channel", "segment_persona"]

    result, test_idx, t_scores, x_scores = evaluate_uplift_dataframe(
        df=df,
        feature_cols=feature_cols,
        treatment_col="treatment",
        outcome_col="outcome",
        segment_cols=segment_cols,
        learner="x_learner",
        seed=42,
    )

    assert len(test_idx) == result.test_size
    assert t_scores.dtype == np.float64
    assert x_scores.dtype == np.float64
    assert np.all(np.isfinite(t_scores))
    assert np.all(np.isfinite(x_scores))
    assert "history_segment" in result.segment_cate
    assert "3) $200 - $350" in set(result.segment_cate["history_segment"]["segment"])
