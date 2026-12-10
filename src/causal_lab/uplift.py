from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from causal_lab.data import generate_synthetic_uplift_data, load_hillstrom

HILLSTROM_FEATURE_COLS = [
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
]
HILLSTROM_SEGMENT_COLS = ["channel", "zip_code", "newbie", "history_segment"]
HILLSTROM_ARMS = ("Mens E-Mail", "Womens E-Mail", "Any E-Mail")
HILLSTROM_OUTCOMES = ("visit", "conversion")

SYNTHETIC_FEATURE_COLS = ["recency", "history", "engagement", "tenure"]
SYNTHETIC_SEGMENT_COLS = ["segment_persona"]
VALID_LEARNERS = ("x_learner", "t_learner")


@dataclass(frozen=True)
class UpliftResult:
    overall_ate: float
    t_learner_qini_coef: float
    x_learner_qini_coef: float
    response_model_qini_coef: float
    qini_curves: pd.DataFrame
    decile_uplift: pd.DataFrame
    segment_cate: dict[str, pd.DataFrame]
    test_size: int
    positive_rate: float
    model_used: str


def compute_qini_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
    scores: np.ndarray,
    n_points: int = 50,
) -> tuple[np.ndarray, np.ndarray, float]:
    y_arr = np.asarray(y_true, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    s_arr = np.asarray(scores, dtype=float)

    n = len(y_arr)
    if n == 0:
        raise ValueError("y_true must not be empty")
    if not (y_arr.shape == t_arr.shape == s_arr.shape):
        raise ValueError("y_true, treatment, and scores must have identical shapes")
    if n_points < 2:
        raise ValueError("n_points must be at least 2")

    order = np.argsort(-s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    t_sorted = t_arr[order]

    cum_n_treated = np.cumsum(t_sorted)
    cum_n_control = np.cumsum(1 - t_sorted)
    cum_y_treated = np.cumsum(y_sorted * t_sorted)
    cum_y_control = np.cumsum(y_sorted * (1 - t_sorted))

    safe_control = np.maximum(cum_n_control, 1)
    incremental_gains = np.where(
        cum_n_control > 0,
        cum_y_treated - cum_y_control * (cum_n_treated / safe_control),
        0.0,
    )

    full_fractions = np.arange(0, n + 1, dtype=float) / float(n)
    full_gains = np.concatenate(([0.0], incremental_gains))

    total_gain = float(full_gains[-1])
    area_model = float(np.trapezoid(full_gains, full_fractions))
    area_random = 0.5 * total_gain
    qini_coef = float((area_model - area_random) / float(n))

    grid_fractions = np.linspace(0.0, 1.0, n_points)
    grid_indices = np.rint(grid_fractions * n).astype(int)
    grid_gains = full_gains[grid_indices]

    return grid_fractions, grid_gains, qini_coef


def _encode_features(
    x_train_df: pd.DataFrame,
    x_test_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    cat_cols = list(x_train_df.select_dtypes(exclude=["number", "bool"]).columns)
    num_cols = [col for col in x_train_df.columns if col not in cat_cols]

    if not cat_cols:
        return (
            np.asarray(
                x_train_df[num_cols].to_numpy(dtype=np.float64, na_value=np.nan),
                dtype=np.float64,
            ),
            np.asarray(
                x_test_df[num_cols].to_numpy(dtype=np.float64, na_value=np.nan),
                dtype=np.float64,
            ),
        )

    x_train_clean = x_train_df.copy()
    x_test_clean = x_test_df.copy()
    for col in num_cols:
        x_train_clean[col] = x_train_clean[col].to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        x_test_clean[col] = x_test_clean[col].to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    for col in cat_cols:
        x_train_clean[col] = (
            x_train_clean[col].astype(object).where(x_train_clean[col].notna(), None)
        )
        x_test_clean[col] = (
            x_test_clean[col].astype(object).where(x_test_clean[col].notna(), None)
        )

    transformers: list[tuple[str, object, list[str]]] = []
    if num_cols:
        transformers.append(("num", "passthrough", num_cols))
    transformers.append(
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=float,
            ),
            cat_cols,
        )
    )

    transformer = ColumnTransformer(transformers=transformers)
    x_train_encoded = np.asarray(
        transformer.fit_transform(x_train_clean), dtype=np.float64
    )
    x_test_encoded = np.asarray(
        transformer.transform(x_test_clean), dtype=np.float64
    )
    return x_train_encoded, x_test_encoded


def _stratified_split_indices(
    y: np.ndarray,
    treatment: np.ndarray,
    test_size: float = 0.30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    indices = np.arange(n)
    joint_strata = treatment * 2 + y
    _, counts = np.unique(joint_strata, return_counts=True)
    stratify_labels = joint_strata if np.all(counts >= 2) else treatment
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_labels,
    )
    return np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)


def fit_predict_uplift_models(
    x_train: np.ndarray,
    t_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_train_matrix = np.asarray(x_train, dtype=np.float64)
    x_test_matrix = np.asarray(x_test, dtype=np.float64)

    treat_mask = t_train == 1
    ctrl_mask = t_train == 0

    x_train_t = x_train_matrix[treat_mask]
    y_train_t = y_train[treat_mask]
    x_train_c = x_train_matrix[ctrl_mask]
    y_train_c = y_train[ctrl_mask]

    common_params = dict(
        max_depth=2,
        max_iter=50,
        min_samples_leaf=200,
        l2_regularization=10.0,
        learning_rate=0.05,
        random_state=seed,
    )

    mu1_model = HistGradientBoostingClassifier(**common_params)
    mu0_model = HistGradientBoostingClassifier(**common_params)
    mu1_model.fit(x_train_t, y_train_t)
    mu0_model.fit(x_train_c, y_train_c)

    mu1_test = mu1_model.predict_proba(x_test_matrix)[:, 1]
    mu0_test = mu0_model.predict_proba(x_test_matrix)[:, 1]
    t_learner_scores = mu1_test - mu0_test

    imputed_d1 = y_train_t - mu0_model.predict_proba(x_train_t)[:, 1]
    imputed_d0 = mu1_model.predict_proba(x_train_c)[:, 1] - y_train_c

    tau1_model = HistGradientBoostingRegressor(**common_params)
    tau0_model = HistGradientBoostingRegressor(**common_params)
    tau1_model.fit(x_train_t, imputed_d1)
    tau0_model.fit(x_train_c, imputed_d0)

    propensity_g = float(np.mean(t_train))
    x_learner_scores = (
        propensity_g * tau0_model.predict(x_test_matrix)
        + (1.0 - propensity_g) * tau1_model.predict(x_test_matrix)
    )

    response_model = HistGradientBoostingClassifier(**common_params)
    response_model.fit(x_train_matrix, y_train)
    response_scores = response_model.predict_proba(x_test_matrix)[:, 1]

    return t_learner_scores, x_learner_scores, response_scores


def _compute_decile_uplift(
    y_test: np.ndarray,
    t_test: np.ndarray,
    scores: np.ndarray,
) -> pd.DataFrame:
    order = np.argsort(-scores, kind="mergesort")
    decile_chunks = np.array_split(order, 10)

    rows = []
    for decile_idx, chunk in enumerate(decile_chunks, start=1):
        y_chunk = y_test[chunk]
        t_chunk = t_test[chunk]
        s_chunk = scores[chunk]

        treated_mask = t_chunk == 1
        control_mask = t_chunk == 0
        n_treated = int(np.sum(treated_mask))
        n_control = int(np.sum(control_mask))

        if n_treated > 0 and n_control > 0:
            observed_uplift = float(
                np.mean(y_chunk[treated_mask]) - np.mean(y_chunk[control_mask])
            )
        else:
            observed_uplift = 0.0

        rows.append(
            {
                "decile": decile_idx,
                "mean_pred_uplift": float(np.mean(s_chunk)),
                "observed_uplift": observed_uplift,
                "n_treated": n_treated,
                "n_control": n_control,
            }
        )

    return pd.DataFrame(rows)


def _format_segment_series(series: pd.Series, col_name: str) -> pd.Series:
    if col_name == "newbie":
        return series.map({0: "Returning (0)", 1: "New Customer (1)"}).fillna(series.astype(str))
    return series.astype(str)


def _compute_segment_cate(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    t_test: np.ndarray,
    scores: np.ndarray,
    segment_cols: list[str],
) -> dict[str, pd.DataFrame]:
    segment_results: dict[str, pd.DataFrame] = {}

    for col in segment_cols:
        labels = _format_segment_series(df_test[col], col).to_numpy()
        unique_labels = pd.unique(labels)
        rows = []
        for seg_label in unique_labels:
            mask = labels == seg_label
            y_seg = y_test[mask]
            t_seg = t_test[mask]
            s_seg = scores[mask]

            treated_mask = t_seg == 1
            control_mask = t_seg == 0
            if np.any(treated_mask) and np.any(control_mask):
                observed_ate = float(
                    np.mean(y_seg[treated_mask]) - np.mean(y_seg[control_mask])
                )
            else:
                observed_ate = 0.0

            rows.append(
                {
                    "segment": str(seg_label),
                    "mean_pred_cate": float(np.mean(s_seg)),
                    "observed_ate": observed_ate,
                    "count": int(np.sum(mask)),
                }
            )

        seg_df = pd.DataFrame(rows).sort_values(
            by="mean_pred_cate", ascending=False
        ).reset_index(drop=True)
        segment_results[col] = seg_df

    return segment_results


def evaluate_uplift_dataframe(
    df: pd.DataFrame,
    feature_cols: list[str],
    treatment_col: str,
    outcome_col: str,
    segment_cols: list[str],
    learner: str = "x_learner",
    seed: int = 42,
) -> tuple[UpliftResult, np.ndarray, np.ndarray, np.ndarray]:
    if learner not in VALID_LEARNERS:
        raise ValueError(f"learner must be one of {VALID_LEARNERS}")

    y_all = df[outcome_col].to_numpy(dtype=int)
    t_all = df[treatment_col].to_numpy(dtype=int)

    train_idx, test_idx = _stratified_split_indices(
        y=y_all,
        treatment=t_all,
        test_size=0.30,
        seed=seed,
    )

    x_train_df = df.iloc[train_idx][feature_cols]
    x_test_df = df.iloc[test_idx][feature_cols]
    x_train_enc, x_test_enc = _encode_features(x_train_df, x_test_df)

    t_train = t_all[train_idx]
    y_train = y_all[train_idx]
    t_test = t_all[test_idx]
    y_test = y_all[test_idx]

    t_scores, x_scores, resp_scores = fit_predict_uplift_models(
        x_train=x_train_enc,
        t_train=t_train,
        y_train=y_train,
        x_test=x_test_enc,
        seed=seed,
    )

    fractions, t_gains, t_qini = compute_qini_curve(
        y_true=y_test, treatment=t_test, scores=t_scores, n_points=50
    )
    _, x_gains, x_qini = compute_qini_curve(
        y_true=y_test, treatment=t_test, scores=x_scores, n_points=50
    )
    _, resp_gains, resp_qini = compute_qini_curve(
        y_true=y_test, treatment=t_test, scores=resp_scores, n_points=50
    )

    total_gain = float(x_gains[-1])
    random_gains = fractions * total_gain

    qini_curves = pd.DataFrame(
        {
            "fraction_targeted": fractions,
            "t_learner": t_gains,
            "x_learner": x_gains,
            "response_model": resp_gains,
            "random": random_gains,
        }
    )

    primary_scores = x_scores if learner == "x_learner" else t_scores
    decile_uplift = _compute_decile_uplift(
        y_test=y_test,
        t_test=t_test,
        scores=primary_scores,
    )
    segment_cate = _compute_segment_cate(
        df_test=df.iloc[test_idx],
        y_test=y_test,
        t_test=t_test,
        scores=primary_scores,
        segment_cols=segment_cols,
    )

    overall_ate = float(
        np.mean(y_test[t_test == 1]) - np.mean(y_test[t_test == 0])
    )
    positive_rate = float(np.mean(y_test))

    result = UpliftResult(
        overall_ate=overall_ate,
        t_learner_qini_coef=t_qini,
        x_learner_qini_coef=x_qini,
        response_model_qini_coef=resp_qini,
        qini_curves=qini_curves,
        decile_uplift=decile_uplift,
        segment_cate=segment_cate,
        test_size=int(len(y_test)),
        positive_rate=positive_rate,
        model_used=learner,
    )
    return result, test_idx, t_scores, x_scores


def run_uplift_analysis(
    dataset_name: str = "hillstrom",
    treatment_arm: str = "Mens E-Mail",
    outcome_col: str = "visit",
    learner: str = "x_learner",
    seed: int = 42,
) -> UpliftResult:
    if learner not in VALID_LEARNERS:
        raise ValueError(f"learner must be one of {VALID_LEARNERS}")

    if dataset_name == "hillstrom":
        if treatment_arm not in HILLSTROM_ARMS:
            raise ValueError(f"treatment_arm must be one of {HILLSTROM_ARMS}")
        if outcome_col not in HILLSTROM_OUTCOMES:
            raise ValueError(f"outcome_col must be one of {HILLSTROM_OUTCOMES}")

        raw_df = load_hillstrom()
        if treatment_arm == "Any E-Mail":
            working_df = raw_df.copy()
            working_df["treatment"] = (working_df["segment"] != "No E-Mail").astype(int)
        else:
            working_df = raw_df[
                raw_df["segment"].isin([treatment_arm, "No E-Mail"])
            ].copy()
            working_df["treatment"] = (
                working_df["segment"] == treatment_arm
            ).astype(int)

        working_df = working_df.reset_index(drop=True)
        result, _, _, _ = evaluate_uplift_dataframe(
            df=working_df,
            feature_cols=HILLSTROM_FEATURE_COLS,
            treatment_col="treatment",
            outcome_col=outcome_col,
            segment_cols=HILLSTROM_SEGMENT_COLS,
            learner=learner,
            seed=seed,
        )
        return result

    if dataset_name == "synthetic":
        synth_df, _ = generate_synthetic_uplift_data(n=12000, seed=seed)
        result, _, _, _ = evaluate_uplift_dataframe(
            df=synth_df,
            feature_cols=SYNTHETIC_FEATURE_COLS,
            treatment_col="treatment",
            outcome_col="outcome",
            segment_cols=SYNTHETIC_SEGMENT_COLS,
            learner=learner,
            seed=seed,
        )
        return result

    raise ValueError("dataset_name must be 'hillstrom' or 'synthetic'")
