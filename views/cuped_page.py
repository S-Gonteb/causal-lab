import numpy as np
import plotly.graph_objects as go
import streamlit as st

from causal_lab.cuped import CupedResult, simulate_cuped_experiment

st.title("Causal Lab — CUPED Variance Reduction")
st.caption(
    "Controlled-experiment Using Pre-Experiment Data (CUPED) simulator showing how "
    "pre-experiment covariates tighten confidence intervals and multiply effective sample size."
)

with st.sidebar:
    st.header("Experiment Parameters")
    n_per_arm = st.slider(
        "Sample Size per Arm (N)",
        min_value=200,
        max_value=10000,
        value=2000,
        step=200,
    )
    rho = st.slider(
        "Pre/Post Correlation (ρ)",
        min_value=0.0,
        max_value=0.95,
        value=0.70,
        step=0.05,
        format="%.2f",
    )
    true_lift = st.slider(
        "True Treatment Lift",
        min_value=0.0,
        max_value=5.0,
        value=1.5,
        step=0.1,
        format="%.1f",
    )
    std = st.slider(
        "Outcome Std. Dev. (σ)",
        min_value=5.0,
        max_value=50.0,
        value=25.0,
        step=5.0,
        format="%.0f",
    )
    alpha = st.slider(
        "Significance Level (α)",
        min_value=0.01,
        max_value=0.10,
        value=0.05,
        step=0.01,
        format="%.2f",
    )
    seed = int(
        st.number_input(
            "Simulation Seed",
            min_value=1,
            max_value=9999,
            value=42,
            step=1,
        )
    )


@st.cache_data
def run_cached_cuped(
    n_per_arm: int,
    rho: float,
    true_lift: float,
    std: float,
    alpha: float,
    seed: int,
) -> CupedResult:
    return simulate_cuped_experiment(
        n_per_arm=n_per_arm,
        rho=rho,
        true_lift=true_lift,
        baseline_mean=100.0,
        std=std,
        alpha=alpha,
        seed=seed,
    )


result = run_cached_cuped(
    n_per_arm=n_per_arm,
    rho=rho,
    true_lift=true_lift,
    std=std,
    alpha=alpha,
    seed=seed,
)

col1, col2, col3 = st.columns(3)
col1.metric(
    label="Empirical Variance Reduction",
    value=f"{result.empirical_var_reduction:.1%}",
    delta=f"Theoretical (ρ²): {result.theoretical_var_reduction:.1%}",
    delta_color="off",
    border=True,
)
col2.metric(
    label="Effective Sample Multiplier",
    value=f"{result.effective_sample_multiplier:.2f}x",
    delta=f"≈ {int(round(n_per_arm * result.effective_sample_multiplier)):,} users/arm",
    delta_color="off",
    border=True,
)
col3.metric(
    label="CUPED p-value",
    value=f"{result.cuped_p_value:.4f}",
    delta=f"Standard A/B: {result.raw_p_value:.4f}",
    delta_color="off",
    border=True,
)

legend_cfg = dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0)
margin_cfg = dict(t=75, b=40, l=40, r=20)

chart_left, chart_right = st.columns(2)

with chart_left:
    raw_half = 0.5 * (result.raw_ci[1] - result.raw_ci[0])
    cuped_half = 0.5 * (result.cuped_ci[1] - result.cuped_ci[0])
    ci_pct = int(round((1.0 - alpha) * 100))

    fig_ci = go.Figure()
    fig_ci.add_trace(
        go.Scatter(
            x=["Standard A/B", "CUPED"],
            y=[result.raw_ate, result.cuped_ate],
            error_y=dict(type="data", array=[raw_half, cuped_half], visible=True, thickness=2.5, width=10),
            mode="markers",
            name=f"{ci_pct}% CI",
            marker=dict(color=["#ef4444", "#2563eb"], size=12),
        )
    )
    fig_ci.add_hline(
        y=true_lift,
        line_dash="dash",
        line_color="#10b981",
        annotation_text=f"True Lift = {true_lift:.2f}",
        annotation_position="top right",
    )
    fig_ci.add_hline(
        y=0.0,
        line_dash="dot",
        line_color="#6b7280",
        annotation_text="Zero Effect (0.0)",
        annotation_position="bottom right",
    )
    fig_ci.update_layout(
        title=f"Estimated Lift & {ci_pct}% Confidence Intervals",
        xaxis_title="Estimator",
        yaxis_title="Estimated Treatment Effect (ATE)",
        legend=legend_cfg,
        margin=margin_cfg,
    )
    st.plotly_chart(fig_ci, width="stretch")

with chart_right:
    rho_grid = np.linspace(0.0, 0.95, 100)
    var_red_curve = rho_grid ** 2

    fig_var = go.Figure()
    fig_var.add_trace(
        go.Scatter(
            x=rho_grid,
            y=var_red_curve,
            mode="lines",
            name="Theoretical ρ²",
            line=dict(color="#2563eb", width=3),
        )
    )
    fig_var.add_trace(
        go.Scatter(
            x=[rho],
            y=[result.empirical_var_reduction],
            mode="markers",
            name="Current Experiment",
            marker=dict(color="#ef4444", size=11, line=dict(color="white", width=1.5)),
        )
    )
    fig_var.update_layout(
        title="Variance Reduction vs. Pre/Post Correlation (ρ)",
        xaxis_title="Pre/Post Correlation (ρ)",
        yaxis_title="Variance Reduction",
        yaxis_tickformat=".0%",
        yaxis_range=[-0.03, 1.0],
        legend=legend_cfg,
        margin=margin_cfg,
    )
    st.plotly_chart(fig_var, width="stretch")

st.info(
    f"**Takeaway:** With pre/post correlation **ρ = {rho:.2f}**, CUPED reduces outcome variance by "
    f"**{result.empirical_var_reduction:.1%}** (theoretical **ρ² = {result.theoretical_var_reduction:.1%}**), "
    f"which is equivalent to multiplying your sample size by **{result.effective_sample_multiplier:.2f}x** "
    f"for free. Standard A/B estimates **{result.raw_ate:.2f}** (p = {result.raw_p_value:.4f}), while CUPED "
    f"tightens the interval around **{result.cuped_ate:.2f}** (p = {result.cuped_p_value:.4f})."
)
