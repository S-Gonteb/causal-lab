import numpy as np
import plotly.graph_objects as go
import streamlit as st

from causal_lab.power import PowerAnalysisResult, run_power_analysis

st.title("Causal Lab — Power & Sample Size")
st.caption(
    "Two-proportion z-test sample size solver illustrating how statistical power scales "
    "with sample size and why tiny effects trigger a 1 / MDE² sample explosion."
)

with st.sidebar:
    st.header("Experiment Parameters")
    baseline_pct = st.slider(
        "Baseline Conversion Rate (%)",
        min_value=1.0,
        max_value=50.0,
        value=10.0,
        step=0.5,
        format="%.1f%%",
    )
    mde_pct = st.slider(
        "Relative MDE (%)",
        min_value=1.0,
        max_value=50.0,
        value=10.0,
        step=1.0,
        format="%.0f%%",
    )
    alpha = st.slider(
        "Significance Level (α)",
        min_value=0.01,
        max_value=0.10,
        value=0.05,
        step=0.01,
        format="%.2f",
    )
    target_power = st.slider(
        "Target Power (1 − β)",
        min_value=0.60,
        max_value=0.95,
        value=0.80,
        step=0.05,
        format="%.2f",
    )
    allocation_ratio = st.slider(
        "Treatment / Control Ratio",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.25,
        format="%.2f",
    )
    daily_traffic = st.slider(
        "Daily Eligible Traffic",
        min_value=500,
        max_value=20000,
        value=2000,
        step=500,
    )

baseline_rate = baseline_pct / 100.0
relative_mde = mde_pct / 100.0


@st.cache_data
def run_cached_power(
    baseline_rate: float,
    relative_mde: float,
    alpha: float,
    target_power: float,
    allocation_ratio: float,
    daily_traffic: int,
) -> PowerAnalysisResult:
    return run_power_analysis(
        baseline_rate=baseline_rate,
        relative_mde=relative_mde,
        alpha=alpha,
        target_power=target_power,
        allocation_ratio=allocation_ratio,
        daily_traffic=daily_traffic,
    )


@st.cache_data
def compute_mde_tradeoff_curve(
    baseline_rate: float,
    alpha: float,
    target_power: float,
    allocation_ratio: float,
    daily_traffic: int,
) -> tuple[np.ndarray, np.ndarray]:
    mde_grid = np.linspace(0.02, 0.40, 40)
    totals = np.array(
        [
            run_power_analysis(
                baseline_rate=baseline_rate,
                relative_mde=float(m),
                alpha=alpha,
                target_power=target_power,
                allocation_ratio=allocation_ratio,
                daily_traffic=daily_traffic,
            ).total_required_n
            for m in mde_grid
        ],
        dtype=int,
    )
    return mde_grid, totals


result = run_cached_power(
    baseline_rate=baseline_rate,
    relative_mde=relative_mde,
    alpha=alpha,
    target_power=target_power,
    allocation_ratio=allocation_ratio,
    daily_traffic=daily_traffic,
)
mde_grid, mde_totals = compute_mde_tradeoff_curve(
    baseline_rate=baseline_rate,
    alpha=alpha,
    target_power=target_power,
    allocation_ratio=allocation_ratio,
    daily_traffic=daily_traffic,
)

treatment_rate = baseline_rate * (1.0 + relative_mde)
col1, col2, col3 = st.columns(3)
col1.metric(
    label="Total Required Sample Size",
    value=f"{result.total_required_n:,}",
    delta=f"{result.required_n_control:,} ctrl / {result.required_n_treatment:,} treat",
    delta_color="off",
    border=True,
)
col2.metric(
    label="Estimated Runtime",
    value=f"{result.days_to_run:.1f} days",
    delta=f"at {daily_traffic:,} users/day",
    delta_color="off",
    border=True,
)
col3.metric(
    label="Target Treatment Rate",
    value=f"{treatment_rate:.2%}",
    delta=f"{relative_mde:+.0%} relative vs. {baseline_rate:.1%}",
    delta_color="off",
    border=True,
)

legend_cfg = dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0)
margin_cfg = dict(t=75, b=40, l=40, r=20)

chart_left, chart_right = st.columns(2)

with chart_left:
    fig_power = go.Figure()
    curve_styles = {
        "0.5x MDE": dict(color="#94a3b8", width=2.2),
        "1x MDE": dict(color="#2563eb", width=3.2),
        "1.5x MDE": dict(color="#10b981", width=2.2),
    }
    for label, curve in result.power_curves.items():
        fig_power.add_trace(
            go.Scatter(
                x=result.sample_sizes,
                y=curve,
                mode="lines",
                name=label,
                line=curve_styles[label],
            )
        )

    fig_power.add_hline(
        y=target_power,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Target Power = {target_power:.0%}",
        annotation_position="bottom right",
    )
    fig_power.add_vline(
        x=result.total_required_n,
        line_dash="dot",
        line_color="#1e293b",
        annotation_text=f"N = {result.total_required_n:,}",
        annotation_position="top left",
    )
    fig_power.update_layout(
        title="Statistical Power vs. Total Sample Size",
        xaxis_title="Total Sample Size (Control + Treatment)",
        yaxis_title="Statistical Power (1 − β)",
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1.03],
        legend=legend_cfg,
        margin=margin_cfg,
    )
    st.plotly_chart(fig_power, width="stretch")

with chart_right:
    fig_mde = go.Figure()
    fig_mde.add_trace(
        go.Scatter(
            x=mde_grid,
            y=mde_totals,
            mode="lines",
            name="1 / MDE² Curve",
            line=dict(color="#2563eb", width=3),
        )
    )
    fig_mde.add_trace(
        go.Scatter(
            x=[relative_mde],
            y=[result.total_required_n],
            mode="markers",
            name="Current MDE",
            marker=dict(color="#ef4444", size=11, line=dict(color="white", width=1.5)),
        )
    )
    fig_mde.update_layout(
        title="Required Sample Size vs. Relative MDE",
        xaxis_title="Relative Minimum Detectable Effect (MDE)",
        xaxis_tickformat=".0%",
        yaxis_title="Required Total Sample Size",
        legend=legend_cfg,
        margin=margin_cfg,
    )
    st.plotly_chart(fig_mde, width="stretch")

st.info(
    f"**Takeaway:** To detect a **{relative_mde:.0%} relative lift** from a **{baseline_rate:.1%}** "
    f"baseline conversion rate ({baseline_rate:.2%} → {treatment_rate:.2%}) with **{target_power:.0%} power** "
    f"at α = {alpha:.2f}, you need **{result.total_required_n:,} total users** "
    f"(**{result.days_to_run:.1f} days** at {daily_traffic:,} users/day). "
    f"Notice on the right that halving the MDE quadruples the required sample size (~1 / MDE²)."
)
