"""Streamlit UI for Causal Lab — Module 1: Peeking Bias Simulator."""

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causal_lab.peeking import PeekingSimulationResult, simulate_peeking

st.set_page_config(page_title="Causal Lab — Peeking Simulator", layout="wide")
st.title("Causal Lab — Peeking Simulator")
st.caption(
    "Monte Carlo A/A experiment simulator showing how repeated peeking inflates "
    "false positives—and how Lan-DeMets O'Brien-Fleming alpha spending fixes it."
)

with st.sidebar:
    st.header("Simulation Parameters")
    n_peeks = st.slider("Number of Peeks", min_value=1, max_value=20, value=10)
    alpha = st.slider(
        "Target Significance Level (α)",
        min_value=0.01,
        max_value=0.10,
        value=0.05,
        step=0.01,
        format="%.2f",
    )
    n_simulations = st.slider(
        "Simulated A/A Tests",
        min_value=500,
        max_value=5000,
        value=3000,
        step=250,
    )
    sample_size_per_arm = st.slider(
        "Sample Size per Arm (N)",
        min_value=500,
        max_value=10000,
        value=2000,
        step=500,
    )


@st.cache_data
def run_cached_simulation(
    n_simulations: int,
    n_peeks: int,
    sample_size_per_arm: int,
    alpha: float,
) -> PeekingSimulationResult:
    """Cache simulation results for identical sidebar inputs."""
    return simulate_peeking(
        n_simulations=n_simulations,
        n_peeks=n_peeks,
        sample_size_per_arm=sample_size_per_arm,
        alpha=alpha,
        seed=42,
    )


result = run_cached_simulation(
    n_simulations=n_simulations,
    n_peeks=n_peeks,
    sample_size_per_arm=sample_size_per_arm,
    alpha=alpha,
)

col1, col2, col3 = st.columns(3)
col1.metric(
    label="Fixed Horizon FPR",
    value=f"{result.fixed_fpr:.1%}",
    delta=f"{result.fixed_fpr - alpha:+.1%} vs. α",
    delta_color="off",
    border=True,
)
col2.metric(
    label="Naive Peeking FPR",
    value=f"{result.naive_peeking_fpr:.1%}",
    delta=f"{result.naive_peeking_fpr - alpha:+.1%} vs. α",
    delta_color="inverse",
    border=True,
)
col3.metric(
    label="Sequential Fix FPR (O'Brien-Fleming)",
    value=f"{result.sequential_fpr:.1%}",
    delta=f"{result.sequential_fpr - alpha:+.1%} vs. α",
    delta_color="inverse",
    border=True,
)

xaxis_cfg = (
    dict(title="Peek Number", dtick=1)
    if n_peeks <= 10
    else dict(title="Peek Number", tickformat="d")
)
legend_cfg = dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0)
margin_cfg = dict(t=75, b=40, l=40, r=20)

chart_left, chart_right = st.columns(2)

with chart_left:
    fig_fpr = go.Figure()
    fig_fpr.add_trace(
        go.Scatter(
            x=result.peek_indices,
            y=result.naive_cumulative_fpr,
            mode="lines+markers",
            name="Naive Peeking",
            line=dict(color="#ef4444", width=3),
        )
    )
    fig_fpr.add_trace(
        go.Scatter(
            x=result.peek_indices,
            y=result.sequential_cumulative_fpr,
            mode="lines+markers",
            name="O'Brien-Fleming Fix",
            line=dict(color="#2563eb", width=3),
        )
    )
    fig_fpr.add_hline(
        y=alpha,
        line_dash="dash",
        line_color="#6b7280",
        annotation_text=f"Target α = {alpha:.2f}",
        annotation_position="bottom right",
    )
    fig_fpr.update_layout(
        title="Cumulative False Positive Rate by Peek",
        xaxis=xaxis_cfg,
        yaxis_title="Cumulative False Positive Rate",
        yaxis_tickformat=".1%",
        legend=legend_cfg,
        margin=margin_cfg,
    )
    st.plotly_chart(fig_fpr, width="stretch")

with chart_right:
    fig_paths = go.Figure()
    false_alarm_shown = False
    clean_shown = False
    for path in result.sample_p_paths:
        crossed = bool((path < alpha).any())
        if crossed:
            name = "Crossed α (False Alarm)"
            showlegend = not false_alarm_shown
            false_alarm_shown = True
            line_style = dict(color="rgba(239, 68, 68, 0.85)", width=2.2)
        else:
            name = "Stayed Above α"
            showlegend = not clean_shown
            clean_shown = True
            line_style = dict(color="rgba(148, 163, 184, 0.55)", width=1.4)

        fig_paths.add_trace(
            go.Scatter(
                x=result.peek_indices,
                y=path,
                mode="lines+markers",
                name=name,
                showlegend=showlegend,
                line=line_style,
                marker=dict(size=5),
            )
        )

    fig_paths.add_hline(
        y=alpha,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"α = {alpha:.2f}",
        annotation_position="top right",
    )
    fig_paths.update_layout(
        title="15 Simulated A/A Test p-value Paths",
        xaxis=xaxis_cfg,
        yaxis_title="Two-Sided p-value",
        yaxis_range=[0, 1.02],
        legend=legend_cfg,
        margin=margin_cfg,
    )
    st.plotly_chart(fig_paths, width="stretch")

st.info(
    f"**Takeaway:** Even when there is **zero true difference** between A and B, "
    f"checking results **{n_peeks} time(s)** at the same fixed threshold (α = {alpha:.2f}) "
    f"inflates your false-alarm rate from **{result.fixed_fpr:.1%}** to "
    f"**{result.naive_peeking_fpr:.1%}**. Each red path on the right is a false alarm "
    f"caused by random noise dipping below α mid-test. Using **O'Brien-Fleming alpha spending** "
    f"keeps early thresholds strict and preserves the overall false positive rate at "
    f"**{result.sequential_fpr:.1%}**."
)
