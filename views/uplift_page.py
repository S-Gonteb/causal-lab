import numpy as np
import plotly.graph_objects as go
import streamlit as st

from causal_lab.uplift import UpliftResult, run_uplift_analysis

st.title("Causal Lab — Uplift Modeling & CATE")
st.caption(
    "Estimate Conditional Average Treatment Effects (CATE) with T-Learner and X-Learner "
    "to target Persuadables instead of wasting budget on Sure Things or triggering Sleeping Dogs."
)

DATASET_OPTIONS = {
    "Hillstrom Email Campaign (64k)": "hillstrom",
    "Synthetic Personas (Known Truth)": "synthetic",
}
LEARNER_OPTIONS = {
    "X-Learner": "x_learner",
    "T-Learner": "t_learner",
}
SEGMENT_LABELS = {
    "channel": "Channel",
    "zip_code": "Zip Code",
    "newbie": "Customer Tenure (Newbie)",
    "history_segment": "Historical Spend Segment",
    "segment_persona": "Customer Persona",
}

with st.sidebar:
    st.header("Uplift Parameters")
    dataset_label = st.selectbox(
        "Dataset",
        options=list(DATASET_OPTIONS.keys()),
    )
    dataset_name = DATASET_OPTIONS[dataset_label]

    if dataset_name == "hillstrom":
        treatment_arm = st.selectbox(
            "Campaign Arm",
            options=["Mens E-Mail", "Womens E-Mail", "Any E-Mail"],
        )
        outcome_col = st.selectbox(
            "Outcome",
            options=["visit", "conversion"],
        )
    else:
        treatment_arm = "Mens E-Mail"
        outcome_col = "visit"

    learner_label = st.selectbox(
        "Primary Learner",
        options=list(LEARNER_OPTIONS.keys()),
    )
    learner_key = LEARNER_OPTIONS[learner_label]

    top_k_pct = st.slider(
        "Target Top K% of Customers",
        min_value=10,
        max_value=100,
        value=30,
        step=5,
        format="%d%%",
    )


@st.cache_data(max_entries=32)
def run_cached_uplift(
    dataset_name: str,
    treatment_arm: str,
    outcome_col: str,
    learner: str,
    seed: int = 42,
) -> UpliftResult:
    return run_uplift_analysis(
        dataset_name=dataset_name,
        treatment_arm=treatment_arm,
        outcome_col=outcome_col,
        learner=learner,
        seed=seed,
    )


result = run_cached_uplift(
    dataset_name=dataset_name,
    treatment_arm=treatment_arm,
    outcome_col=outcome_col,
    learner=learner_key,
    seed=42,
)

budget_frac = top_k_pct / 100.0
fractions = result.qini_curves["fraction_targeted"].to_numpy(dtype=float)
uplift_gain_k = float(
    np.interp(budget_frac, fractions, result.qini_curves[learner_key].to_numpy(dtype=float))
)
response_gain_k = float(
    np.interp(budget_frac, fractions, result.qini_curves["response_model"].to_numpy(dtype=float))
)
random_gain_k = float(
    np.interp(budget_frac, fractions, result.qini_curves["random"].to_numpy(dtype=float))
)
delta_vs_response = uplift_gain_k - response_gain_k
delta_vs_random = uplift_gain_k - random_gain_k

ate_pp = result.overall_ate * 100.0
ate_display = f"{ate_pp:+.2f} pp" if abs(ate_pp) < 1.0 else f"{ate_pp:+.1f} pp"

best_qini_name = (
    "X-Learner" if result.x_learner_qini_coef >= result.t_learner_qini_coef else "T-Learner"
)
best_qini_value = max(result.x_learner_qini_coef, result.t_learner_qini_coef)

col1, col2, col3 = st.columns(3)
col1.metric(
    label="Held-Out Overall ATE",
    value=ate_display,
    delta=f"Base rate: {result.positive_rate:.1%} (n={result.test_size:,})",
    delta_color="off",
    border=True,
)
col2.metric(
    label=f"Incremental Conversions at Top {top_k_pct}%",
    value=f"{uplift_gain_k:+,.1f}",
    delta=f"{delta_vs_response:+,.1f} vs. Conv. Baseline",
    delta_color="normal",
    border=True,
)
col3.metric(
    label="Best Qini Coefficient",
    value=f"{best_qini_value:+.4f}",
    delta=(
        f"{best_qini_name} | T: {result.t_learner_qini_coef:+.4f}, "
        f"X: {result.x_learner_qini_coef:+.4f}, "
        f"Conv: {result.response_model_qini_coef:+.4f}"
    ),
    delta_color="off",
    border=True,
)

legend_cfg = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
margin_cfg = dict(t=95, b=45, l=50, r=20)

chart_left, chart_right = st.columns(2)

with chart_left:
    fig_qini = go.Figure()
    fig_qini.add_trace(
        go.Scatter(
            x=result.qini_curves["fraction_targeted"],
            y=result.qini_curves["x_learner"],
            mode="lines",
            name="X-Learner",
            line=dict(color="#2563eb", width=3),
        )
    )
    fig_qini.add_trace(
        go.Scatter(
            x=result.qini_curves["fraction_targeted"],
            y=result.qini_curves["t_learner"],
            mode="lines",
            name="T-Learner",
            line=dict(color="#10b981", width=2.5),
        )
    )
    fig_qini.add_trace(
        go.Scatter(
            x=result.qini_curves["fraction_targeted"],
            y=result.qini_curves["response_model"],
            mode="lines",
            name="Conversion Baseline (Sure Things Trap)",
            line=dict(color="#f59e0b", width=2.5),
        )
    )
    fig_qini.add_trace(
        go.Scatter(
            x=result.qini_curves["fraction_targeted"],
            y=result.qini_curves["random"],
            mode="lines",
            name="Random Targeting",
            line=dict(color="#6b7280", width=2, dash="dash"),
        )
    )
    fig_qini.add_vline(
        x=budget_frac,
        line_dash="dot",
        line_color="#1e293b",
        annotation_text=f"Top {top_k_pct}%",
        annotation_position="top right",
    )
    fig_qini.update_layout(
        title=dict(text="Qini Curve — Uplift vs. Conversion Targeting", y=0.97),
        xaxis_title="Fraction of Customers Targeted",
        xaxis_tickformat=".0%",
        yaxis_title="Cumulative Incremental Conversions",
        legend=legend_cfg,
        margin=margin_cfg,
    )
    st.plotly_chart(
        fig_qini,
        width="stretch",
        alt="Qini curve comparing X-Learner, T-Learner, Conversion Baseline, and Random Targeting",
    )

with chart_right:
    deciles = result.decile_uplift
    bar_colors = [
        "#2563eb" if val >= 0.0 else "#ef4444"
        for val in deciles["observed_uplift"]
    ]
    fig_decile = go.Figure()
    fig_decile.add_trace(
        go.Bar(
            x=deciles["decile"],
            y=deciles["observed_uplift"],
            marker_color=bar_colors,
            name="Observed Uplift",
            customdata=np.stack(
                [
                    deciles["mean_pred_uplift"] * 100.0,
                    deciles["n_treated"],
                    deciles["n_control"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "Decile %{x}<br>"
                "Observed Uplift: %{y:.2%}<br>"
                "Predicted Uplift: %{customdata[0]:+.2f} pp<br>"
                "Treated: %{customdata[1]:.0f} | Control: %{customdata[2]:.0f}"
                "<extra></extra>"
            ),
        )
    )
    fig_decile.add_hline(y=0.0, line_color="#6b7280", line_width=1)
    fig_decile.add_hline(
        y=result.overall_ate,
        line_dash="dash",
        line_color="#10b981",
        annotation_text=f"Overall ATE ({ate_display})",
        annotation_position="top right",
    )
    fig_decile.update_layout(
        title=dict(
            text="Held-Out Observed Uplift by Predicted Decile (1 = Highest, 10 = Lowest)",
            y=0.97,
        ),
        xaxis=dict(title="Predicted Uplift Decile", dtick=1),
        yaxis_title="Observed Uplift",
        yaxis_tickformat=".1%",
        showlegend=False,
        margin=margin_cfg,
    )
    st.plotly_chart(
        fig_decile,
        width="stretch",
        alt="Held-out observed uplift across predicted deciles 1 to 10",
    )

st.subheader("Heterogeneous Treatment Effects (CATE) by Segment")
available_segments = list(result.segment_cate.keys())
selected_segment = st.selectbox(
    "Segment Dimension",
    options=available_segments,
    format_func=lambda key: SEGMENT_LABELS.get(key, key),
)

seg_df = result.segment_cate[selected_segment].sort_values(
    by="observed_ate", ascending=True
)
fig_seg = go.Figure()
fig_seg.add_trace(
    go.Bar(
        y=seg_df["segment"],
        x=seg_df["observed_ate"],
        orientation="h",
        name="Observed ATE",
        marker_color="#2563eb",
        customdata=seg_df["count"],
        hovertemplate="%{y}<br>Observed ATE: %{x:.2%}<br>Test Users: %{customdata:,}<extra></extra>",
    )
)
fig_seg.add_trace(
    go.Bar(
        y=seg_df["segment"],
        x=seg_df["mean_pred_cate"],
        orientation="h",
        name=f"Predicted CATE ({learner_label})",
        marker_color="#10b981",
        customdata=seg_df["count"],
        hovertemplate="%{y}<br>Predicted CATE: %{x:.2%}<br>Test Users: %{customdata:,}<extra></extra>",
    )
)
fig_seg.add_vline(x=0.0, line_color="#6b7280", line_width=1)
fig_seg.update_layout(
    title=dict(
        text=f"Observed ATE vs. Predicted CATE by {SEGMENT_LABELS.get(selected_segment, selected_segment)}",
        y=0.97,
    ),
    xaxis_title="Treatment Effect (Uplift)",
    xaxis_tickformat=".1%",
    yaxis_title="",
    barmode="group",
    legend=legend_cfg,
    margin=dict(t=85, b=45, l=140, r=20),
    height=max(320, 65 * len(seg_df) + 120),
)
st.plotly_chart(
    fig_seg,
    width="stretch",
    alt="Horizontal bar chart comparing observed ATE and predicted CATE across segments",
)

decile_1_obs = float(result.decile_uplift.loc[result.decile_uplift["decile"] == 1, "observed_uplift"].iloc[0])
decile_10_obs = float(result.decile_uplift.loc[result.decile_uplift["decile"] == 10, "observed_uplift"].iloc[0])
selected_qini = (
    result.x_learner_qini_coef
    if learner_key == "x_learner"
    else result.t_learner_qini_coef
)

if selected_qini > 0.001 and decile_1_obs > decile_10_obs:
    st.info(
        f"**Takeaway:** At a **Top {top_k_pct}%** targeting budget, **{learner_label}** "
        f"(Qini = **{selected_qini:+.4f}**) delivers **{uplift_gain_k:+,.1f} incremental conversions**, "
        f"beating the Conversion Baseline by **{delta_vs_response:+,.1f}** ({response_gain_k:+,.1f}) "
        f"and Random Targeting by **{delta_vs_random:+,.1f}** ({random_gain_k:+,.1f}). "
        f"On the held-out test set, predicted top-decile customers (Decile 1) achieved "
        f"**{decile_1_obs * 100:+.1f} pp** observed uplift versus **{decile_10_obs * 100:+.1f} pp** "
        f"in Decile 10 — prioritizing **Persuadables** while avoiding **Sure Things** and **Sleeping Dogs**."
    )
else:
    st.info(
        f"**Takeaway:** On this real-world slice, treatment effects are relatively uniform and noisy "
        f"(Qini ≈ 0; {learner_label} = {selected_qini:+.4f}), so complex uplift targeting adds minimal "
        f"lift over broad/random targeting—a common empirical finding in email marketing. "
        f"Try Synthetic Personas or another campaign arm to contrast strong heterogeneity."
    )
