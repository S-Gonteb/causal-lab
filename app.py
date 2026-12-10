import numpy as np
import streamlit as st

st.set_page_config(page_title="Causal Lab — Peeking Preview")
st.title("Causal Lab — Peeking Preview")

peeks = st.slider(
    "Number of Peeks (1 to 20)",
    min_value=1,
    max_value=20,
    value=5,
)

st.write(f"Selected number of peeks: **{peeks}**")
