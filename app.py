import sys
from pathlib import Path

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

st.set_page_config(page_title="Causal Lab", layout="wide")

page = st.navigation(
    [
        st.Page("views/peeking_page.py", title="Peeking Lab", icon=":material/visibility:"),
        st.Page("views/power_page.py", title="Power & Sample Size", icon=":material/bolt:"),
        st.Page("views/cuped_page.py", title="CUPED Lab", icon=":material/tune:"),
        st.Page("views/uplift_page.py", title="Uplift Lab", icon=":material/trending_up:"),
    ]
)
page.run()
