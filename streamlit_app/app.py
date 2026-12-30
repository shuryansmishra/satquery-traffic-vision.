"""Streamlit entry point: live vehicle detection first, SatQuery AI second.

Run from the repository root:  streamlit run streamlit_app/app.py
Licence: AGPL-3.0, like the rest of the YOLO code in this repository.
"""
import streamlit as st

st.set_page_config(page_title="Indian Traffic Detection", page_icon="🚦", layout="wide")
st.navigation([
    st.Page("pages_traffic.py", title="Live Traffic", icon="🚦", default=True),
    st.Page("pages_results.py", title="How well it works", icon="📊", url_path="results"),
    st.Page("pages_satquery.py", title="SatQuery AI", icon="🛰️", url_path="satquery"),
]).run()
