"""SatQuery AI: what it is, where it runs and what was checked."""
import json

import streamlit as st

from detector import ROOT

checked = json.loads((ROOT / "backend/training/checkpoint_check.json").read_text())

st.title("SatQuery AI")
st.write("The second part of this project answers questions about satellite images. A team built it for Smart India Hackathon 2026.")
st.link_button("Open the SatQuery site", "https://shi2026.vercel.app")
st.caption("That site runs in demonstration mode, so its answers are generated samples, not model output.")

st.subheader("What was checked")
st.markdown("""
- The question router, the analysis engines, the evidence step and the API all run.
- The three trained model files load with every weight matched.
""")
scenes = {row["class"] for row in checked["scene_classifier"].values()}
changes = {row["class"] for row in checked["change_model"].values()}
if len(scenes) == 1 and len(changes) == 1:
    st.warning(f"The models are not reliable yet. The scene model answered “{scenes.pop()}” for all {len(checked['scene_classifier'])} test "
               f"pictures, and the change model answered “{changes.pop()}” for all {len(checked['change_model'])} pairs.")
