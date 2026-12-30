"""Test results. Every number is read from the file that the evaluation scripts write."""
import json

import pandas as pd
import streamlit as st

from detector import ROOT

metrics = json.loads((ROOT / "traffic_vision/results/metrics_verified.json").read_text())
general, trained = metrics["detector"], metrics["iisc_trained_model"]
trained_run = trained["by_image_size"]["640"]
checks = metrics["label_check_experiment"]["share_of_mistakes_found"]
structure = metrics["label_structure_check"]


def missed(row):
    return row["outcomes"].get("missed", 0) / row["labels"]


def cell(row):
    low, high = row["missed_share_95ci"]
    return f"{missed(row):.0%} ({low:.0%} to {high:.0%})"


st.title("How well it works")
st.write(f"Tested on {general['images']} UVH-26 images with {general['labels']:,} labelled vehicles.")

auto, auto_after = (r["outcomes_by_class"]["Three-wheeler"] for r in (general, trained_run))
one, two, three = st.columns(3)
one.metric("Autos missed: general model", f"{missed(auto):.0%}")
two.metric("Autos missed: Indian-trained", f"{missed(auto_after):.0%}")
three.metric("Autos named correctly", f"{auto_after['outcomes']['Three-wheeler'] / auto_after['labels']:.0%}")

st.subheader("Vehicles missed (lower is better)")
names = ["Three-wheeler", "Two-wheeler", "Bus", "Truck"]
st.table(pd.DataFrame({
    "Labelled": [general["outcomes_by_class"][n]["labels"] for n in names],
    "General model (COCO)": [cell(general["outcomes_by_class"][n]) for n in names],
    "Indian-trained model (this app)": [cell(trained_run["outcomes_by_class"][n]) for n in names],
}, index=pd.Index(names, name="Vehicle")))
st.caption(f"Brackets show 95% intervals. A match needs {trained['match_iou']:.0%} overlap at {trained['confidence_threshold']:.0%} confidence. "
           f"Each model ran at its own image size ({general['image_size']} and 640 pixels). Part of the two-wheeler gap comes from COCO boxes "
           "leaving out the rider.")

left, right = st.columns(2)
with left:
    st.subheader("Finding wrong labels")
    st.write(f"Checking the most suspicious 20% of boxes found **{checks['ranked']['all']['review_20%']['mean']:.0%}** of planted label "
             f"mistakes, against {checks['random']['all']['review_20%']['mean']:.0%} at random. The mistakes were artificial, and this test "
             "used the general model.")
with right:
    st.subheader("Label structure")
    counts = structure["issue_counts"]
    st.write(f"**{structure['boxes']:,}** of IISc's validation boxes were checked: {counts['out_of_bounds']} outside the image, "
             f"{counts['duplicate']} duplicates and {counts['too_small']:,} very small ones, which is not an error by itself.")

st.subheader("How a frame is processed")
st.markdown("""
1. **Resize.** The frame is fitted to 640 pixels without distortion.
2. **Detect.** YOLO11s, trained by IISc on UVH-26, scores 14 vehicle classes.
3. **Clean up.** Overlapping boxes with the same name are reduced to the best one.
4. **Check.** Doubtful boxes are dashed for a person to review.
5. **Export.** The boxes can be saved as COCO JSON and corrected in an annotation tool.
""")
st.caption("Limits: IISc trained the model; this project tested it, converted it and built the checks. The test images come from the same "
           "Bengaluru camera network as the training images, so expect weaker results on phone video, at night or in rain.")
