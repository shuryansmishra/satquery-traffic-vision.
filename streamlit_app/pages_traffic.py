"""Upload a road video, watch the detections appear, then keep the marked video."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from detector import CLASSES, COLOURS, SAMPLE, Detector, analyse, video_seconds


@st.cache_resource(show_spinner="Loading the model…", max_entries=1)
def load_detector() -> Detector:
    return Detector()


def choose(source: str) -> None:
    st.session_state.source = source


st.title("Live Indian traffic detection")
st.write("Upload a road video. The app finds the vehicles, including auto-rickshaws, and shows each frame as it is checked.")

left, right = st.columns([3, 1], vertical_alignment="bottom")
upload = left.file_uploader("Road video (MP4, MOV, WebM, AVI or MKV, up to 200 MB)", type=["mp4", "mov", "m4v", "webm", "avi", "mkv"],
                            on_change=choose, args=("upload",))
right.button("Try the sample video", on_click=choose, args=("sample",), width="stretch")

with st.expander("Settings"):
    a, b, c = st.columns(3)
    seconds = a.select_slider("Check the first", [10, 20, 30, 60], value=20, format_func=lambda s: f"{s} seconds")
    fps = b.select_slider("Frames checked each second", [1, 2, 5, 10], value=5)
    min_score = c.slider("Hide boxes below this confidence", 0.10, 0.90, 0.25, 0.05)
    st.caption("More frames or a longer video take more time. Changing a setting checks the video again.")

source = st.session_state.get("source")
if source == "upload" and upload is None:
    source = None
if source is None:
    st.info("Upload a video or try the sample to start.")
    st.stop()

if source == "sample":
    name, key = "sample", ("sample", seconds, fps, min_score)
else:
    name, key = Path(upload.name).stem, (upload.file_id, seconds, fps, min_score)

if st.session_state.get("result_key") != key:
    st.session_state.pop("result", None)
    video = SAMPLE.read_bytes() if source == "sample" else upload.getvalue()
    bar = st.progress(0.0, "Reading the video…")
    picture, numbers = st.empty(), st.empty()
    try:
        length = min(video_seconds(video) or seconds, seconds)

        def show(at, image, detections):
            bar.progress(min(1.0, at / length), f"Checked {at:.1f} of {length:.0f} seconds")
            picture.image(image, width="stretch", output_format="JPEG")
            groups = Counter(d.group for d in detections)
            numbers.write("**In view now:** " + " · ".join(f"{g}: {groups[g]}" for g in COLOURS))

        result = analyse(video, load_detector(), min_score, fps, seconds, show)
    except (ValueError, OSError) as error:  # PyAV's errors for unreadable files are also one of these two.
        bar.empty()
        st.error("This file could not be read as a video. Try an MP4 file.")
        st.caption(str(error))
        st.stop()
    bar.empty(), picture.empty(), numbers.empty()
    st.session_state.result, st.session_state.result_key = result, key

result = st.session_state.result
detections = [d for _, found in result.frames for d in found]
doubtful = sum(bool(d.issues) for d in detections)

st.video(result.video, format="video/mp4", autoplay=True, muted=True, loop=True)
st.caption(" ".join(f":color[■]{{foreground='{colour}'}} {group}" for group, colour in COLOURS.items())
           + ". Dashed boxes look doubtful and need a person to check them.")

one, two, three, four = st.columns(4)
one.metric("Frames checked", len(result.frames))
two.metric("Most vehicles in one frame", max(len(found) for _, found in result.frames))
three.metric("Boxes to check by hand", f"{doubtful} of {len(detections)}")
four.metric("Model time for each frame", f"{result.ms_per_frame:.0f} ms")

chart, table = st.columns([3, 2])
with chart:
    st.subheader("Vehicles in view")
    rows = [Counter(d.group for d in found) for _, found in result.frames]
    counts = pd.DataFrame([[row[g] for g in COLOURS] for row in rows], columns=list(COLOURS),
                          index=pd.Index([round(at, 2) for at, _ in result.frames], name="Seconds"))
    st.line_chart(counts, color=list(COLOURS.values()), x_label="Seconds", y_label="Vehicles in view")
with table:
    st.subheader("Most seen in one frame")
    peak = result.peak()
    st.dataframe(pd.DataFrame([(c, peak[c]) for c in CLASSES if peak[c]], columns=["Vehicle", "In one frame"]),
                 hide_index=True, width="stretch")
st.caption("Each frame is checked alone, so these are vehicles in view, not vehicles that passed.")

save_video, save_boxes = st.columns(2)
save_video.download_button("Save the marked video", result.video, f"{name}_detected.mp4", "video/mp4", on_click="ignore", width="stretch")
save_boxes.download_button("Save the boxes (COCO JSON)", json.dumps(result.coco(name)), f"{name}_boxes.json", "application/json",
                           on_click="ignore", width="stretch")
if source == "sample":
    st.caption("The sample is ten separate photographs from [UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26) (IISc, CC BY 4.0), "
               "shown for two seconds each.")
st.caption("YOLO11s, trained by IISc on UVH-26. Your video is sent to this app's server to be checked, and the app does not save it to disk.")
