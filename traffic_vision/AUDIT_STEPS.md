# How to do the 15-image audit

You will correct YOLO's boxes in Label Studio. Allow about 45 minutes. **Don't look up the UVH-26 labels until you finish**, because the audit is compared with them afterwards.

## 1. Start Label Studio

You need `tasks.json` and `labeling_config.xml` from the audit package. In Terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # only if you don't have uv; then open a new Terminal
uv tool run --python 3.12 --with "sentry-sdk<3" label-studio==1.23.2 start
```

The `sentry-sdk<3` part is needed: Label Studio 1.23.2 crashed at start with the newest version when this was tested. Your browser should open <http://localhost:8080>. Create any account; it stays on your computer.

## 2. Create the project

1. Click **Create Project** and name it `traffic-audit`.
2. Under **Data Import**, upload `tasks.json`. If you are asked, treat it as a list of tasks.
3. Under **Labeling Setup**, choose **Custom template**, open **Code**, replace everything with the contents of `labeling_config.xml`, and save.
4. Open the project and click **Label All Tasks**. YOLO's boxes should already be on the image.

## 3. Correct each image

Read [ANNOTATION_GUIDELINES.md](ANNOTATION_GUIDELINES.md) first.

- **Wrong class:** click the box, then press its number key.
- **Wrong size:** drag the box's edges. Editing the box is better than drawing a new one, because the comparison can then follow it.
- **Not a vehicle:** click the box and press Backspace.
- **Missed vehicle:** press its number key, then drag a new box. Don't rotate boxes.
- Click **Submit** when the image is finished. An image that is not submitted is not counted.

## 4. Export and compare

Click **Export**, choose **JSON** (not JSON-MIN or COCO), and send the file to Claude, or run:

```bash
python -m traffic_vision.audit_diff your_export.json
```
