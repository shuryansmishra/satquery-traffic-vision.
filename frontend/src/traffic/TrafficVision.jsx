import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useDetector } from "./useDetector.js";
import { addChecks, groupOf, toCoco } from "./boxes.js";
import TrafficResults from "./TrafficResults.jsx";
import "./traffic.css";

const COLORS = { three: "#ff9f0a", two: "#64b5ff", car: "#30d5a0", heavy: "#d59bff" };
const GROUP_NAMES = { three: "Auto-rickshaws", two: "Two-wheelers, bicycles", car: "Cars", heavy: "Buses, trucks, others" };
const SHORT_NAMES = { "Three-wheeler": "Auto", "Two-wheeler": "Bike", "Tempo-traveller": "Tempo" };
const ISSUES = {
  conflict: "Two names on one vehicle",
  tiny: "Very small box",
  unsure: "Low confidence",
};
const BASE = import.meta.env.BASE_URL;
const SAMPLE_NAME = "UVH-26 sample";
const MAX_FRAME_SIDE = 1280; // The model sees 640 pixels, so a larger copy only costs time.
const FRAMES_WANTED = 5; // Analysed frames per second of video before playback is slowed down.

function drawFrame(canvas, bitmap, detections) {
  if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
  }
  const g = canvas.getContext("2d");
  g.drawImage(bitmap, 0, 0);
  const unit = Math.max(canvas.width, canvas.height) / 1280;
  g.font = `600 ${15 * unit}px sans-serif`;
  g.textBaseline = "middle";
  for (const d of detections) {
    const [x, y, w, h] = d.bbox;
    const color = COLORS[groupOf(d.label)];
    g.lineWidth = 2.5 * unit;
    g.strokeStyle = color;
    g.setLineDash(d.issues.length ? [7 * unit, 5 * unit] : []);
    g.strokeRect(x, y, w, h);
    // Crowded frames get short labels, so the vehicles stay visible.
    const text = detections.length > 15 ? SHORT_NAMES[d.label] || d.label : `${d.label} ${Math.round(d.score * 100)}%`;
    const width = g.measureText(text).width + 8 * unit;
    const height = 20 * unit;
    const top = y >= height ? y - height : y;
    const left = Math.max(0, Math.min(x, canvas.width - width));
    g.fillStyle = color;
    g.fillRect(left, top, width, height);
    g.fillStyle = "#101418";
    g.fillText(text, left + 4 * unit, top + height / 2 + unit);
  }
  g.setLineDash([]);
}

function saveJson(data, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

const clock = (s) => `${Math.floor((s || 0) / 60)}:${String(Math.floor((s || 0) % 60)).padStart(2, "0")}`;

export default function TrafficVision({ onShowToast, onOpenSatQuery }) {
  const { status, progress, backend, error, detect } = useDetector();
  const video = useRef(null);
  const canvas = useRef(null);
  const fileInput = useRef(null);
  const busy = useRef(false);
  const again = useRef(false);
  const last = useRef(null); // { bitmap, detections } for the frame on screen
  const threshold = useRef(0.25);
  const times = useRef([]);
  const sourceId = useRef(0);

  const [source, setSource] = useState({ kind: "sample", name: SAMPLE_NAME });
  const [confidence, setConfidence] = useState(0.25);
  const [shown, setShown] = useState([]);
  const [speed, setSpeed] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState({ now: 0, total: 0 });
  const [slowed, setSlowed] = useState(1);
  const [problem, setProblem] = useState("");
  const [dragging, setDragging] = useState(false);

  const redraw = useCallback(() => {
    if (!last.current || !canvas.current) return;
    const { bitmap, detections } = last.current;
    const visible = addChecks(detections.filter((d) => d.score >= threshold.current), bitmap.width, bitmap.height);
    drawFrame(canvas.current, bitmap, visible);
    setShown(visible);
  }, []);

  /** Analyse the current video frame, then the next one for as long as the video plays. */
  const analyse = useCallback(async () => {
    if (busy.current) { again.current = true; return; }
    busy.current = true;
    do {
      again.current = false;
      const element = video.current;
      if (!element || element.readyState < 2 || !element.videoWidth) break;
      const id = sourceId.current;
      try {
        const scale = Math.min(1, MAX_FRAME_SIDE / Math.max(element.videoWidth, element.videoHeight));
        const frame = await createImageBitmap(element, {
          resizeWidth: Math.round(element.videoWidth * scale),
          resizeHeight: Math.round(element.videoHeight * scale), resizeQuality: "medium",
        });
        const result = await detect(frame);
        if (id !== sourceId.current) { result.frame.close(); again.current = true; continue; }
        last.current?.bitmap.close();
        last.current = { bitmap: result.frame, detections: result.detections };
        redraw();
        times.current = [...times.current.slice(-9), result.ms];
        const mean = times.current.reduce((a, b) => a + b, 0) / times.current.length;
        setSpeed(mean);
        // A slow device gets slower playback, so that fewer frames are skipped between results.
        if (!element.srcObject) {
          const rate = Math.min(1, Math.max(0.25, Math.round((1000 / mean / FRAMES_WANTED) * 4) / 4));
          if (element.playbackRate !== rate) { element.playbackRate = rate; setSlowed(rate); }
        }
      } catch (reason) {
        if (reason?.message === "stopped") return;
        setProblem(`A frame could not be analysed: ${reason?.message || reason}`);
        element.pause();
        break;
      }
      await new Promise((next) => { setTimeout(next, 0); });
    } while (again.current || (video.current && !video.current.paused && !video.current.ended));
    busy.current = false;
  }, [detect, redraw]);

  useEffect(() => {
    if (status !== "ready") return;
    video.current?.play().catch(() => {});
    analyse();
  }, [status, analyse]);

  function stopCamera() {
    video.current?.srcObject?.getTracks().forEach((track) => track.stop());
    if (video.current) video.current.srcObject = null;
  }

  function beginSource(next) {
    sourceId.current += 1;
    times.current = [];
    stopCamera();
    setProblem("");
    setSpeed(null);
    setSlowed(1);
    setSource((old) => { if (old.url) URL.revokeObjectURL(old.url); return next; });
  }

  // StrictMode mounts twice in development, so the camera is only released here, not the file URL.
  useEffect(() => stopCamera, []);

  function openFile(file) {
    if (!file) return;
    if (!file.type.startsWith("video/")) { setProblem("Please choose a video file, such as MP4, MOV or WebM."); return; }
    beginSource({ kind: "file", name: file.name, url: URL.createObjectURL(file) });
  }

  async function openCamera() {
    if (!navigator.mediaDevices?.getUserMedia) { setProblem("The camera needs a secure (https) page."); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 } }, audio: false,
      });
      beginSource({ kind: "camera", name: "Live camera" });
      video.current.removeAttribute("src");
      video.current.srcObject = stream;
      await video.current.play();
    } catch (reason) {
      setProblem(reason?.name === "NotAllowedError"
        ? "The browser blocked the camera. Allow it in the address bar and try again."
        : "No camera could be opened.");
    }
  }

  // Load a sample or file whenever the source changes; the camera sets its own stream.
  useEffect(() => {
    const element = video.current;
    if (source.kind === "camera") return;
    const webm = element.canPlayType('video/webm; codecs="vp9"');
    element.src = source.url || `${BASE}samples/uvh26-sample.${webm ? "webm" : "mp4"}`;
    element.load();
    element.play().catch(() => {});
  }, [source]);

  function changeConfidence(value) {
    threshold.current = value;
    setConfidence(value);
    redraw();
  }

  function togglePlay() {
    if (video.current.paused) video.current.play().catch(() => {});
    else video.current.pause();
  }

  function exportCoco() {
    const { bitmap } = last.current;
    const stamp = source.kind === "camera" ? "camera" : `${time.now.toFixed(2)}s`;
    const name = `${source.name.replace(/\.[^.]+$/, "").replace(/[^\w-]+/g, "_")}_${stamp}`;
    saveJson(toCoco(shown, bitmap.width, bitmap.height, `${name}.png`), `${name}_coco.json`);
    onShowToast?.("Saved this frame's boxes as COCO JSON");
  }

  const counts = useMemo(() => {
    const tally = {};
    shown.forEach((d) => { tally[d.label] = (tally[d.label] || 0) + 1; });
    return Object.entries(tally).sort((a, b) => b[1] - a[1]);
  }, [shown]);
  const groups = useMemo(() => {
    const tally = { three: 0, two: 0, car: 0, heavy: 0 };
    shown.forEach((d) => { tally[groupOf(d.label)] += 1; });
    return tally;
  }, [shown]);
  const review = shown.filter((d) => d.issues.length);
  const ready = status === "ready";

  return (
    <div className="tv">
      <header className="tv-head">
        <h2>Indian traffic, detected live</h2>
        <p>
          Upload a road video. A model trained by IISc on Bengaluru traffic marks every vehicle it finds, including
          auto-rickshaws. It runs in your browser, so your video is never uploaded.
        </p>
      </header>

      <section
        className={`tv-stage${dragging ? " is-dragging" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); openFile(e.dataTransfer.files[0]); }}
      >
        <div className="tv-feed">
          <div className="tv-screen">
            <video
              ref={video} muted playsInline loop={source.kind !== "camera"} className={last.current ? "is-hidden" : ""}
              onPlay={() => { setPlaying(true); if (ready) analyse(); }}
              onPause={() => setPlaying(false)}
              onLoadedData={() => { if (ready) analyse(); }}
              onSeeked={() => { if (ready) analyse(); }}
              onTimeUpdate={(e) => setTime({ now: e.target.currentTime, total: e.target.duration })}
              onError={() => { if (source.kind !== "camera") setProblem("This browser cannot play that video. Try an MP4 (H.264) file."); }}
            />
            <canvas ref={canvas} aria-label="Video with detected vehicles" role="img" />
            {!ready && (
              <div className="tv-cover" role="status">
                {status === "error" ? (
                  <><strong>The detector could not start</strong><span>{error}</span></>
                ) : (
                  <>
                    <strong>{status === "starting" ? "Starting the detector" : "Downloading the detector (38 MB, first visit only)"}</strong>
                    <div className="tv-bar"><i style={{ width: `${Math.round(progress * 100)}%` }} /></div>
                  </>
                )}
              </div>
            )}
          </div>

          <div className="tv-controls">
            <button type="button" className="tv-icon" onClick={togglePlay} aria-label={playing ? "Pause" : "Play"}>
              <svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true">
                {playing ? <path d="M2 1h3.5v12H2zM8.5 1H12v12H8.5z" /> : <path d="M2.5 1 12.5 7l-10 6z" />}
              </svg>
            </button>
            {source.kind === "camera" ? <span className="tv-live">Live camera</span> : (
              <>
                <input
                  type="range" className="tv-seek" min="0" max={time.total || 0} step="0.05" value={time.now} aria-label="Position in video"
                  onChange={(e) => { video.current.currentTime = Number(e.target.value); }}
                />
                <span className="tv-time">{clock(time.now)} / {clock(time.total)}</span>
              </>
            )}
          </div>
          <p className="tv-note">
            {source.kind === "sample"
              ? "Sample: ten still photos from IISc's UVH-26 dataset (CC BY 4.0), two seconds each. Upload your own video to see motion."
              : source.name}
            {slowed < 1 && ` Playing at ${slowed}× speed so the detector can keep up.`}
          </p>
          {problem && <p className="tv-problem" role="alert">{problem}</p>}
        </div>

        <aside className="tv-panel">
          <div className="tv-actions">
            <button type="button" className="tv-primary" onClick={() => fileInput.current.click()}>Upload a video</button>
            <button type="button" onClick={openCamera}>Use camera</button>
            {source.kind !== "sample" && (
              <button type="button" onClick={() => beginSource({ kind: "sample", name: SAMPLE_NAME })}>Play sample</button>
            )}
            <input ref={fileInput} type="file" accept="video/*" hidden onChange={(e) => { openFile(e.target.files[0]); e.target.value = ""; }} />
          </div>

          <div className="tv-total">
            <b>{shown.length}</b> <span>vehicles in this frame</span>
          </div>
          <ul className="tv-groups">
            {Object.keys(GROUP_NAMES).map((key) => (
              <li key={key}><i style={{ background: COLORS[key] }} />{GROUP_NAMES[key]}<b>{groups[key]}</b></li>
            ))}
          </ul>
          <p className="tv-classes">{counts.length ? counts.map(([name, n]) => `${name} ${n}`).join(" · ") : "No vehicles above this confidence."}</p>

          <label className="tv-slider">
            <span>Minimum confidence <b>{Math.round(confidence * 100)}%</b></span>
            <input type="range" min="0.1" max="0.9" step="0.05" value={confidence} onChange={(e) => changeConfidence(Number(e.target.value))} />
          </label>

          <div className="tv-review">
            <h3>To check by hand <b>{review.length}</b></h3>
            <p>Dashed boxes are more likely to be wrong. A person decides; nothing is changed automatically.</p>
            <ul>
              {Object.entries(ISSUES).map(([key, name]) => (
                <li key={key}>{name}<b>{shown.filter((d) => d.issues.includes(key)).length}</b></li>
              ))}
            </ul>
            <button type="button" onClick={exportCoco} disabled={!last.current}>Save frame's boxes (COCO JSON)</button>
          </div>

          <p className="tv-speed" role="status">
            {ready
              ? `Running on your ${backend}${speed ? `: ${Math.round(speed)} ms a frame, about ${(1000 / speed).toFixed(speed > 200 ? 1 : 0)} frames a second` : ""}`
              : "Detector not ready yet"}
          </p>
        </aside>
      </section>

      <TrafficResults />

      <section className="tv-next">
        <div>
          <h3>Next: SatQuery</h3>
          <p>Ask questions about satellite images, compare two dates, or combine optical and radar images.</p>
        </div>
        <button type="button" className="tv-primary" onClick={onOpenSatQuery}>Open SatQuery</button>
      </section>

      <footer className="tv-foot">
        Model and images: UVH-26, AIM@IISc (<a href="https://arxiv.org/abs/2511.02563" target="_blank" rel="noreferrer">paper</a>,{" "}
        <a href="https://huggingface.co/iisc-aim/UVH-26" target="_blank" rel="noreferrer">weights</a>). YOLO11 by Ultralytics, AGPL-3.0.{" "}
        <a href="https://github.com/shuryansmishra/satquery-traffic-vision" target="_blank" rel="noreferrer">Source code</a>
      </footer>
    </div>
  );
}
