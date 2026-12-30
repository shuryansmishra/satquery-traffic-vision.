import React from "react";
// Every number below is read from the file the evaluation scripts write.
import metrics from "../../../traffic_vision/results/metrics_verified.json";

const percent = (share) => `${Math.round(share * 100)}%`;
const coco = metrics.detector;
const trained = metrics.iisc_trained_model;
const trainedRun = trained.by_image_size["640"];
const checks = metrics.label_check_experiment.share_of_mistakes_found;
const structure = metrics.label_structure_check;

const ROWS = ["Three-wheeler", "Two-wheeler", "Bus", "Truck"].map((name) => ({
  name,
  labels: coco.outcomes_by_class[name].labels,
  before: coco.outcomes_by_class[name],
  after: trainedRun.outcomes_by_class[name],
}));
// From the counts, because the stored share is already rounded.
const missedShare = (row) => row.outcomes.missed / row.labels;

function Bar({ row, kind }) {
  const [low, high] = row.missed_share_95ci;
  return (
    <div className={`tv-track ${kind}`} title={`95% interval ${percent(low)} to ${percent(high)}`}>
      <i style={{ width: percent(missedShare(row)) }} />
      <em style={{ left: percent(low), width: percent(high - low) }} />
      <span style={{ left: `calc(${percent(Math.max(high, missedShare(row)))} + 8px)` }}>{percent(missedShare(row))}</span>
    </div>
  );
}

export default function TrafficResults() {
  const auto = coco.outcomes_by_class["Three-wheeler"];
  const autoAfter = trainedRun.outcomes_by_class["Three-wheeler"];
  return (
    <section className="tv-results">
      <h2>How well it works</h2>
      <p>
        Tested on {coco.images} UVH-26 images with {coco.labels.toLocaleString("en-IN")} labelled vehicles. A general model trained on
        COCO has no auto-rickshaw class: it missed {percent(missedShare(auto))} of them and called another{" "}
        {percent(auto.outcomes.car / auto.labels)} cars. The Indian-trained model missed {percent(missedShare(autoAfter))} and
        named {percent(autoAfter.outcomes["Three-wheeler"] / autoAfter.labels)} correctly.
      </p>

      <div className="tv-cards">
        <article className="tv-card tv-wide">
          <h3>Vehicles missed (lower is better)</h3>
          <div className="tv-legend"><span><i className="before" />General model (COCO)</span><span><i className="after" />Indian-trained model (this page)</span></div>
          {ROWS.map((row) => (
            <div className="tv-row" key={row.name}>
              <span>{row.name} <small>{row.labels.toLocaleString("en-IN")} labelled</small></span>
              <div><Bar row={row.before} kind="before" /><Bar row={row.after} kind="after" /></div>
            </div>
          ))}
          <p className="tv-small">
            Thin lines show 95% intervals. A match needs {percent(trained.match_iou)} overlap at {percent(trained.confidence_threshold)} confidence.
            Each model ran at its own image size ({coco.image_size} and 640 pixels). Part of the two-wheeler gap comes from
            COCO boxes leaving out the rider.
          </p>
        </article>

        <article className="tv-card">
          <h3>Finding wrong labels</h3>
          <p className="tv-big">{percent(checks.ranked.all["review_20%"].mean)} <small>against {percent(checks.random.all["review_20%"].mean)} at random</small></p>
          <p>Share of planted label mistakes found after checking the most suspicious 20% of boxes. The mistakes were artificial, and this test used the general model.</p>
        </article>
        <article className="tv-card">
          <h3>Label structure</h3>
          <p className="tv-big">{structure.boxes.toLocaleString("en-IN")} <small>boxes checked</small></p>
          <p>
            {structure.issue_counts.out_of_bounds} outside the image and {structure.issue_counts.duplicate} duplicates in IISc's validation
            labels. {structure.issue_counts.too_small.toLocaleString("en-IN")} are very small, which is not an error by itself.
          </p>
        </article>
      </div>

      <h3 className="tv-sub">How a frame is processed</h3>
      <ol className="tv-steps">
        <li><b>Resize.</b> The frame is fitted to 640 pixels without distortion.</li>
        <li><b>Detect.</b> YOLO11s, trained by IISc on UVH-26, scores 14 vehicle classes.</li>
        <li><b>Clean up.</b> Overlapping boxes with the same name are reduced to the best one.</li>
        <li><b>Check.</b> Boxes that look doubtful are dashed for a person to review.</li>
        <li><b>Export.</b> The boxes can be saved as COCO JSON and corrected in an annotation tool.</li>
      </ol>
      <p className="tv-small">
        Limits: IISc trained the model; this project tested it, converted it for the browser and built the checks. The test images come from
        the same Bengaluru camera network as the training images, so expect weaker results on phone video, at night or in rain. Each frame is analysed
        alone, so counts are vehicles in view, not vehicles that passed. Van, mini-bus and similar rare classes had too few test labels to judge.
      </p>
    </section>
  );
}
