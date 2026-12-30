import { useCallback, useEffect, useRef, useState } from "react";

const MODEL_URL = `${import.meta.env.BASE_URL}models/uvh26-yolo11s.onnx`;

/** Loads the detector in a worker. `detect(bitmap)` resolves with the boxes and the frame they belong to. */
export function useDetector() {
  const worker = useRef(null);
  const waiting = useRef(new Map());
  const [state, setState] = useState({ status: "loading", progress: 0, backend: "", error: "" });

  useEffect(() => {
    const instance = new Worker(new URL("./detector.worker.js", import.meta.url), { type: "module" });
    worker.current = instance;
    const fail = (message) => {
      setState((s) => (s.status === "ready" ? s : { ...s, status: "error", error: message }));
    };
    instance.onmessage = ({ data }) => {
      if (data.type === "progress") setState((s) => ({ ...s, progress: data.share }));
      else if (data.type === "starting") setState((s) => ({ ...s, status: "starting", progress: 1 }));
      else if (data.type === "ready") setState((s) => ({ ...s, status: "ready", backend: data.backend }));
      else {
        const job = waiting.current.get(data.id);
        waiting.current.delete(data.id);
        if (data.type === "result") job?.resolve(data);
        else if (job) job.reject(new Error(data.message));
        else fail(data.message);
      }
    };
    instance.onerror = (event) => fail(event.message || "The detector could not start in this browser.");
    // ?cpu in the address skips the GPU, for comparing speeds or working around a driver problem.
    const forceCpu = new URLSearchParams(window.location.search).has("cpu");
    instance.postMessage({ type: "load", url: new URL(MODEL_URL, window.location.href).href, forceCpu });
    return () => {
      instance.terminate();
      waiting.current.forEach((job) => job.reject(new Error("stopped")));
      waiting.current.clear();
    };
  }, []);

  const nextId = useRef(0);
  const detect = useCallback((frame) => new Promise((resolve, reject) => {
    const id = ++nextId.current;
    waiting.current.set(id, { resolve, reject });
    worker.current.postMessage({ type: "detect", id, frame }, [frame]);
  }), []);

  return { ...state, detect };
}
