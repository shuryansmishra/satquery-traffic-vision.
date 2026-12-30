import React, { Suspense, lazy, useState, useEffect } from "react";
import Navbar from "./components/Navbar.jsx";
import TrafficVision from "./traffic/TrafficVision.jsx";
import LoginModal from "./components/LoginModal.jsx";
import Toast from "./components/Toast.jsx";
import { checkHealth } from "./api.js";
import { auth, onAuthStateChanged, logoutUser } from "./firebase.js";

// Loaded when opened, so the map library does not slow down the first page.
const SingleImageVQA = lazy(() => import("./components/SingleImageVQA.jsx"));
const ChangeDetection = lazy(() => import("./components/ChangeDetection.jsx"));
const LiveMapSelection = lazy(() => import("./components/LiveMapSelection.jsx"));

const SATQUERY_STATUS = {
  ok: "SatQuery's models are running. They are research prototypes: in our check they gave the same class for every test picture, so don't rely on the answers. Without your own upload, a query uses a generated test picture, not satellite data.",
  mock: "SatQuery demo mode: this server runs without the ML models, so these answers are generated samples, not real image analysis.",
  offline: "SatQuery's server is not connected on this site, so questions will not be answered. The traffic page works without it.",
};

// Read Mapbox token strictly from environment variable (.env file)
const MAPBOX_TOKEN = import.meta.env.VITE_MAPBOX_TOKEN || "";

export default function App() {
  const [activeTab, setActiveTab] = useState("traffic");
  const [toastMessage, setToastMessage] = useState("");
  const [toastVisible, setToastVisible] = useState(false);
  const [backendStatus, setBackendStatus] = useState(""); // "ok", "mock" or "offline" once the server has answered
  const [isLoginOpen, setIsLoginOpen] = useState(false);
  const [currentUser, setCurrentUser] = useState(null);

  useEffect(() => {
    // Listen to Firebase Auth state (no-op if Firebase is not configured)
    const unsubscribe = auth
      ? onAuthStateChanged(auth, (user) => { setCurrentUser(user); })
      : () => {};

    // Ping backend health
    checkHealth().then((res) => {
      if (res.status !== "ok") setBackendStatus("offline");
      else setBackendStatus(res.mock_mode ? "mock" : "ok");
    });

    return () => unsubscribe();
  }, []);

  function showToast(msg) {
    setToastMessage(msg);
    setToastVisible(true);
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(() => {
      setToastVisible(false);
    }, 2800);
  }

  async function handleLogout() {
    try {
      await logoutUser();
      showToast("Logged out successfully.");
    } catch (err) {
      console.error("Logout failed:", err);
    }
  }

  return (
    <div className="app-shell">
      <div className="ambient-backdrop" />

      {/* Top Navbar */}
      <Navbar
        activeTab={activeTab}
        onTabChange={(tab) => {
          setActiveTab(tab);
        }}
        backendStatus={backendStatus}
        onOpenLogin={() => setIsLoginOpen(true)}
        currentUser={currentUser}
        onLogout={handleLogout}
      />

      {/* Dynamic View Sections with Smooth Animated Transitions */}
      <main style={{ position: "relative", zIndex: 1, flex: 1, display: "flex", flexDirection: "column" }}>
        <div key={activeTab} className="tab-view-enter">
          {activeTab === "traffic" && (
            <TrafficVision onShowToast={showToast} onOpenSatQuery={() => { setActiveTab("change_detection"); document.body.scrollTo(0, 0); window.scrollTo(0, 0); }} />
          )}
          {activeTab !== "traffic" && SATQUERY_STATUS[backendStatus] && (
            <p className="satquery-status" role="status">{SATQUERY_STATUS[backendStatus]}</p>
          )}

          <Suspense fallback={null}>
          {activeTab === "single_vqa" && (
            <SingleImageVQA
              mapboxToken={MAPBOX_TOKEN}
              onShowToast={showToast}
            />
          )}

          {activeTab === "change_detection" && (
            <ChangeDetection
              mapboxToken={MAPBOX_TOKEN}
              onShowToast={showToast}
            />
          )}

          {activeTab === "live_map" && (
            <LiveMapSelection
              mapboxToken={MAPBOX_TOKEN}
              onShowToast={showToast}
            />
          )}
          </Suspense>
        </div>
      </main>

      {/* Global Interactive Toast Notification */}
      <Toast message={toastMessage} visible={toastVisible} />

      {/* Login & Researcher Profile Modal */}
      <LoginModal
        isOpen={isLoginOpen}
        onClose={() => setIsLoginOpen(false)}
        currentUser={currentUser}
        onShowToast={showToast}
      />
    </div>
  );
}
