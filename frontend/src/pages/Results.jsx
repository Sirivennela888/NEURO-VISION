import { Link, useLocation, useNavigate } from "react-router-dom";
import { ArrowLeft, Brain, CheckCircle2, Upload } from "lucide-react";
import { SEVEN_CLASS_LABELS } from "../services/api";

function Results() {
  const location = useLocation();
  const navigate = useNavigate();

  const feature = location.state?.feature || "prediction";
  const prediction = location.state?.prediction || null;
  const filename = location.state?.filename || "Uploaded recording";

  if (!prediction || prediction.status !== "real_prediction") {
    return (
      <div style={styles.container}>
        <Link to="/dashboard" style={styles.back}>
          <ArrowLeft size={18} /> Back to Dashboard
        </Link>

        <div style={styles.card}>
          <Brain size={45} color="#38bdf8" />
          <h1>No EEG Prediction Available</h1>
          <p style={styles.subtitle}>
            Upload an EEG recording (.edf, .mat, .csv, or .fif) to run real
            7-class EEG Conformer classification.
          </p>
          <Link to={`/upload/${feature}`} style={styles.button}>
            <Upload size={16} style={{ verticalAlign: "middle", marginRight: "8px" }} />
            Upload EEG Recording
          </Link>
        </div>
      </div>
    );
  }

  const probabilities = prediction.probabilities || {};
  const trialResults = prediction.trial_results || [];

  const featureRoutes = {
    avatar: "/avatar",
    visual: "/visual",
    voice: "/voice",
    wheelchair: "/wheelchair",
  };

  return (
    <div style={styles.container}>
      <Link to="/dashboard" style={styles.back}>
        <ArrowLeft size={18} /> Back to Dashboard
      </Link>

      <div style={styles.card}>
        <Brain size={45} color="#38bdf8" />

        <h1>EEG Prediction Results</h1>

        <p style={styles.subtitle}>
          Real 7-Class EEG Conformer Inference · {filename}
        </p>

        <div style={styles.result}>
          <p style={{ margin: "0 0 6px", color: "#93c5fd", fontSize: "13px" }}>
            Predicted Movement
          </p>
          <h2 style={{ margin: "0 0 6px", fontSize: "30px" }}>
            {prediction.predicted_class}
          </h2>
          <h3 style={{ margin: 0, color: "#38bdf8" }}>
            {prediction.confidence}% Confidence
          </h3>
          <p style={{ margin: "10px 0 0", fontSize: "12px", color: "#cbd5e1" }}>
            Model: {prediction.model || "EEG Conformer"} ·{" "}
            {prediction.num_trials || 1} extracted motor-imagery trial(s)
          </p>
        </div>

        <h3>7-Class Probability Distribution</h3>

        {SEVEN_CLASS_LABELS.map((name) => {
          const value = Number(probabilities[name] ?? 0);
          return (
            <div key={name} style={styles.probability}>
              <div style={styles.label}>
                <span>{name}</span>
                <span>{value.toFixed(2)}%</span>
              </div>

              <div style={styles.barBackground}>
                <div
                  style={{
                    ...styles.bar,
                    width: `${Math.min(100, Math.max(0, value))}%`,
                  }}
                />
              </div>
            </div>
          );
        })}

        {trialResults.length > 1 && (
          <div style={styles.trialBox}>
            <div style={{ fontWeight: "bold", marginBottom: "8px", fontSize: "13px" }}>
              Extracted Trial Breakdown ({trialResults.length} trials, T0 rest excluded)
            </div>
            <div style={styles.trialList}>
              {trialResults.slice(0, 24).map((t) => (
                <div key={t.trial_index} style={styles.trialRow}>
                  <span>
                    Trial #{t.trial_index} ({t.event_code || "event"} @ {t.onset_sec ?? 0}s)
                  </span>
                  <span style={{ color: "#38bdf8", fontWeight: "bold" }}>
                    {t.predicted_class} ({t.confidence}%)
                  </span>
                </div>
              ))}
              {trialResults.length > 24 && (
                <div style={{ fontSize: "11px", color: "#94a3b8", marginTop: "6px" }}>
                  Showing first 24 of {trialResults.length} trials.
                </div>
              )}
            </div>
          </div>
        )}

        <div style={styles.actions}>
          {featureRoutes[feature] && (
            <button
              style={{ ...styles.button, border: "none", cursor: "pointer" }}
              onClick={() =>
                navigate(featureRoutes[feature], {
                  state: { prediction, filename },
                })
              }
            >
              {feature === "avatar"
                ? "Launch 3D Avatar"
                : feature === "visual"
                ? "View Visual Output"
                : feature === "voice"
                ? "Launch Voice Communication"
                : "Launch Wheelchair Simulation"}
            </button>
          )}

          <button
            style={{ ...styles.secondaryButton, border: "1px solid #38bdf8", cursor: "pointer" }}
            onClick={() =>
              navigate("/prediction-dashboard", {
                state: { prediction, filename },
              })
            }
          >
            Open Prediction Dashboard &amp; History
          </button>

          <Link to={`/upload/${feature}`} style={styles.secondaryButton}>
            Upload Another EEG File
          </Link>
        </div>

        <div style={styles.status}>
          <CheckCircle2 size={18} />
          Real EEG Conformer output · 22 aligned channels · 128 Hz · 4–40 Hz
        </div>
      </div>
    </div>
  );
}

const styles = {
  container: {
    minHeight: "100vh",
    padding: "30px",
    background: "#080c24",
    color: "white",
    fontFamily: "Inter, Arial, sans-serif",
  },
  back: {
    display: "inline-flex",
    alignItems: "center",
    gap: "8px",
    color: "#38bdf8",
    textDecoration: "none",
  },
  card: {
    maxWidth: "650px",
    margin: "35px auto",
    padding: "35px",
    background: "#111a36",
    borderRadius: "16px",
    textAlign: "center",
    border: "1px solid rgba(56, 189, 248, 0.18)",
  },
  subtitle: {
    color: "#94a3b8",
    fontSize: "14px",
  },
  result: {
    background: "#172554",
    padding: "20px",
    borderRadius: "12px",
    margin: "22px 0",
  },
  probability: {
    margin: "14px 0",
    textAlign: "left",
  },
  label: {
    display: "flex",
    justifyContent: "space-between",
    marginBottom: "6px",
    fontSize: "14px",
  },
  barBackground: {
    height: "9px",
    background: "#334155",
    borderRadius: "10px",
    overflow: "hidden",
  },
  bar: {
    height: "100%",
    background: "linear-gradient(90deg, #38bdf8, #a78bfa)",
    borderRadius: "10px",
  },
  trialBox: {
    marginTop: "22px",
    padding: "14px",
    borderRadius: "12px",
    background: "#0b1229",
    textAlign: "left",
    border: "1px solid #1e293b",
  },
  trialList: {
    maxHeight: "170px",
    overflowY: "auto",
    display: "flex",
    flexDirection: "column",
    gap: "6px",
  },
  trialRow: {
    display: "flex",
    justifyContent: "space-between",
    fontSize: "12px",
    color: "#cbd5e1",
    paddingBottom: "4px",
    borderBottom: "1px solid rgba(148, 163, 184, 0.12)",
  },
  actions: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "center",
    gap: "12px",
    marginTop: "24px",
  },
  status: {
    display: "flex",
    justifyContent: "center",
    alignItems: "center",
    gap: "8px",
    color: "#34d399",
    marginTop: "22px",
    fontSize: "13px",
  },
  button: {
    display: "inline-block",
    padding: "13px 22px",
    background: "#0284c7",
    color: "white",
    borderRadius: "8px",
    textDecoration: "none",
    fontWeight: "bold",
    fontSize: "14px",
  },
  secondaryButton: {
    display: "inline-block",
    padding: "13px 22px",
    background: "#1e293b",
    color: "#e2e8f0",
    borderRadius: "8px",
    textDecoration: "none",
    fontSize: "14px",
    border: "1px solid #334155",
  },
};

export default Results;
