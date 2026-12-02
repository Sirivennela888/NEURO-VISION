import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { ArrowLeft, Brain, Loader2, Play, ShieldAlert, Upload } from "lucide-react";
import WheelchairAssistance from "../components/wheelchair/WheelchairAssistance";
import { predictEegFile, validateEegFileClient } from "../services/api";
import "./Wheelchair.css";

function Wheelchair() {
  const location = useLocation();
  const passedPrediction =
    location.state?.prediction?.status === "real_prediction"
      ? location.state.prediction
      : null;

  const [selectedFile, setSelectedFile] = useState(null);
  const [livePrediction, setLivePrediction] = useState(passedPrediction);
  const [predictionRunId, setPredictionRunId] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleRunEeg = async (e) => {
    e.preventDefault();
    const validationErr = validateEegFileClient(selectedFile);
    if (validationErr) {
      setError(validationErr);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const result = await predictEegFile(selectedFile);
      setLivePrediction(result);
      setPredictionRunId((id) => id + 1);
    } catch (err) {
      setError(err.message || "Failed to classify EEG recording.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="wheelchair-page">
      <nav className="wheelchair-navbar">
        <div className="wheelchair-logo">
          <div className="wheelchair-logo-icon">
            <Brain size={23} />
          </div>
          <span>NEURO-VISION</span>
        </div>

        <Link to="/dashboard" className="wheelchair-back-link">
          <ArrowLeft size={17} />
          Dashboard
        </Link>
      </nav>

      <main className="wheelchair-main">
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "12px",
            marginBottom: "18px",
            padding: "14px 18px",
            borderRadius: "14px",
            background: "rgba(20, 26, 58, 0.9)",
            border: "1px solid rgba(167, 139, 250, 0.28)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "10px", fontSize: "13px", color: "#fde68a" }}>
            <ShieldAlert size={18} />
            <span>
              <strong>VIRTUAL SIMULATION ONLY:</strong> No physical wheelchair hardware is
              connected or commanded.
            </span>
          </div>

          <form
            onSubmit={handleRunEeg}
            style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "10px" }}
          >
            <label
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "8px",
                padding: "9px 13px",
                borderRadius: "9px",
                border: "1px dashed rgba(167, 139, 250, 0.55)",
                background: "rgba(167, 139, 250, 0.08)",
                color: "#e2e8f0",
                cursor: "pointer",
                fontSize: "13px",
              }}
            >
              <Upload size={15} />
              <span>{selectedFile ? selectedFile.name : "Select EDF / EEG file"}</span>
              <input
                type="file"
                accept=".edf,.mat,.csv,.fif"
                style={{ display: "none" }}
                onChange={(e) => {
                  setSelectedFile(e.target.files?.[0] || null);
                  setError("");
                }}
              />
            </label>

            <button
              type="submit"
              disabled={!selectedFile || loading}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "7px",
                padding: "9px 16px",
                borderRadius: "9px",
                border: "none",
                background: "linear-gradient(120deg, #a78bfa, #7542c9)",
                color: "#fff",
                fontWeight: 700,
                fontSize: "13px",
                cursor: !selectedFile || loading ? "not-allowed" : "pointer",
                opacity: !selectedFile || loading ? 0.6 : 1,
              }}
            >
              {loading ? <Loader2 size={15} /> : <Play size={15} />}
              {loading ? "Classifying..." : "Run Real EEG"}
            </button>
          </form>

          {error && (
            <div style={{ width: "100%", color: "#fecaca", fontSize: "13px" }}>{error}</div>
          )}
        </div>

        <WheelchairAssistance
          key={`wc-${predictionRunId}-${livePrediction?.history_id || passedPrediction?.history_id || "init"}`}
          initialPrediction={livePrediction || passedPrediction}
        />
      </main>

      <footer className="wheelchair-footer">
        NEURO-VISION · Virtual Wheelchair Assistance Simulation (No Hardware Control)
      </footer>
    </div>
  );
}

export default Wheelchair;
