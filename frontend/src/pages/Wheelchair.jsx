import { useMemo, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { ArrowLeft, Brain, Loader2, Play, ShieldAlert, Upload } from "lucide-react";
import WheelchairAssistance from "../components/wheelchair/WheelchairAssistance";
import { isValidConfidence } from "../components/wheelchair/commandDecoder";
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
  const [selectedTrialKey, setSelectedTrialKey] = useState("summary");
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
    setLivePrediction(null);
    setSelectedTrialKey("summary");
    setPredictionRunId((id) => id + 1);
    try {
      const result = await predictEegFile(selectedFile);
      setLivePrediction(result);
      setSelectedTrialKey("summary");
      setPredictionRunId((id) => id + 1);
    } catch (err) {
      setLivePrediction(null);
      setSelectedTrialKey("summary");
      setPredictionRunId((id) => id + 1);
      setError(err.message || "Failed to classify EEG recording.");
    } finally {
      setLoading(false);
    }
  };

  const trials = useMemo(
    () =>
      Array.isArray(livePrediction?.trial_results)
        ? livePrediction.trial_results
        : [],
    [livePrediction]
  );

  const selectedPrediction = useMemo(() => {
    if (!livePrediction || livePrediction.status !== "real_prediction") {
      return null;
    }
    if (selectedTrialKey === "summary" || trials.length === 0) {
      return {
        ...livePrediction,
        trialCode: `Whole Recording Mean (${livePrediction.num_trials || trials.length || 1} trial(s))`,
        epochMeta: "128 Hz · 4–40 Hz · Mean Softmax",
      };
    }
    const trial = trials.find((t) => String(t.trial_index) === String(selectedTrialKey));
    if (!trial || !trial.predicted_class || !isValidConfidence(trial.confidence)) {
      return {
        status: "invalid_trial",
        predicted_class: "",
        confidence: 0,
        probabilities: {},
        trialCode: "Unavailable trial result",
        epochMeta: "Missing trial prediction — safe STOP",
      };
    }
    return {
      status: "real_prediction",
      predicted_class: trial.predicted_class,
      confidence: Number(trial.confidence),
      probabilities: trial.probabilities || {},
      history_id: `${livePrediction.history_id || "run"}-t${trial.trial_index}`,
      trialCode: `Trial #${trial.trial_index} (${trial.event_code || "MI"} @ ${trial.onset_sec ?? 0}s)`,
      epochMeta: "128 Hz · 4–40 Hz · 4.0s Real Trial Epoch",
    };
  }, [livePrediction, selectedTrialKey, trials]);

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

          {livePrediction?.status === "real_prediction" && (
            <div
              style={{
                width: "100%",
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "10px",
                paddingTop: "10px",
                borderTop: "1px solid rgba(167, 139, 250, 0.22)",
                color: "#e2e8f0",
                fontSize: "13px",
              }}
            >
              <span>
                <strong>Selected EEG Input:</strong>{" "}
                {selectedPrediction?.predicted_class || "Invalid"} (
                {selectedPrediction?.confidence ?? 0}%) ·{" "}
                {selectedPrediction?.trialCode}
              </span>

              {trials.length > 0 && (
                <label style={{ display: "inline-flex", alignItems: "center", gap: "8px" }}>
                  <span>Evaluate Trial:</span>
                  <select
                    aria-label="Select EEG Trial for Wheelchair"
                    value={selectedTrialKey}
                    onChange={(e) => setSelectedTrialKey(e.target.value)}
                    style={{
                      padding: "6px 10px",
                      borderRadius: "8px",
                      border: "1px solid rgba(167, 139, 250, 0.45)",
                      background: "#0f172a",
                      color: "#f8fafc",
                      fontSize: "12.5px",
                    }}
                  >
                    <option value="summary">
                      Whole Recording Mean — {livePrediction.predicted_class} (
                      {livePrediction.confidence}%)
                    </option>
                    {trials.map((t) => (
                      <option key={t.trial_index} value={String(t.trial_index)}>
                        Trial #{t.trial_index} ({t.event_code || "MI"} @ {t.onset_sec ?? 0}s) —{" "}
                        {t.predicted_class || "Unavailable"} (
                        {isValidConfidence(t.confidence) ? `${t.confidence}%` : "Unavailable"})
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>
          )}
        </div>

        <WheelchairAssistance
          key={`wc-${predictionRunId}-${selectedTrialKey}-${livePrediction?.history_id || passedPrediction?.history_id || "init"}`}
          initialPrediction={selectedPrediction}
        />
      </main>

      <footer className="wheelchair-footer">
        NEURO-VISION · Virtual Wheelchair Assistance Simulation (No Hardware Control)
      </footer>
    </div>
  );
}

export default Wheelchair;
