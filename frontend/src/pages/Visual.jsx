import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  Brain,
  ArrowLeft,
  Sparkles,
  Activity,
  RotateCcw,
  Upload,
  Zap,
  Loader2,
} from "lucide-react";

import MovementIllustration from "./MovementIllustration";
import { SEVEN_CLASS_LABELS, predictEegFile, validateEegFileClient } from "../services/api";
import "./Visual.css";

const movementClasses = [
  {
    name: "Left Fist",
    confidence: 87,
    description:
      "The predicted movement represents closing the left hand into a fist.",
    movement: "Left-hand fist motor imagery",
    color: "#8b5cf6",
    probabilities: [87, 4, 2, 2, 2, 2, 1],
  },
  {
    name: "Right Fist",
    confidence: 91,
    description:
      "The predicted movement represents closing the right hand into a fist.",
    movement: "Right-hand fist motor imagery",
    color: "#a855f7",
    probabilities: [3, 91, 2, 1, 1, 1, 1],
  },
  {
    name: "Both Fists",
    confidence: 89,
    description:
      "The predicted movement represents imagining both hands closing into fists.",
    movement: "Both-fists motor imagery",
    color: "#c084fc",
    probabilities: [2, 2, 89, 2, 2, 2, 1],
  },
  {
    name: "Left Hand",
    confidence: 88,
    description:
      "The predicted movement represents imagining movement of the left hand.",
    movement: "Left-hand motor imagery",
    color: "#6366f1",
    probabilities: [2, 2, 2, 88, 3, 2, 1],
  },
  {
    name: "Right Hand",
    confidence: 86,
    description:
      "The predicted movement represents imagining movement of the right hand.",
    movement: "Right-hand motor imagery",
    color: "#9333ea",
    probabilities: [2, 2, 2, 3, 86, 4, 1],
  },
  {
    name: "Both Feet",
    confidence: 85,
    description:
      "The predicted movement represents imagining movement of both feet.",
    movement: "Foot motor imagery",
    color: "#7c3aed",
    probabilities: [2, 2, 2, 3, 3, 85, 3],
  },
  {
    name: "Tongue",
    confidence: 90,
    description:
      "The predicted movement represents tongue-related motor imagery.",
    movement: "Tongue motor imagery",
    color: "#ec4899",
    probabilities: [2, 1, 1, 2, 3, 1, 90],
  },
];

function Visual() {
  const location = useLocation();
  const initialReal =
    location.state?.prediction?.status === "real_prediction"
      ? location.state.prediction
      : null;

  const [realPrediction, setRealPrediction] = useState(initialReal);
  const [selectedIndex, setSelectedIndex] = useState(() => {
    if (initialReal?.predicted_class) {
      const idx = SEVEN_CLASS_LABELS.indexOf(initialReal.predicted_class);
      return idx >= 0 ? idx : 0;
    }
    return 0;
  });
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const isRealMode = Boolean(realPrediction);
  const activeIndex = realPrediction?.predicted_class
    ? Math.max(0, SEVEN_CLASS_LABELS.indexOf(realPrediction.predicted_class))
    : selectedIndex;
  const activeMeta = movementClasses[activeIndex];
  const displayName = isRealMode ? realPrediction.predicted_class : activeMeta.name;
  const displayConfidence = isRealMode ? realPrediction.confidence : activeMeta.confidence;
  const displayProbs = isRealMode
    ? SEVEN_CLASS_LABELS.map((label) =>
        Number(realPrediction.probabilities?.[label] ?? 0)
      )
    : activeMeta.probabilities;

  const showNextPrediction = () => {
    setRealPrediction(null);
    setSelectedIndex((previous) => (previous + 1) % movementClasses.length);
  };

  const resetPrediction = () => {
    setRealPrediction(null);
    setSelectedIndex(0);
  };

  const handleRunRealEeg = async (e) => {
    e.preventDefault();
    const validationErr = validateEegFileClient(selectedFile);
    if (validationErr) {
      setError(validationErr);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const res = await predictEegFile(selectedFile);
      setRealPrediction(res);
    } catch (err) {
      setError(err.message || "Failed to classify EEG file.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="visual-page">
      <nav className="visual-navbar">
        <div className="visual-logo">
          <div className="visual-logo-icon">
            <Brain size={23} />
          </div>

          <span>NEURO-VISION</span>
        </div>

        <Link to="/dashboard" className="visual-back-link">
          <ArrowLeft size={17} />
          Dashboard
        </Link>
      </nav>

      <main className="visual-main">
        <section className="visual-heading">
          <span className="visual-eyebrow">
            <Sparkles size={15} />
            INTELLIGENT VISUAL FEEDBACK
          </span>

          <h1>Visual Output</h1>

          <p>
            Transform predicted 7-class EEG motor imagery into clear visual
            movement representations (not unrestricted imagined-image decoding).
          </p>
        </section>

        <div className="visual-demo-notice">
          <span className="demo-dot"></span>
          {isRealMode
            ? `LIVE EEG CONFORMER PREDICTION — ${realPrediction.num_trials || 1} trial(s) evaluated`
            : "DEMO MODE — Displaying simulated preview until an EEG recording is uploaded"}
        </div>

        {/* Real EDF Upload Bar */}
        <form
          onSubmit={handleRunRealEeg}
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "10px",
            alignItems: "center",
            justifyContent: "center",
            marginBottom: "22px",
          }}
        >
          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "8px",
              padding: "10px 14px",
              borderRadius: "10px",
              border: "1px dashed rgba(167, 139, 250, 0.55)",
              background: "rgba(30, 31, 68, 0.7)",
              color: "#e2e8f0",
              cursor: "pointer",
              fontSize: "13px",
            }}
          >
            <Upload size={16} />
            <span>{selectedFile ? selectedFile.name : "Upload EDF / EEG for Real Prediction"}</span>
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
            className="visual-demo-button"
            style={{ width: "auto", margin: 0, padding: "10px 18px" }}
            disabled={!selectedFile || loading}
          >
            {loading ? <Loader2 size={16} /> : <Zap size={16} />}
            {loading ? "Classifying..." : "Run EEG Conformer"}
          </button>
          {error && (
            <span style={{ color: "#fca5a5", fontSize: "13px", width: "100%", textAlign: "center" }}>
              {error}
            </span>
          )}
        </form>

        <section className="visual-result-grid">
          <div className="visual-prediction-card">
            <div className="visual-card-heading">
              <div className="visual-small-icon">
                <Activity size={20} />
              </div>

              <span>{isRealMode ? "REAL PREDICTION RESULT" : "DEMO PREDICTION RESULT"}</span>
            </div>

            <p className="visual-muted-label">Predicted EEG Class</p>

            <h2>{displayName}</h2>

            <div className="confidence-section">
              <div className="confidence-heading">
                <span>Confidence Score</span>
                <strong>{displayConfidence}%</strong>
              </div>

              <div className="confidence-track">
                <div
                  className="confidence-fill"
                  style={{
                    width: `${displayConfidence}%`,
                    background: activeMeta.color,
                  }}
                />
              </div>
            </div>

            <div className="prediction-info">
              <span className="prediction-status-dot"></span>
              <span>
                {isRealMode
                  ? `Real ${realPrediction.model || "EEG Conformer"} output`
                  : "Simulated visual preview"}
              </span>
            </div>

            <button className="visual-demo-button" onClick={showNextPrediction}>
              <Zap size={17} />
              Try Next Demo Prediction
            </button>

            <button className="visual-reset-button" onClick={resetPrediction}>
              <RotateCcw size={15} />
              Reset Demo
            </button>
          </div>

          <div className="visual-illustration-card">
            <div className="illustration-heading">
              <div>
                <span className="visual-muted-label">MOVEMENT VISUALIZATION</span>
                <h3>{displayName}</h3>
              </div>

              <span className="illustration-live-badge">
                <span></span>
                ACTIVE
              </span>
            </div>

            <div
              className="movement-visual"
              key={displayName}
              style={{
                "--movement-color": activeMeta.color,
              }}
            >
              <div className="movement-glow"></div>
              <div className="movement-energy-ring"></div>
              <MovementIllustration name={displayName} />
            </div>

            <div className="movement-caption">
              <Sparkles size={16} />
              <span>{activeMeta.movement}</span>
            </div>
          </div>
        </section>

        <section className="movement-section">
          <div className="visual-section-heading">
            <div>
              <h2>Seven EEG Movement Classes</h2>
              <p>Select a class to preview its visual representation in demo mode.</p>
            </div>

            <span className="class-count">07 CLASSES</span>
          </div>

          <div className="movement-grid">
            {movementClasses.map((item, index) => (
              <button
                key={item.name}
                className={`movement-card ${
                  activeIndex === index ? "movement-card-active" : ""
                }`}
                onClick={() => {
                  setRealPrediction(null);
                  setSelectedIndex(index);
                }}
                style={{
                  "--movement-color": item.color,
                }}
              >
                <div className="movement-card-symbol">
                  {String(index + 1).padStart(2, "0")}
                </div>

                <span>{item.name}</span>

                {activeIndex === index && (
                  <span className="selected-indicator">SELECTED</span>
                )}
              </button>
            ))}
          </div>
        </section>

        <section className="movement-explanation">
          <div className="explanation-icon">
            <Brain size={25} />
          </div>

          <div className="explanation-content">
            <span>CLASS EXPLANATION</span>
            <h3>{displayName}</h3>
            <p>{activeMeta.description}</p>
          </div>
        </section>

        <section className="probability-section">
          <div className="visual-section-heading">
            <div>
              <h2>Class Probability</h2>
              <p>
                {isRealMode
                  ? "Real 7-class EEG Conformer softmax distribution."
                  : "Simulated confidence distribution across seven classes."}
              </p>
            </div>
          </div>

          <div className="probability-list">
            {movementClasses.map((item, index) => (
              <div className="probability-row" key={item.name}>
                <span className="probability-name">{item.name}</span>

                <div className="probability-track">
                  <div
                    className="probability-fill"
                    style={{
                      width: `${displayProbs[index]}%`,
                      background: item.color,
                    }}
                  />
                </div>

                <strong>{displayProbs[index]}%</strong>
              </div>
            ))}
          </div>
        </section>

        <footer className="visual-footer">
          NEURO-VISION · EEG-Based Intelligent Interaction System
        </footer>
      </main>
    </div>
  );
}

export default Visual;
