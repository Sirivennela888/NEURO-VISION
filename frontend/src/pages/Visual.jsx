import { useState } from "react";
import { Link } from "react-router-dom";

import {
  Brain,
  ArrowLeft,
  Sparkles,
  Activity,
  RotateCcw,
  Zap,
} from "lucide-react";

import MovementIllustration from "./MovementIllustration";
import "./Visual.css";

const movementClasses = [
  {
    name: "Left Fist",
    confidence: 87,
    description:
      "The predicted movement represents closing the left hand into a fist.",
    movement: "Left-hand motor imagery",
    color: "#8b5cf6",
    probabilities: [87, 4, 2, 3, 2, 1, 1],
  },
  {
    name: "Right Fist",
    confidence: 91,
    description:
      "The predicted movement represents closing the right hand into a fist.",
    movement: "Right-hand motor imagery",
    color: "#a855f7",
    probabilities: [3, 91, 2, 1, 1, 1, 1],
  },
  {
    name: "Both Fists",
    confidence: 89,
    description:
      "The predicted movement represents imagining both hands closing into fists.",
    movement: "Both-hands motor imagery",
    color: "#c084fc",
    probabilities: [2, 2, 89, 2, 2, 2, 1],
  },
  {
    name: "Both Feet",
    confidence: 85,
    description:
      "The predicted movement represents imagining movement of both feet.",
    movement: "Foot motor imagery",
    color: "#7c3aed",
    probabilities: [2, 2, 2, 85, 3, 3, 1],
  },
  {
    name: "Left Hand",
    confidence: 88,
    description:
      "The predicted movement represents imagining movement of the left hand.",
    movement: "Left-hand motor imagery",
    color: "#6366f1",
    probabilities: [2, 2, 2, 2, 88, 3, 1],
  },
  {
    name: "Right Hand",
    confidence: 86,
    description:
      "The predicted movement represents imagining movement of the right hand.",
    movement: "Right-hand motor imagery",
    color: "#9333ea",
    probabilities: [2, 2, 2, 2, 3, 86, 1],
  },
  {
    name: "Tongue",
    confidence: 90,
    description:
      "The predicted movement represents tongue-related motor imagery.",
    movement: "Tongue motor imagery",
    color: "#ec4899",
    probabilities: [2, 1, 1, 1, 2, 3, 90],
  },
];

function Visual() {
  const [selectedIndex, setSelectedIndex] = useState(0);

  const selected = movementClasses[selectedIndex];

  const showNextPrediction = () => {
    setSelectedIndex(
      (previous) => (previous + 1) % movementClasses.length
    );
  };

  const resetPrediction = () => {
    setSelectedIndex(0);
  };

  return (
    <div className="visual-page">

      {/* Navigation */}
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

        {/* Page Heading */}
        <section className="visual-heading">
          <span className="visual-eyebrow">
            <Sparkles size={15} />
            INTELLIGENT VISUAL FEEDBACK
          </span>

          <h1>Visual Output</h1>

          <p>
            Transform predicted EEG motor imagery classes into
            meaningful visual representations.
          </p>
        </section>

        {/* Demo Notice */}
        <div className="visual-demo-notice">
          <span className="demo-dot"></span>
          DEMO MODE — Displaying simulated prediction data
        </div>

        {/* Prediction and Visualization */}
        <section className="visual-result-grid">

          {/* Prediction Card */}
          <div className="visual-prediction-card">

            <div className="visual-card-heading">
              <div className="visual-small-icon">
                <Activity size={20} />
              </div>

              <span>PREDICTION RESULT</span>
            </div>

            <p className="visual-muted-label">
              Predicted EEG Class
            </p>

            <h2>{selected.name}</h2>

            {/* Confidence */}
            <div className="confidence-section">
              <div className="confidence-heading">
                <span>Confidence Score</span>

                <strong>{selected.confidence}%</strong>
              </div>

              <div className="confidence-track">
                <div
                  className="confidence-fill"
                  style={{
                    width: `${selected.confidence}%`,
                    background: selected.color,
                  }}
                />
              </div>
            </div>

            {/* Status */}
            <div className="prediction-info">
              <span className="prediction-status-dot"></span>
              <span>Prediction displayed successfully</span>
            </div>

            {/* Next Demo */}
            <button
              className="visual-demo-button"
              onClick={showNextPrediction}
            >
              <Zap size={17} />
              Try Next Demo Prediction
            </button>

            {/* Reset */}
            <button
              className="visual-reset-button"
              onClick={resetPrediction}
            >
              <RotateCcw size={15} />
              Reset Demo
            </button>

          </div>

          {/* Cartoon Movement Visualization */}
          <div className="visual-illustration-card">

            <div className="illustration-heading">
              <div>
                <span className="visual-muted-label">
                  CARTOON MOVEMENT VISUALIZATION
                </span>

                <h3>{selected.name}</h3>
              </div>

              <span className="illustration-live-badge">
                <span></span>
                ACTIVE
              </span>
            </div>

            {/* Animated Illustration */}
            <div
              className="movement-visual"
              key={selected.name}
              style={{
                "--movement-color": selected.color,
              }}
            >
              <div className="movement-glow"></div>

              <div className="movement-energy-ring"></div>

              <MovementIllustration name={selected.name} />

            </div>

            {/* Caption */}
            <div className="movement-caption">
              <Sparkles size={16} />
              <span>{selected.movement}</span>
            </div>

          </div>

        </section>

        {/* Seven Movement Classes */}
        <section className="movement-section">

          <div className="visual-section-heading">
            <div>
              <h2>Seven EEG Movement Classes</h2>

              <p>
                Select a class to explore its visual representation.
              </p>
            </div>

            <span className="class-count">
              07 CLASSES
            </span>
          </div>

          <div className="movement-grid">

            {movementClasses.map((item, index) => (
              <button
                key={item.name}
                className={`movement-card ${
                  selectedIndex === index
                    ? "movement-card-active"
                    : ""
                }`}
                onClick={() => setSelectedIndex(index)}
                style={{
                  "--movement-color": item.color,
                }}
              >

                <div className="movement-card-symbol">
                  {String(index + 1).padStart(2, "0")}
                </div>

                <span>{item.name}</span>

                {selectedIndex === index && (
                  <span className="selected-indicator">
                    SELECTED
                  </span>
                )}

              </button>
            ))}

          </div>
        </section>

        {/* Class Explanation */}
        <section className="movement-explanation">

          <div className="explanation-icon">
            <Brain size={25} />
          </div>

          <div className="explanation-content">
            <span>CLASS EXPLANATION</span>

            <h3>{selected.name}</h3>

            <p>{selected.description}</p>
          </div>

        </section>

        {/* Probability Distribution */}
        <section className="probability-section">

          <div className="visual-section-heading">
            <div>
              <h2>Class Probability</h2>

              <p>
                Simulated confidence distribution across seven classes.
              </p>
            </div>
          </div>

          <div className="probability-list">

            {movementClasses.map((item, index) => (
              <div
                className="probability-row"
                key={item.name}
              >
                <span className="probability-name">
                  {item.name}
                </span>

                <div className="probability-track">
                  <div
                    className="probability-fill"
                    style={{
                      width: `${selected.probabilities[index]}%`,
                      background: item.color,
                    }}
                  />
                </div>

                <strong>
                  {selected.probabilities[index]}%
                </strong>
              </div>
            ))}

          </div>
        </section>

        {/* Footer */}
        <footer className="visual-footer">
          NEURO-VISION · EEG-Based Intelligent Interaction System
        </footer>

      </main>
    </div>
  );
}

export default Visual;