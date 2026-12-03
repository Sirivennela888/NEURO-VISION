import { useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  Activity,
  ArrowLeft,
  Brain,
  Play,
  Pause,
  Square,
  RotateCcw,
  Volume2,
  AudioLines,
} from "lucide-react";
import "./Voice.css";



function Voice() {
  const location = useLocation();
  const prediction = location.state?.prediction;

  const [status, setStatus] = useState("idle");
  const [speechError, setSpeechError] = useState("");
  const utteranceRef = useRef(null);

  const predictedClass = prediction?.predicted_class || "Unknown";
  const rawConfidence = Number(prediction?.confidence) || 0;
  const confidence = rawConfidence <= 1
    ? rawConfidence * 100
    : rawConfidence;

  const probabilities = prediction?.probabilities || {};

  const classMessages = {
  "Left Fist": "Left fist motor imagery detected.",
  "Right Fist": "Right fist motor imagery detected.",
  "Both Fists": "Both fists motor imagery detected.",
  "Both Feet": "Both feet motor imagery detected.",
  "Left Hand": "Left hand motor imagery detected.",
  "Right Hand": "Right hand motor imagery detected.",
  Tongue: "Tongue motor imagery detected.",
};

const classMessage =
  classMessages[predictedClass] ||
  `${predictedClass} motor imagery detected.`;

const message =
  `${classMessage} ` +
  `The model confidence is ${confidence.toFixed(0)} percent.`;

  const speakMessage = () => {
    if (!("speechSynthesis" in window)) {
      setSpeechError("Speech synthesis is not supported in this browser.");
      return;
    }

    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(message);
    utterance.lang = "en-IN";
    utterance.rate = 0.9;
    utterance.pitch = 1;

    utterance.onstart = () => {
      setStatus("speaking");
      setSpeechError("");
    };

    utterance.onend = () => {
      setStatus("finished");
    };

    utterance.onerror = (event) => {
      if (event.error !== "canceled" && event.error !== "interrupted") {
        setSpeechError("Unable to play the voice message. Please try again.");
        setStatus("idle");
      }
    };

    utteranceRef.current = utterance;
    window.speechSynthesis.speak(utterance);
  };

  const handlePlay = () => {
    if (status === "paused") {
      window.speechSynthesis.resume();
      setStatus("speaking");
    } else {
      speakMessage();
    }
  };

  const handlePause = () => {
    if (status === "speaking") {
      window.speechSynthesis.pause();
      setStatus("paused");
    }
  };

  const handleStop = () => {
    window.speechSynthesis?.cancel();
    utteranceRef.current = null;
    setStatus("idle");
    setSpeechError("");
  };

  const handleReplay = () => {
    speakMessage();
  };

  useEffect(() => {
    return () => {
      window.speechSynthesis?.cancel();
    };
  }, []);
  if (
    !prediction ||
    prediction.success !== true ||
    !prediction.predicted_class
  ) {
    return (
      <main className="voice-page">
        <section className="voice-container">
          <h1>No EEG Prediction Available</h1>

          <p>
            Please upload an EEG recording and complete model prediction first.
          </p>

          <Link to="/dashboard" className="voice-back">
            <ArrowLeft size={18} />
            Back to Dashboard
          </Link>
        </section>
      </main>
    );
  }

  return (
    <main className="voice-page">
      <Link to="/dashboard" className="voice-back">
        <ArrowLeft size={18} />
        Back to Dashboard
      </Link>

      <section className="voice-container">
        <header className="voice-heading">
          <div className="voice-heading-icon">
            <Volume2 size={30} />
          </div>

          <p className="voice-eyebrow">NEURO-VISION / ASSISTIVE MODE</p>
          <h1>Voice Communication</h1>
          <p className="voice-subtitle">
            Convert your EEG motor imagery prediction into a spoken message.
          </p>
        </header>

        <section className="voice-result-card">
          <div className="voice-card-top">
            <div className="voice-section-icon">
              <Brain size={21} />
            </div>
            <span>EEG PREDICTION</span>
            <span className="voice-sample-tag">
              {prediction.model || "EEG CONFORMER"}
            </span>
          </div>

          <p className="voice-result-label">Predicted Class</p>
          <h2>{predictedClass}</h2>

          <div className="voice-confidence">
            <div className="voice-confidence-label">
              <span>Model Confidence</span>
              <strong>{confidence.toFixed(0)}%</strong>
            </div>

            <div
              className="voice-progress-track"
              role="progressbar"
              aria-label="Prediction confidence"
              aria-valuenow={confidence}
              aria-valuemin="0"
              aria-valuemax="100"
            >
              <div
                className="voice-progress-fill"
                style={{ width: `${Math.min(100, Math.max(0, confidence))}%` }}
              />
            </div>
          </div>
        </section>

        <section className="voice-message-card">
          <div className="voice-card-top">
            <div className="voice-section-icon">
              <AudioLines size={21} />
            </div>
            <span>VOICE OUTPUT</span>
          </div>

          <p className="voice-message-label">Message to be spoken</p>
          <p className="voice-message-text">{message}</p>

          <div className="voice-status" aria-live="polite">
            <span
              className={`voice-status-dot ${status === "speaking" ? "active" : ""}`}
            />
            {status === "speaking"
              ? "Speaking..."
              : status === "paused"
              ? "Voice paused"
              : status === "finished"
              ? "Playback completed"
              : "Ready to speak"}
          </div>

          {speechError && (
            <p className="voice-error" role="alert">{speechError}</p>
          )}

          <div className="voice-controls">
            <button
              className="voice-control-button voice-play"
              onClick={handlePlay}
              disabled={status === "speaking"}
            >
              <Play size={18} />
              Play
            </button>

            <button
              className="voice-control-button"
              onClick={handlePause}
              disabled={status !== "speaking"}
            >
              <Pause size={18} />
              Pause
            </button>

            <button
              className="voice-control-button"
              onClick={handleStop}
              disabled={status === "idle"}
            >
              <Square size={17} />
              Stop
            </button>

            <button
              className="voice-control-button"
              onClick={handleReplay}
            >
              <RotateCcw size={18} />
              Replay
            </button>
          </div>
        </section>

        <section className="voice-probability-card">
          <div className="voice-card-top">
            <div className="voice-section-icon">
              <Activity size={21} />
            </div>
            <span>CLASS PROBABILITIES</span>
          </div>
          {Object.entries(probabilities).map(([name, value]) => {
            const percentage = Number(value) <= 1
              ? Number(value) * 100
              : Number(value);

            return (
            <div className="voice-probability-row" key={name}>
              <div className="voice-probability-label">
                <span>{name}</span>
                <strong>{percentage.toFixed(1)}%</strong>
              </div>

              <div className="voice-probability-track">
                <div
                  className={`voice-probability-fill ${
                    name === predictedClass ? "selected" : ""
                  }`}
                  style={{
                    width: `${Math.min(100, Math.max(0, percentage))}%`,
                  }}
                />
              </div>
            </div>
            );
  })}
        </section>

        <p className="voice-note">
          <Activity size={16} />
          Voice output uses predefined messages for the model's predicted class.
          It does not decode natural speech.
        </p>
          
          

        <p className="voice-footer">
          NEURO-VISION | EEG-Based Intelligent Interaction System
        </p>
      </section>
    </main>
  );
}

export default Voice;
