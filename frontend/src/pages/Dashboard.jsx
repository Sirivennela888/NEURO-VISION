
import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  UserRound,
  Volume2,
  Accessibility,
  Image,
  Activity,
  LogOut,
  Brain,
  ArrowRight,
  Sparkles,
} from "lucide-react";
import { getModelStatus } from "../services/api";
import { clearDemoSession } from "../utils/demoSession";
import "./Dashboard.css";

function Dashboard() {
  const navigate = useNavigate();
  const [modelStatus, setModelStatus] = useState(null);
  const [statusLoading, setStatusLoading] = useState(true);
  const [statusError, setStatusError] = useState(false);

  const checkModelStatus = useCallback(() => {
    setStatusLoading(true);
    setStatusError(false);
    return getModelStatus()
      .then((data) => {
        setModelStatus(data);
        setStatusError(false);
      })
      .catch(() => {
        setModelStatus(null);
        setStatusError(true);
      })
      .finally(() => {
        setStatusLoading(false);
      });
  }, []);

  useEffect(() => {
    let active = true;
    getModelStatus()
      .then((data) => {
        if (!active) return;
        setModelStatus(data);
        setStatusError(false);
      })
      .catch(() => {
        if (!active) return;
        setModelStatus(null);
        setStatusError(true);
      })
      .finally(() => {
        if (active) setStatusLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleLogout = () => {
    clearDemoSession();
    navigate("/login", { replace: true });
  };
  const features = [
    {
      title: "EEG Prediction",
      description: "Explore brain signals and prediction confidence.",
      icon: <Activity size={27} />,
      path: "/upload/prediction",
      color: "#8b5cf6",
      tag: "PREDICTION",
    },
    {
      title: "3D Avatar",
      description: "Experience animated movement through EEG.",
      icon: <UserRound size={27} />,
      path: "/upload/avatar",
      color: "#a855f7",
      tag: "AVATAR",
    },
    {
      title: "Visual Output",
      description: "Transform predictions into visual symbols.",
      icon: <Image size={27} />,
      path: "/upload/visual",
      color: "#c084fc",
      tag: "VISUAL",
    },
    {
      title: "Voice Communication",
      description: "Convert predicted classes into spoken messages.",
      icon: <Volume2 size={27} />,
      path: "/upload/voice",
      color: "#7c3aed",
      tag: "VOICE",
    },
  ];

  return (
    <div className="dashboard">
      <nav className="dash-navbar">
        <div className="dash-logo">
          <div className="logo-icon">
            <Brain size={23} />
          </div>
          <span>NEURO-VISION</span>
        </div>

        <button type="button" onClick={handleLogout} className="logout-link">
          <LogOut size={17} />
          Logout
        </button>
      </nav>

      <main className="dashboard-main">
        <div className="welcome-text">
          <span className="welcome-label">
            <Sparkles size={14} /> INTELLIGENT ASSISTIVE TECHNOLOGY
          </span>

          <h1>Welcome to NEURO-VISION</h1>

          <p>
            A smarter way to interact with the world through brain signals.
          </p>
        </div>

        <section className="engine-panel">
          <div className="engine-icon">
            <Brain size={32} />
          </div>

          <span className="engine-label">COMMON CLASSIFICATION ENGINE</span>

          <h2>Unified 7-Class EEG Conformer</h2>

          <p>
            One intelligent engine powering multiple interaction modes.
          </p>

          <div className="engine-status">
            <span className="status-dot"></span>
            <span>
              {modelStatus?.model_loaded
                ? `EEG Conformer Active · ${modelStatus.num_classes} Classes (${modelStatus.expected_input?.n_channels}ch × ${modelStatus.expected_input?.n_samples} @ ${modelStatus.expected_input?.sampling_rate_hz}Hz)`
                : statusLoading
                ? "Checking 7-Class EEG Conformer status..."
                : statusError
                ? "Hosted backend may be waking up (~30–60s). Wait briefly and retry — the app is not necessarily broken."
                : "Checking 7-Class EEG Conformer status..."}
            </span>
            {statusError && (
              <button
                type="button"
                className="engine-retry-btn"
                onClick={checkModelStatus}
                disabled={statusLoading}
              >
                Retry
              </button>
            )}
          </div>

          <div className="engine-actions">
            <Link to="/prediction-dashboard" className="engine-dashboard-link">
              Open EEG Prediction &amp; History Dashboard <ArrowRight size={15} />
            </Link>
          </div>
        </section>

        <div className="section-title">
          <div>
            <h2>Choose Your Experience</h2>
            <p>Select an interaction mode to continue.</p>
          </div>
        </div>

        <div className="feature-grid">
          {features.map((item) => (
            <Link
              to={item.path}
              className="feature-card"
              key={item.title}
              style={{ "--feature-color": item.color }}
            >
              <div className="feature-top">
                <div className="feature-icon">
                  {item.icon}
                </div>
                <span className="feature-tag">{item.tag}</span>
              </div>

              <h3>{item.title}</h3>
              <p>{item.description}</p>

              <div className="feature-action">
                Explore feature <ArrowRight size={16} />
              </div>
            </Link>
          ))}
        </div>

        <Link to="/wheelchair" className="wheelchair-card">
          <div className="wheelchair-icon">
            <Accessibility size={30} />
          </div>

          <div className="wheelchair-content">
            <span className="wheelchair-label">INDEPENDENT SIMULATOR</span>
            <h3>Wheelchair Assistance</h3>
            <p>
              Explore the virtual wheelchair simulator with built-in controls.
            </p>
          </div>

          <div className="wheelchair-arrow">
            <ArrowRight size={21} />
          </div>
        </Link>

        <footer className="dashboard-footer">
          NEURO-VISION · EEG-Based Intelligent Interaction System
        </footer>
      </main>
    </div>
  );
}

export default Dashboard;
