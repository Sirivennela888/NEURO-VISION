import { Link, useLocation, useNavigate } from "react-router-dom";
import { Activity, ArrowLeft, Brain } from "lucide-react";

function Results() {
  const location = useLocation();
const navigate = useNavigate();

const feature = location.state?.feature || "prediction";
  // Temporary sample data. We will connect the trained model later.
  const prediction = {
    predicted_class: "Left Fist",
    confidence: 87,
    probabilities: {
      "Left Fist": 87,
      "Right Fist": 4,
      "Both Fists": 3,
      "Both Feet": 2,
      "Left Hand": 2,
      "Right Hand": 1,
      Tongue: 1,
    },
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
          AI-powered Motor Imagery Classification
        </p>

        <div style={styles.result}>
          <p>Predicted Movement</p>
          <h2>{prediction.predicted_class}</h2>
          <h3>{prediction.confidence}% Confidence</h3>
        </div>

        <h3>Class Probability Distribution</h3>

        {Object.entries(prediction.probabilities).map(([name, value]) => (
          <div key={name} style={styles.probability}>
            <div style={styles.label}>
              <span>{name}</span>
              <span>{value}%</span>
            </div>

            <div style={styles.barBackground}>
              <div
                style={{
                  ...styles.bar,
                  width: `${value}%`,
                }}
              />
            </div>
          </div>
        ))}
        <button
  style={styles.button}
  onClick={() => {
    const featureRoutes = {
      avatar: "/avatar",
      visual: "/visual",
      voice: "/voice",
      wheelchair: "/wheelchair",
    };

    navigate(featureRoutes[feature] || "/dashboard", {
      state: { prediction },
    });
  }}
>
  {feature === "avatar"
    ? "Launch 3D Avatar"
    : feature === "visual"
    ? "View Visual Output"
    : feature === "voice"
    ? "Launch Voice Communication"
    : feature === "wheelchair"
    ? "Launch Wheelchair Simulation"
    : "Back to Dashboard"}
</button>

        <div style={styles.status}>
          <Activity size={18} />
          Sample prediction – model integration pending
        </div>

        <Link to="/upload" style={styles.button}>
          Upload Another EEG File
        </Link>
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
    fontFamily: "Arial",
  },
  back: {
    display: "flex",
    alignItems: "center",
    gap: "8px",
    color: "#38bdf8",
    textDecoration: "none",
  },
  card: {
    maxWidth: "600px",
    margin: "40px auto",
    padding: "35px",
    background: "#111a36",
    borderRadius: "15px",
    textAlign: "center",
  },
  subtitle: {
    color: "#94a3b8",
  },
  result: {
    background: "#172554",
    padding: "20px",
    borderRadius: "12px",
    margin: "25px 0",
  },
  probability: {
    margin: "18px 0",
    textAlign: "left",
  },
  label: {
    display: "flex",
    justifyContent: "space-between",
    marginBottom: "7px",
  },
  barBackground: {
    height: "9px",
    background: "#334155",
    borderRadius: "10px",
    overflow: "hidden",
  },
  bar: {
    height: "100%",
    background: "#38bdf8",
    borderRadius: "10px",
  },
  status: {
    display: "flex",
    justifyContent: "center",
    alignItems: "center",
    gap: "8px",
    color: "#fbbf24",
    margin: "25px 0",
    fontSize: "13px",
  },
  button: {
    display: "inline-block",
    padding: "13px 22px",
    background: "#0284c7",
    color: "white",
    borderRadius: "8px",
    textDecoration: "none",
  },
};

export default Results;