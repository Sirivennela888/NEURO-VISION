import "./EEGUpload.css";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  Upload,
  File,
  ArrowLeft,
  Brain,
  CheckCircle,
  Activity,
  AlertCircle,
} from "lucide-react";
import { predictEegFile, validateEegFileClient } from "../services/api";

function EEGUpload() {
  const [file, setFile] = useState(null);
  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState("");

  const navigate = useNavigate();
  const { feature } = useParams();

  const handleFileSelect = (selected) => {
    setFile(selected);
    setError("");
  };

  const handleUpload = async (e) => {
    e.preventDefault();

    const validationError = validateEegFileClient(file);
    if (validationError) {
      setError(validationError);
      return;
    }

    setProcessing(true);
    setError("");

    try {
      const prediction = await predictEegFile(file);
      navigate("/results", {
        state: {
          feature: feature || "prediction",
          prediction,
          filename: file.name,
        },
      });
    } catch (err) {
      setError(err.message || "Failed to classify EEG recording.");
    } finally {
      setProcessing(false);
    }
  };

  return (
    <div className="upload-page">
      <Link to="/dashboard" className="upload-back">
        <ArrowLeft size={18} />
        Back to Dashboard
      </Link>

      <div className="upload-heading">
        <div className="upload-icon">
          <Brain size={30} />
        </div>

        <h1>EEG Data Upload</h1>

        <p>
          Upload your EEG recording to run 7-class EEG Conformer analysis.
        </p>
      </div>

      <div className="upload-card">
        <div className="upload-card-heading">
          <Activity size={21} />
          <h2>Upload EEG Recording</h2>
        </div>

        <p className="upload-description">
          Select an EDF, MAT, CSV, or FIF recording for event-locked motor-imagery classification.
        </p>

        <form onSubmit={handleUpload}>
          <label className="upload-box">
            <div className="upload-symbol">
              <Upload size={35} />
            </div>

            <h3>{file ? "File Selected" : "Choose an EEG File"}</h3>

            <p>
              {file
                ? "Your file is ready for real EEG Conformer inference."
                : "Click here to browse files from your device."}
            </p>

            <span className="browse-button">Browse Files</span>

            <input
              type="file"
              accept=".edf,.mat,.csv,.fif"
              onChange={(e) => handleFileSelect(e.target.files?.[0] || null)}
              required
            />
          </label>

          <div className="format-info">
            Supported formats: EDF, MAT, CSV, FIF · 22 canonical EEG channels · 128 Hz · 4–40 Hz
          </div>

          {file && (
            <div className="selected-file">
              <File size={22} />

              <div>
                <strong>{file.name}</strong>
                <span>{(file.size / (1024 * 1024)).toFixed(2)} MB</span>
              </div>

              <CheckCircle size={20} className="file-check" />
            </div>
          )}

          {error && (
            <div
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: "10px",
                marginTop: "16px",
                padding: "12px 14px",
                borderRadius: "10px",
                background: "rgba(239, 68, 68, 0.16)",
                border: "1px solid rgba(248, 113, 113, 0.45)",
                color: "#fecaca",
                fontSize: "13px",
                textAlign: "left",
              }}
            >
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: "1px" }} />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            className="upload-submit"
            disabled={!file || processing}
          >
            {processing
              ? "Extracting Trials & Running Conformer..."
              : "Launch EEG Analysis"}
          </button>
        </form>

        <div className="upload-note">
          <Brain size={17} />
          <span>
            Real classification powered by FastAPI + 7-Class EEGConformerLite.
          </span>
        </div>
      </div>

      <p className="upload-footer">
        NEURO-VISION | EEG-Based Intelligent Interaction System
      </p>
    </div>
  );
}

export default EEGUpload;
