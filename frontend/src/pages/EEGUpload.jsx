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
} from "lucide-react";

function EEGUpload() {
  const [file, setFile] = useState(null);
  const [processing, setProcessing] = useState(false);

  const navigate = useNavigate();
  const { feature } = useParams();

  const handleUpload = (e) => {
    e.preventDefault();

    if (!file) return;

    setProcessing(true);

    // Frontend demonstration only
 setTimeout(() => {
  navigate("/results", {
    state: { feature }
  });
}, 1500);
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
          Upload your EEG recording to begin neural signal analysis.
        </p>
      </div>

      <div className="upload-card">
        <div className="upload-card-heading">
          <Activity size={21} />
          <h2>Upload EEG Recording</h2>
        </div>

        <p className="upload-description">
          Select your EEG dataset for motor imagery classification.
        </p>

        <form onSubmit={handleUpload}>
          <label className="upload-box">
            <div className="upload-symbol">
              <Upload size={35} />
            </div>

            <h3>
              {file ? "File Selected" : "Choose an EEG File"}
            </h3>

            <p>
              {file
                ? "Your file is ready for processing."
                : "Click here to browse files from your device."}
            </p>

            <span className="browse-button">
              Browse Files
            </span>

            <input
              type="file"
              accept=".edf,.mat,.csv,.fif"
              onChange={(e) => setFile(e.target.files[0] || null)}
              required
            />
          </label>

          <div className="format-info">
            Supported formats: EDF, MAT, CSV, FIF
          </div>

          {file && (
            <div className="selected-file">
              <File size={22} />

              <div>
                <strong>{file.name}</strong>
                <span>
                  {(file.size / (1024 * 1024)).toFixed(2)} MB
                </span>
              </div>

              <CheckCircle size={20} className="file-check" />
            </div>
          )}

          <button
            type="submit"
            className="upload-submit"
            disabled={!file || processing}
          >
            {processing ? "Processing..." : "Continue to Analysis"}
          </button>
        </form>

        <div className="upload-note">
          <Brain size={17} />
          <span>
            EEG analysis will be performed using the NEURO-VISION system.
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