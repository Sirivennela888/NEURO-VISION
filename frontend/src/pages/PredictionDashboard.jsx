import { useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  BarChart3,
  Brain,
  CheckCircle2,
  Clock,
  FileUp,
  GitCompare,
  History,
  Layers,
  Trash2,
  Upload,
} from "lucide-react";
import {
  clearPredictionHistory,
  getHistoryDetail,
  getModelStatus,
  getPredictionHistory,
  predictEegFile,
  SEVEN_CLASS_LABELS,
  validateEegFileClient,
} from "../services/api";
import "./PredictionDashboard.css";

const CHANNEL_COLORS = {
  FZ: "#38bdf8",
  C3: "#a855f7",
  CZ: "#22d3ee",
  C4: "#f472b6",
};

function formatTimestamp(isoString) {
  if (!isoString) return "Just now";
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) return String(isoString);
  return dt.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function buildPolylinePoints(samples, width, rowTop, rowHeight) {
  if (!Array.isArray(samples) || samples.length < 2) return "";
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let i = 0; i < samples.length; i += 1) {
    const v = Number(samples[i]);
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }
  const absPeak = Math.max(Math.abs(minVal), Math.abs(maxVal), 1e-3);
  const midY = rowTop + rowHeight / 2;
  const amplitudePx = rowHeight * 0.38;

  const stepX = width / (samples.length - 1);
  const parts = new Array(samples.length);
  for (let i = 0; i < samples.length; i += 1) {
    const x = (i * stepX).toFixed(1);
    const norm = Number(samples[i]) / absPeak;
    const y = (midY - norm * amplitudePx).toFixed(1);
    parts[i] = `${x},${y}`;
  }
  return parts.join(" ");
}

function computePeakAmplitude(samples) {
  if (!Array.isArray(samples) || samples.length === 0) return 0;
  let maxAbs = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const v = Math.abs(Number(samples[i]));
    if (v > maxAbs) maxAbs = v;
  }
  return maxAbs;
}

function WaveformChart({ waveform, visibleChannels, onToggleChannel }) {
  if (!waveform || !waveform.traces) {
    return (
      <div className="pd-empty-panel">
        <Activity size={24} />
        <p>No EEG waveform preview attached to this record.</p>
      </div>
    );
  }

  const allChannels = waveform.channels || Object.keys(waveform.traces);
  const activeChannels = allChannels.filter(
    (ch) => visibleChannels[ch] !== false && Array.isArray(waveform.traces[ch])
  );
  const svgWidth = 760;
  const rowHeight = 76;
  const svgHeight = Math.max(140, activeChannels.length * rowHeight + 28);
  const durationSec = waveform.duration_sec || 4.0;
  const unit = waveform.unit || "uV";

  return (
    <div className="pd-waveform-wrap">
      <div className="pd-channel-toggles">
        {allChannels.map((ch) => {
          const isOn = visibleChannels[ch] !== false;
          const color = CHANNEL_COLORS[ch] || "#38bdf8";
          const peak = computePeakAmplitude(waveform.traces[ch]);
          return (
            <button
              key={ch}
              type="button"
              onClick={() => onToggleChannel(ch)}
              className={`pd-ch-pill ${isOn ? "active" : ""}`}
              style={{ "--ch-color": color }}
            >
              <span className="pd-ch-dot" />
              <span>{ch}</span>
              <span className="pd-ch-uv">±{peak.toFixed(1)} {unit}</span>
            </button>
          );
        })}
      </div>

      {activeChannels.length === 0 ? (
        <div className="pd-empty-panel">
          <p>Enable at least one EEG channel above to inspect the signal.</p>
        </div>
      ) : (
        <div className="pd-svg-container">
          <svg
            viewBox={`0 0 ${svgWidth} ${svgHeight}`}
            className="pd-waveform-svg"
            role="img"
            aria-label="Real filtered EEG waveform traces across motor cortex channels"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const x = frac * svgWidth;
              return (
                <line
                  key={frac}
                  x1={x}
                  y1={0}
                  x2={x}
                  y2={svgHeight - 22}
                  stroke="rgba(148, 163, 184, 0.16)"
                  strokeDasharray="4 4"
                />
              );
            })}

            {activeChannels.map((ch, idx) => {
              const top = idx * rowHeight;
              const mid = top + rowHeight / 2;
              const color = CHANNEL_COLORS[ch] || "#38bdf8";
              const points = buildPolylinePoints(
                waveform.traces[ch],
                svgWidth,
                top,
                rowHeight
              );
              return (
                <g key={ch}>
                  <line
                    x1={0}
                    y1={mid}
                    x2={svgWidth}
                    y2={mid}
                    stroke="rgba(148, 163, 184, 0.12)"
                    strokeWidth="1"
                  />
                  <rect
                    x={6}
                    y={top + 8}
                    width={42}
                    height={20}
                    rx={6}
                    fill="rgba(15, 23, 42, 0.85)"
                    stroke={color}
                    strokeOpacity={0.65}
                  />
                  <text
                    x={27}
                    y={top + 22}
                    textAnchor="middle"
                    fill={color}
                    fontSize="11"
                    fontWeight="700"
                  >
                    {ch}
                  </text>
                  <polyline
                    fill="none"
                    stroke={color}
                    strokeWidth="1.75"
                    strokeLinejoin="round"
                    points={points}
                  />
                </g>
              );
            })}

            {[0, 1, 2, 3, 4].map((sec) => {
              const x =
                sec === 0
                  ? 14
                  : sec === 4
                  ? svgWidth - 18
                  : (sec / durationSec) * svgWidth;
              return (
                <text
                  key={sec}
                  x={x}
                  y={svgHeight - 5}
                  textAnchor="middle"
                  fill="#94a3b8"
                  fontSize="11"
                >
                  {sec.toFixed(1)}s
                </text>
              );
            })}
          </svg>
        </div>
      )}
    </div>
  );
}

function PredictionDashboard() {
  const location = useLocation();
  const [initialPrediction] = useState(() =>
    location.state?.prediction?.status === "real_prediction"
      ? {
          ...location.state.prediction,
          filename:
            location.state?.filename ||
            location.state.prediction?.processing_summary?.filename ||
            "Uploaded recording",
        }
      : null
  );
  const hasInitialRef = useRef(Boolean(initialPrediction));

  const [modelStatus, setModelStatus] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadError, setUploadError] = useState("");
  const [isPredicting, setIsPredicting] = useState(false);

  const [activeRecord, setActiveRecord] = useState(initialPrediction);
  const [historyItems, setHistoryItems] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [historyError, setHistoryError] = useState("");

  const [visibleChannels, setVisibleChannels] = useState({
    FZ: true,
    C3: true,
    CZ: true,
    C4: true,
  });

  const [showCompare, setShowCompare] = useState(false);
  const [compareLeftId, setCompareLeftId] = useState("");
  const [compareRightId, setCompareRightId] = useState("");
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);
  const [isClearing, setIsClearing] = useState(false);

  useEffect(() => {
    let cancelled = false;

    getModelStatus()
      .then((status) => {
        if (!cancelled) setModelStatus(status);
      })
      .catch(() => {
        if (!cancelled) setModelStatus(null);
      });

    getPredictionHistory()
      .then((res) => {
        if (cancelled) return;
        const items = res.items || [];
        setHistoryItems(items);
        setHistoryError("");
        if (!hasInitialRef.current && items.length > 0) {
          getHistoryDetail(items[0].id)
            .then((detail) => {
              if (!cancelled) setActiveRecord(detail);
            })
            .catch(() => {});
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setHistoryError(err.message || "Failed to load persisted history.");
        }
      })
      .finally(() => {
        if (!cancelled) setHistoryLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const refreshHistory = async () => {
    try {
      const res = await getPredictionHistory();
      setHistoryItems(res.items || []);
      setHistoryError("");
    } catch (err) {
      setHistoryError(err.message || "Failed to refresh history.");
    }
  };

  const handleFileChange = (event) => {
    const picked = event.target.files?.[0] || null;
    setUploadError("");
    if (!picked) {
      setSelectedFile(null);
      return;
    }
    const validationErr = validateEegFileClient(picked);
    if (validationErr) {
      setUploadError(validationErr);
      setSelectedFile(null);
      return;
    }
    setSelectedFile(picked);
  };

  const handleRunPrediction = async (event) => {
    event.preventDefault();
    setUploadError("");
    const validationErr = validateEegFileClient(selectedFile);
    if (validationErr) {
      setUploadError(validationErr);
      return;
    }

    setIsPredicting(true);
    try {
      const response = await predictEegFile(selectedFile);
      const record = {
        ...response,
        id: response.history_id ?? null,
        filename:
          response.processing_summary?.filename || selectedFile.name,
      };
      setActiveRecord(record);
      setConfirmClearOpen(false);
      await refreshHistory();
    } catch (err) {
      setUploadError(err.message || "Prediction failed. Record was not saved.");
    } finally {
      setIsPredicting(false);
    }
  };

  const handleSelectHistory = async (itemId) => {
    setHistoryError("");
    try {
      const detail = await getHistoryDetail(itemId);
      setActiveRecord(detail);
    } catch (err) {
      setHistoryError(err.message || "Unable to open history record.");
    }
  };

  const handleConfirmClear = async () => {
    setIsClearing(true);
    setHistoryError("");
    try {
      await clearPredictionHistory();
      setHistoryItems([]);
      setActiveRecord(null);
      setConfirmClearOpen(false);
      setShowCompare(false);
      setCompareLeftId("");
      setCompareRightId("");
    } catch (err) {
      setHistoryError(err.message || "Unable to clear history.");
    } finally {
      setIsClearing(false);
    }
  };

  const toggleChannel = (ch) => {
    setVisibleChannels((prev) => ({
      ...prev,
      [ch]: prev[ch] === false,
    }));
  };

  const effectiveLeftId =
    compareLeftId || (historyItems[0] ? String(historyItems[0].id) : "");
  const effectiveRightId =
    compareRightId || (historyItems[1] ? String(historyItems[1].id) : "");
  const leftCompareItem = historyItems.find(
    (item) => String(item.id) === String(effectiveLeftId)
  );
  const rightCompareItem = historyItems.find(
    (item) => String(item.id) === String(effectiveRightId)
  );

  const probabilities = activeRecord?.probabilities || {};
  const trials = activeRecord?.trial_results || [];

  return (
    <div className="pd-page">
      <header className="pd-topbar">
        <div className="pd-brand-left">
          <Link to="/dashboard" className="pd-back-link">
            <ArrowLeft size={16} /> Back to Dashboard
          </Link>
          <div className="pd-title-group">
            <Brain size={24} color="#38bdf8" />
            <div>
              <h1>EEG Conformer Prediction &amp; History Dashboard</h1>
              <p>
                Real 7-class EEG signal inspection, softmax probability distribution, and
                database-backed prediction history
              </p>
            </div>
          </div>
        </div>

        <div className="pd-model-pill">
          <span
            className={`pd-dot ${modelStatus?.model_loaded ? "online" : "offline"}`}
          />
          <span>
            {modelStatus?.model_loaded
              ? `EEG Conformer Ready · ${modelStatus.expected_input?.n_channels}ch × ${modelStatus.expected_input?.n_samples} @ ${modelStatus.expected_input?.sampling_rate_hz}Hz`
              : "Checking EEG Conformer backend..."}
          </span>
        </div>
      </header>

      <div className="pd-layout">
        {/* LEFT COLUMN: Upload + History List */}
        <aside className="pd-sidebar">
          <section className="pd-card">
            <div className="pd-card-head">
              <FileUp size={18} color="#38bdf8" />
              <h2>Run Real EEG Prediction</h2>
            </div>

            <form onSubmit={handleRunPrediction} className="pd-upload-form">
              <label className="pd-file-drop" htmlFor="pd-eeg-input">
                <Upload size={22} color="#a855f7" />
                <span className="pd-file-name">
                  {selectedFile
                    ? selectedFile.name
                    : "Choose .edf, .mat, .csv, or .fif file"}
                </span>
                <span className="pd-file-hint">
                  Uses trained 7-class EEG Conformer checkpoint only
                </span>
                <input
                  id="pd-eeg-input"
                  type="file"
                  accept=".edf,.mat,.csv,.fif"
                  onChange={handleFileChange}
                />
              </label>

              {uploadError && (
                <div className="pd-alert pd-alert-error" role="alert">
                  <AlertTriangle size={16} />
                  <span>{uploadError}</span>
                </div>
              )}

              <button
                type="submit"
                className="pd-primary-btn"
                disabled={isPredicting || !selectedFile}
              >
                {isPredicting ? "Running 7-Class Inference..." : "Classify & Save to History"}
              </button>
            </form>
          </section>

          <section className="pd-card pd-history-card">
            <div className="pd-history-header">
              <div className="pd-card-head">
                <History size={18} color="#a855f7" />
                <h2>Saved History ({historyItems.length})</h2>
              </div>

              <div className="pd-history-actions">
                {historyItems.length >= 2 && (
                  <button
                    type="button"
                    className={`pd-icon-btn ${showCompare ? "active" : ""}`}
                    onClick={() => setShowCompare((prev) => !prev)}
                    title="Compare two persisted predictions"
                  >
                    <GitCompare size={15} />
                    Compare
                  </button>
                )}

                {historyItems.length > 0 && !confirmClearOpen && (
                  <button
                    type="button"
                    className="pd-icon-btn danger"
                    onClick={() => setConfirmClearOpen(true)}
                  >
                    <Trash2 size={15} />
                    Clear
                  </button>
                )}
              </div>
            </div>

            {confirmClearOpen && (
              <div className="pd-confirm-box" role="alertdialog" aria-label="Confirm clear history">
                <p>
                  Permanently delete all <strong>{historyItems.length}</strong> persisted
                  prediction record(s)?
                </p>
                <div className="pd-confirm-btns">
                  <button
                    type="button"
                    className="pd-danger-btn"
                    onClick={handleConfirmClear}
                    disabled={isClearing}
                  >
                    {isClearing ? "Clearing..." : "Confirm Clear History"}
                  </button>
                  <button
                    type="button"
                    className="pd-ghost-btn"
                    onClick={() => setConfirmClearOpen(false)}
                    disabled={isClearing}
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}

            {historyError && (
              <div className="pd-alert pd-alert-error">{historyError}</div>
            )}

            {historyLoading ? (
              <p className="pd-muted">Loading prediction history from database...</p>
            ) : historyItems.length === 0 ? (
              <p className="pd-muted">
                No saved predictions yet. Upload a real EEG recording above to generate and
                persist your first result.
              </p>
            ) : (
              <ul className="pd-history-list">
                {historyItems.map((item) => {
                  const isActive =
                    activeRecord?.id === item.id ||
                    activeRecord?.history_id === item.id;
                  return (
                    <li key={item.id}>
                      <button
                        type="button"
                        className={`pd-history-item ${isActive ? "selected" : ""}`}
                        onClick={() => handleSelectHistory(item.id)}
                      >
                        <div className="pd-hi-top">
                          <span className="pd-hi-file">{item.filename}</span>
                          <span className="pd-hi-badge">{item.predicted_class}</span>
                        </div>
                        <div className="pd-hi-meta">
                          <span>
                            <Clock size={12} /> {formatTimestamp(item.created_at)}
                          </span>
                          <span>
                            {Number(item.confidence).toFixed(2)}% · {item.num_trials} trial(s)
                          </span>
                        </div>
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        </aside>

        {/* RIGHT COLUMN: Main Prediction Inspector + Comparison */}
        <main className="pd-main">
          {showCompare && leftCompareItem && rightCompareItem && (
            <section className="pd-card pd-compare-card">
              <div className="pd-card-head">
                <GitCompare size={18} color="#38bdf8" />
                <h2>Side-by-Side History Comparison</h2>
              </div>

              <div className="pd-compare-selectors">
                <label>
                  Entry A
                  <select
                    value={effectiveLeftId}
                    onChange={(e) => setCompareLeftId(e.target.value)}
                  >
                    {historyItems.map((item) => (
                      <option key={item.id} value={item.id}>
                        #{item.id} · {item.filename} ({item.predicted_class})
                      </option>
                    ))}
                  </select>
                </label>

                <label>
                  Entry B
                  <select
                    value={effectiveRightId}
                    onChange={(e) => setCompareRightId(e.target.value)}
                  >
                    {historyItems.map((item) => (
                      <option key={item.id} value={item.id}>
                        #{item.id} · {item.filename} ({item.predicted_class})
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="pd-compare-summary">
                <div className="pd-compare-col">
                  <span className="pd-tag">Entry #{leftCompareItem.id}</span>
                  <h4>{leftCompareItem.filename}</h4>
                  <p>
                    <strong>{leftCompareItem.predicted_class}</strong> (
                    {Number(leftCompareItem.confidence).toFixed(2)}%) ·{" "}
                    {leftCompareItem.num_trials} trial(s)
                  </p>
                </div>
                <div className="pd-compare-col">
                  <span className="pd-tag">Entry #{rightCompareItem.id}</span>
                  <h4>{rightCompareItem.filename}</h4>
                  <p>
                    <strong>{rightCompareItem.predicted_class}</strong> (
                    {Number(rightCompareItem.confidence).toFixed(2)}%) ·{" "}
                    {rightCompareItem.num_trials} trial(s)
                  </p>
                </div>
              </div>

              <div className="pd-compare-bars">
                {SEVEN_CLASS_LABELS.map((cls) => {
                  const aVal = Number(leftCompareItem.probabilities?.[cls] ?? 0);
                  const bVal = Number(rightCompareItem.probabilities?.[cls] ?? 0);
                  return (
                    <div key={cls} className="pd-compare-row">
                      <span className="pd-cmp-label">{cls}</span>
                      <div className="pd-cmp-track-group">
                        <div className="pd-cmp-track">
                          <div
                            className="pd-cmp-fill a"
                            style={{ width: `${Math.min(100, Math.max(0, aVal))}%` }}
                          />
                        </div>
                        <div className="pd-cmp-track">
                          <div
                            className="pd-cmp-fill b"
                            style={{ width: `${Math.min(100, Math.max(0, bVal))}%` }}
                          />
                        </div>
                      </div>
                      <span className="pd-cmp-nums">
                        {aVal.toFixed(1)}% / {bVal.toFixed(1)}%
                      </span>
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {!activeRecord ? (
            <section className="pd-card pd-welcome-empty">
              <Brain size={42} color="#38bdf8" />
              <h2>Ready for Real 7-Class EEG Classification</h2>
              <p>
                Upload an <code>.edf</code>, <code>.mat</code>, <code>.csv</code>, or{" "}
                <code>.fif</code> EEG recording on the left, or click any saved entry in
                Prediction History to inspect its filtered EEG waveforms and 7-class
                probabilities.
              </p>
            </section>
          ) : (
            <>
              {/* Hero Summary */}
              <section className="pd-card pd-hero-card">
                <div className="pd-hero-top">
                  <div>
                    <div className="pd-verified-badge">
                      <CheckCircle2 size={14} />
                      <span>REAL EEG CONFORMER PREDICTION</span>
                      {(activeRecord.history_id || activeRecord.id) && (
                        <span>
                          · History #{activeRecord.history_id || activeRecord.id}
                        </span>
                      )}
                    </div>
                    <h2 className="pd-pred-class">{activeRecord.predicted_class}</h2>
                    <p className="pd-pred-file">
                      Recording: <strong>{activeRecord.filename}</strong> ·{" "}
                      {formatTimestamp(activeRecord.created_at)}
                    </p>
                  </div>

                  <div className="pd-kpi-grid">
                    <div className="pd-kpi">
                      <span>Confidence</span>
                      <strong>{Number(activeRecord.confidence).toFixed(2)}%</strong>
                    </div>
                    <div className="pd-kpi">
                      <span>Trials Evaluated</span>
                      <strong>{activeRecord.num_trials}</strong>
                    </div>
                    <div className="pd-kpi">
                      <span>Architecture</span>
                      <strong>{activeRecord.model || "EEG Conformer"}</strong>
                    </div>
                  </div>
                </div>
              </section>

              {/* Real EEG Waveform Panel */}
              <section className="pd-card">
                <div className="pd-card-head-between">
                  <div className="pd-card-head">
                    <Activity size={18} color="#38bdf8" />
                    <h2>Filtered EEG Waveform Visualization (4–40 Hz, 128 Hz)</h2>
                  </div>
                  <span className="pd-subtle-tag">
                    Trial #1 · {activeRecord.waveform_preview?.duration_sec || 4}s Window
                  </span>
                </div>

                <WaveformChart
                  waveform={activeRecord.waveform_preview}
                  visibleChannels={visibleChannels}
                  onToggleChannel={toggleChannel}
                />
              </section>

              {/* 7-Class Probability Distribution */}
              <section className="pd-card">
                <div className="pd-card-head-between">
                  <div className="pd-card-head">
                    <BarChart3 size={18} color="#a855f7" />
                    <h2>7-Class Probability Distribution</h2>
                  </div>
                  <span className="pd-subtle-tag">
                    Mean Softmax Across {activeRecord.num_trials} Trial(s)
                  </span>
                </div>

                <div className="pd-probs-grid">
                  {SEVEN_CLASS_LABELS.map((label) => {
                    const pct = Number(probabilities[label] ?? 0);
                    const isWinner = label === activeRecord.predicted_class;
                    return (
                      <div
                        key={label}
                        className={`pd-prob-row ${isWinner ? "winner" : ""}`}
                      >
                        <div className="pd-prob-label">
                          <span>{label}</span>
                          <span>{pct.toFixed(2)}%</span>
                        </div>
                        <div className="pd-prob-track">
                          <div
                            className="pd-prob-fill"
                            style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>

              {/* Extracted Trial Breakdown */}
              {trials.length > 0 && (
                <section className="pd-card">
                  <div className="pd-card-head-between">
                    <div className="pd-card-head">
                      <Layers size={18} color="#22d3ee" />
                      <h2>Per-Trial Classification Breakdown ({trials.length} trials)</h2>
                    </div>
                    <span className="pd-subtle-tag">T0 rest excluded</span>
                  </div>

                  <div className="pd-trial-table-wrap">
                    <table className="pd-trial-table">
                      <thead>
                        <tr>
                          <th>Trial</th>
                          <th>Event Code</th>
                          <th>Onset (s)</th>
                          <th>Predicted Movement</th>
                          <th>Confidence</th>
                        </tr>
                      </thead>
                      <tbody>
                        {trials.slice(0, 30).map((t) => (
                          <tr key={t.trial_index}>
                            <td>#{t.trial_index}</td>
                            <td>{t.event_code || "epoch"}</td>
                            <td>{t.onset_sec != null ? Number(t.onset_sec).toFixed(2) : "—"}</td>
                            <td className="pd-trial-pred">{t.predicted_class}</td>
                            <td>{Number(t.confidence).toFixed(2)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    {trials.length > 30 && (
                      <p className="pd-muted" style={{ marginTop: "10px" }}>
                        Showing first 30 of {trials.length} extracted trials.
                      </p>
                    )}
                  </div>
                </section>
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default PredictionDashboard;
