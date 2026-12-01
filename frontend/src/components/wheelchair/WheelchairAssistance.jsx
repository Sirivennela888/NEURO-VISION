import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Brain,
  CheckCircle2,
  History,
  Play,
  SlidersHorizontal,
  Sparkles,
  Square,
  XCircle,
} from "lucide-react";
import WheelchairArena from "./WheelchairArena";
import { decodeWheelchairCommand, normalizePrediction } from "./commandDecoder";
import {
  DEFAULT_CLASS_TO_COMMAND,
  EEG_CLASSES,
  MOCK_CLASS_PRESETS,
  MOCK_EEG_STREAM_SEQUENCE,
  WHEELCHAIR_COMMANDS,
} from "./eegMockData";
import "./WheelchairAssistance.css";

function formatClock(ts) {
  return new Date(ts).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function createInitialPrediction(initialPrediction) {
  return (
    normalizePrediction(initialPrediction) ||
    normalizePrediction(MOCK_CLASS_PRESETS[6]) // Safe initial state: Tongue -> STOP
  );
}

function WheelchairAssistance({
  initialPrediction = null,
  externalPrediction = null,
  onCommandChange,
}) {
  const [localPrediction, setLocalPrediction] = useState(() =>
    createInitialPrediction(initialPrediction)
  );
  const [confidenceThreshold, setConfidenceThreshold] = useState(75);
  const [smoothingWindow, setSmoothingWindow] = useState(1);
  const [classToCommand, setClassToCommand] = useState(DEFAULT_CLASS_TO_COMMAND);

  const [isSimRunning, setIsSimRunning] = useState(true);
  const [isAutoStreaming, setIsAutoStreaming] = useState(false);
  const [manualOverride, setManualOverride] = useState(null);
  const [arenaResetKey, setArenaResetKey] = useState(0);
  const [recentRawCommands, setRecentRawCommands] = useState(() => {
    const startPred = createInitialPrediction(initialPrediction);
    const startCmd = DEFAULT_CLASS_TO_COMMAND[startPred.predicted_class] || "STOP";
    return [startCmd];
  });

  const recentRawRef = useRef(recentRawCommands);
  const streamIndexRef = useRef(0);

  const [history, setHistory] = useState(() => {
    const startPred = createInitialPrediction(initialPrediction);
    const initialDecode = decodeWheelchairCommand({
      prediction: startPred,
      confidenceThreshold: 75,
      smoothingWindow: 1,
      recentRawCommands: [],
      classToCommand: DEFAULT_CLASS_TO_COMMAND,
    });
    return [
      {
        id: "init-0",
        time: formatClock(startPred.timestamp),
        source: initialPrediction ? "Pipeline" : "Mock EEG",
        predictedClass: startPred.predicted_class,
        confidence: startPred.confidence,
        accepted: initialDecode.accepted,
        command: initialDecode.command,
      },
    ];
  });

  const activePrediction = useMemo(() => {
    if (externalPrediction) {
      return normalizePrediction(externalPrediction) || localPrediction;
    }
    return localPrediction;
  }, [externalPrediction, localPrediction]);

  const decoded = useMemo(() => {
    return decodeWheelchairCommand({
      prediction: activePrediction,
      confidenceThreshold,
      smoothingWindow,
      recentRawCommands,
      classToCommand,
      appendCurrent: false,
    });
  }, [activePrediction, confidenceThreshold, smoothingWindow, recentRawCommands, classToCommand]);

  const activeCommand = manualOverride || decoded.command;
  const commandSource = manualOverride
    ? "Manual Control"
    : externalPrediction
    ? "Live EEG Model"
    : initialPrediction
    ? "EEG Results (Mock)"
    : "Mock EEG Stream";

  useEffect(() => {
    onCommandChange?.({
      command: activeCommand,
      accepted: manualOverride ? true : decoded.accepted,
      predictedClass: activePrediction.predicted_class,
      confidence: activePrediction.confidence,
    });
  }, [activeCommand, activePrediction, decoded.accepted, manualOverride, onCommandChange]);

  const pushPrediction = useCallback(
    (rawPreset, sourceLabel = "Mock EEG") => {
      const normalized = normalizePrediction({
        ...rawPreset,
        timestamp: Date.now(),
      });
      if (!normalized) return;

      const result = decodeWheelchairCommand({
        prediction: normalized,
        confidenceThreshold,
        smoothingWindow,
        recentRawCommands: recentRawRef.current,
        classToCommand,
      });

      recentRawRef.current = result.nextRecentRawCommands;
      setRecentRawCommands(result.nextRecentRawCommands);
      setManualOverride(null);
      setLocalPrediction(normalized);
      setIsSimRunning(true);

      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          time: formatClock(normalized.timestamp),
          source: sourceLabel,
          predictedClass: normalized.predicted_class,
          confidence: normalized.confidence,
          accepted: result.accepted,
          command: result.command,
        },
        ...prev.slice(0, 11),
      ]);
    },
    [classToCommand, confidenceThreshold, smoothingWindow]
  );

  useEffect(() => {
    if (!isAutoStreaming) {
      return undefined;
    }

    const timerId = setInterval(() => {
      const idx = streamIndexRef.current % MOCK_EEG_STREAM_SEQUENCE.length;
      streamIndexRef.current += 1;
      pushPrediction(MOCK_EEG_STREAM_SEQUENCE[idx], "Auto Stream");
    }, 2200);

    return () => clearInterval(timerId);
  }, [isAutoStreaming, pushPrediction]);

  const handleManualCommand = (cmd) => {
    setIsAutoStreaming(false);
    setIsSimRunning(true);
    setManualOverride(cmd);
    setHistory((prev) => [
      {
        id: `manual-${Date.now()}`,
        time: formatClock(Date.now()),
        source: "Manual",
        predictedClass: "User Override",
        confidence: 100,
        accepted: true,
        command: cmd,
      },
      ...prev.slice(0, 11),
    ]);
  };

  const handleResetAll = () => {
    setIsAutoStreaming(false);
    streamIndexRef.current = 0;
    recentRawRef.current = ["STOP"];
    setRecentRawCommands(["STOP"]);
    setManualOverride(null);
    setIsSimRunning(true);
    setArenaResetKey((k) => k + 1);
    const safePreset = createInitialPrediction(null);
    setLocalPrediction(safePreset);
  };

  const activeClassMeta =
    EEG_CLASSES.find((c) => c.name === activePrediction.predicted_class) ||
    EEG_CLASSES[0];

  return (
    <div className="wc-module">
      {/* Header */}
      <header className="wc-module-header">
        <span className="wc-module-eyebrow">
          <Sparkles size={14} />
          ASSISTIVE MOBILITY SIMULATION
        </span>
        <h1>Wheelchair Assistance</h1>
        <p>
          Translate unified 7-class EEG motor-imagery predictions into safe
          virtual wheelchair navigation commands with confidence filtering.
        </p>

        <div className="wc-demo-banner">
          <span className="wc-demo-dot" />
          <span>
            DEMO MODE — Virtual simulation only using mock 7-class EEG data
            (not connected to physical wheelchair hardware)
          </span>
        </div>
      </header>

      {/* Main Layout */}
      <div className="wc-grid">
        {/* Left Column: Arena + Mock Trial Selector */}
        <div className="wc-col-primary">
          <WheelchairArena
            key={arenaResetKey}
            activeCommand={activeCommand}
            isSimRunning={isSimRunning}
            commandSource={commandSource}
            onToggleSim={() => setIsSimRunning((prev) => !prev)}
            onReset={handleResetAll}
            onManualCommand={handleManualCommand}
          />

          {/* 7-Class Mock EEG Signal Trigger Panel */}
          <section className="wc-card">
            <div className="wc-card-head">
              <div>
                <span className="wc-card-kicker">MOCK 7-CLASS EEG STREAM</span>
                <h3>Simulate Motor-Imagery Prediction</h3>
              </div>

              <button
                type="button"
                className={`wc-stream-btn ${isAutoStreaming ? "is-streaming" : ""}`}
                onClick={() => {
                  if (!isAutoStreaming) {
                    const nextIdx =
                      streamIndexRef.current % MOCK_EEG_STREAM_SEQUENCE.length;
                    streamIndexRef.current += 1;
                    pushPrediction(MOCK_EEG_STREAM_SEQUENCE[nextIdx], "Auto Stream");
                  }
                  setIsAutoStreaming((prev) => !prev);
                }}
              >
                {isAutoStreaming ? <Square size={14} /> : <Play size={14} />}
                {isAutoStreaming ? "Stop Auto-Stream" : "Play Demo Sequence"}
              </button>
            </div>

            <p className="wc-card-desc">
              Click any of the 7 NeuroVision motor-imagery classes below (or test
              an uncertain 54% trial) to observe how the confidence decoder drives
              the wheelchair.
            </p>

            <div className="wc-preset-grid">
              {MOCK_CLASS_PRESETS.map((preset) => {
                const isSelected =
                  !manualOverride &&
                  activePrediction.predicted_class === preset.predicted_class &&
                  activePrediction.confidence === preset.confidence;
                const mappedCmd =
                  preset.id === "uncertain"
                    ? "REJECTED -> STOP"
                    : classToCommand[preset.predicted_class] || "STOP";

                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`wc-preset-btn ${
                      preset.id === "uncertain" ? "wc-preset-uncertain" : ""
                    } ${isSelected ? "is-selected" : ""}`}
                    onClick={() => {
                      setIsAutoStreaming(false);
                      pushPrediction(preset, "Mock Trial");
                    }}
                  >
                    <div className="wc-preset-top">
                      <strong>{preset.label}</strong>
                      <span>{preset.confidence}%</span>
                    </div>
                    <small>{mappedCmd}</small>
                  </button>
                );
              })}
            </div>
          </section>
        </div>

        {/* Right Column: Prediction Panel, Safety Decoder, History */}
        <div className="wc-col-secondary">
          {/* Prediction & Confidence Card */}
          <section className="wc-card">
            <div className="wc-card-head">
              <div className="wc-card-title-inline">
                <Brain size={18} className="wc-icon-accent" />
                <h3>EEG Prediction & Decoded Command</h3>
              </div>

              <span
                className={`wc-accept-badge ${
                  manualOverride || decoded.accepted ? "is-accepted" : "is-rejected"
                }`}
              >
                {manualOverride || decoded.accepted ? (
                  <>
                    <CheckCircle2 size={14} /> ACCEPTED
                  </>
                ) : (
                  <>
                    <XCircle size={14} /> REJECTED → STOP
                  </>
                )}
              </span>
            </div>

            <div className="wc-prediction-summary">
              <div className="wc-pred-box">
                <span className="wc-pred-label">Predicted Class</span>
                <strong>
                  {manualOverride ? "Manual Override" : activePrediction.predicted_class}
                </strong>
                <small>
                  {manualOverride
                    ? "Direct simulator button"
                    : `${activeClassMeta.source} · ${activeClassMeta.imagery}`}
                </small>
              </div>

              <div className="wc-pred-box">
                <span className="wc-pred-label">Confidence</span>
                <strong>
                  {manualOverride ? "—" : `${activePrediction.confidence}%`}
                </strong>
                <small>Threshold: {confidenceThreshold}%</small>
              </div>

              <div className="wc-pred-box">
                <span className="wc-pred-label">Wheelchair Action</span>
                <strong className={`wc-action-text wc-action-${activeCommand.toLowerCase()}`}>
                  {activeCommand}
                </strong>
                <small>Safe default: STOP</small>
              </div>
            </div>

            <div className="wc-decoder-note">
              <Activity size={15} />
              <span>
                {manualOverride
                  ? `Manual directional override active: executing ${manualOverride}.`
                  : decoded.reason}
              </span>
            </div>

            {/* 7-Class Probability Bars */}
            <div className="wc-prob-list">
              <div className="wc-prob-title">7-Class Probability Distribution</div>
              {EEG_CLASSES.map((cls) => {
                const pct = activePrediction.probabilities[cls.name] ?? 0;
                const isTop = cls.name === activePrediction.predicted_class;
                return (
                  <div className="wc-prob-row" key={cls.name}>
                    <div className="wc-prob-labels">
                      <span className={isTop ? "is-top-class" : ""}>
                        {cls.name}
                      </span>
                      <span>{pct}%</span>
                    </div>
                    <div className="wc-prob-track">
                      <div
                        className="wc-prob-fill"
                        style={{
                          width: `${pct}%`,
                          background: isTop ? cls.accent : "#a5a0d6",
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Confidence Filtering & Configurable 7-to-4 Mapping */}
          <section className="wc-card">
            <div className="wc-card-head">
              <div className="wc-card-title-inline">
                <SlidersHorizontal size={18} className="wc-icon-accent" />
                <h3>Safety Filter & 7-to-4 Mapping</h3>
              </div>

              <button
                type="button"
                className="wc-link-reset"
                onClick={() => {
                  setConfidenceThreshold(75);
                  setSmoothingWindow(1);
                  setClassToCommand(DEFAULT_CLASS_TO_COMMAND);
                }}
              >
                Reset Defaults
              </button>
            </div>

            <div className="wc-filter-controls">
              <label className="wc-slider-field">
                <div className="wc-slider-top">
                  <span>Confidence Threshold</span>
                  <strong>{confidenceThreshold}%</strong>
                </div>
                <input
                  type="range"
                  min="50"
                  max="95"
                  step="5"
                  value={confidenceThreshold}
                  onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                />
              </label>

              <label className="wc-slider-field">
                <div className="wc-slider-top">
                  <span>Temporal Smoothing (Consecutive Frames)</span>
                  <strong>{smoothingWindow}x</strong>
                </div>
                <input
                  type="range"
                  min="1"
                  max="4"
                  step="1"
                  value={smoothingWindow}
                  onChange={(e) => {
                    recentRawRef.current = [];
                    setRecentRawCommands([]);
                    setSmoothingWindow(Number(e.target.value));
                  }}
                />
              </label>
            </div>

            <div className="wc-mapping-grid">
              {EEG_CLASSES.map((cls) => (
                <div className="wc-mapping-row" key={cls.name}>
                  <span>{cls.name}</span>
                  <select
                    aria-label={`Command mapping for ${cls.name}`}
                    value={classToCommand[cls.name]}
                    onChange={(e) =>
                      setClassToCommand((prev) => ({
                        ...prev,
                        [cls.name]: e.target.value,
                      }))
                    }
                  >
                    {WHEELCHAIR_COMMANDS.map((cmd) => (
                      <option key={cmd} value={cmd}>
                        {cmd}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
            </div>
          </section>

          {/* Prediction & Command History */}
          <section className="wc-card">
            <div className="wc-card-head">
              <div className="wc-card-title-inline">
                <History size={18} className="wc-icon-accent" />
                <h3>Prediction & Command History</h3>
              </div>
              <span className="wc-history-count">{history.length} events</span>
            </div>

            <div className="wc-history-list">
              {history.map((item) => (
                <div className="wc-history-item" key={item.id}>
                  <div className="wc-history-main">
                    <strong>{item.predictedClass}</strong>
                    <small>
                      {item.time} · {item.source} · {item.confidence}%
                    </small>
                  </div>
                  <div className="wc-history-right">
                    <span
                      className={`wc-history-status ${
                        item.accepted ? "ok" : "warn"
                      }`}
                    >
                      {item.accepted ? "OK" : "FILTERED"}
                    </span>
                    <span
                      className={`wc-cmd-tag wc-cmd-tag-${item.command.toLowerCase()}`}
                    >
                      {item.command}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

export default WheelchairAssistance;
