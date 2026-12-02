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
  Upload,
  XCircle,
} from "lucide-react";
import EEGSignalMonitor from "./EEGSignalMonitor";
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
  const [safetyBlock, setSafetyBlock] = useState(null);
  const [arenaResetKey, setArenaResetKey] = useState(0);
  const [predictionOrigin, setPredictionOrigin] = useState(() =>
    initialPrediction?.status === "real_prediction"
      ? "Live EEG Model"
      : initialPrediction
      ? "EEG Results (Demo)"
      : "Demo EEG Stream"
  );
  const [selectedTrialMeta, setSelectedTrialMeta] = useState(() => ({
    trialCode: initialPrediction
      ? "Uploaded EEG Pipeline"
      : MOCK_CLASS_PRESETS[6].trialCode,
    epochMeta: MOCK_CLASS_PRESETS[6].epochMeta,
  }));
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

  const isCommandAccepted = safetyBlock
    ? false
    : manualOverride
    ? true
    : decoded.accepted;
  const activeCommand = safetyBlock ? "STOP" : manualOverride || decoded.command;
  const commandSource = safetyBlock
    ? "Safety Guard"
    : manualOverride
    ? "Manual Control"
    : externalPrediction
    ? "Live EEG Model"
    : predictionOrigin;

  useEffect(() => {
    onCommandChange?.({
      command: activeCommand,
      accepted: isCommandAccepted,
      predictedClass: activePrediction.predicted_class,
      confidence: activePrediction.confidence,
    });
  }, [activeCommand, activePrediction, isCommandAccepted, onCommandChange]);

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
      setSafetyBlock(null);
      setPredictionOrigin(sourceLabel);
      setLocalPrediction(normalized);
      setSelectedTrialMeta({
        trialCode: rawPreset.trialCode || sourceLabel,
        epochMeta: rawPreset.epochMeta || "128 Hz · 4–40 Hz · 4.0s Epoch",
      });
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
    setSafetyBlock(null);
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

  const handleObstacleEvent = useCallback(({ type, obstacle, turnDir }) => {
    if (type === "STOP") {
      setIsAutoStreaming(false);
      setSafetyBlock({ obstacle });
      setHistory((prev) => [
        {
          id: `obs-stop-${Date.now()}`,
          time: formatClock(Date.now()),
          source: "Safety Guard",
          predictedClass: `Blocked (${obstacle})`,
          confidence: 100,
          accepted: false,
          command: "STOP",
        },
        ...prev.slice(0, 11),
      ]);
      return;
    }

    if (type === "REROUTE") {
      setHistory((prev) => [
        {
          id: `obs-reroute-${Date.now()}`,
          time: formatClock(Date.now()),
          source: "Smart Reroute",
          predictedClass: `Avoid ${obstacle}`,
          confidence: 100,
          accepted: true,
          command: turnDir,
        },
        ...prev.slice(0, 11),
      ]);
    }
  }, []);

  const handleResetAll = () => {
    setIsAutoStreaming(false);
    streamIndexRef.current = 0;
    recentRawRef.current = ["STOP"];
    setRecentRawCommands(["STOP"]);
    setManualOverride(null);
    setSafetyBlock(null);
    setIsSimRunning(true);
    setArenaResetKey((k) => k + 1);
    setPredictionOrigin("Demo EEG Stream");
    const safePreset = createInitialPrediction(null);
    setLocalPrediction(safePreset);
    setSelectedTrialMeta({
      trialCode: MOCK_CLASS_PRESETS[6].trialCode,
      epochMeta: MOCK_CLASS_PRESETS[6].epochMeta,
    });
  };

  const handleSampleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const lower = file.name.toLowerCase();
    let preset = MOCK_CLASS_PRESETS[3]; // Both Feet default
    if (lower.includes("left")) preset = MOCK_CLASS_PRESETS[4];
    else if (lower.includes("right")) preset = MOCK_CLASS_PRESETS[5];
    else if (lower.includes("tongue") || lower.includes("stop"))
      preset = MOCK_CLASS_PRESETS[6];
    else if (lower.includes("noise") || lower.includes("artifact"))
      preset = MOCK_CLASS_PRESETS[7];

    setIsAutoStreaming(false);
    pushPrediction(
      {
        ...preset,
        trialCode: `File: ${file.name}`,
        epochMeta: "Demo Epoch Replay · 128 Hz · 4–40 Hz",
      },
      "EEG File"
    );
    e.target.value = "";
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
          EEG MOTOR-IMAGERY ASSISTIVE CONTROL
        </span>
        <h1>Wheelchair Assistance</h1>
        <p>
          Decode 7-class motor-imagery EEG epochs (C3, Cz, C4) into safe virtual
          wheelchair commands through confidence filtering and temporal smoothing.
        </p>

        <div className="wc-demo-banner">
          <span className="wc-demo-dot" />
          <span>
            {commandSource === "Live EEG Model"
              ? "LIVE EEG MODE — Real 7-class EEG Conformer predictions driving the virtual wheelchair simulation (no real hardware control)"
              : "DEMO MODE — Simulated BCI IV-2a & PhysioNet EEG signals driving a virtual wheelchair (no real hardware control)"}
          </span>
        </div>
      </header>

      {/* Live EEG Signal Monitor & 4-Stage BCI Pipeline */}
      <div className="wc-eeg-top">
        <EEGSignalMonitor
          predictedClass={activePrediction.predicted_class}
          confidence={activePrediction.confidence}
          accepted={decoded.accepted}
          activeCommand={activeCommand}
          trialCode={selectedTrialMeta.trialCode}
          epochMeta={selectedTrialMeta.epochMeta}
          manualOverride={manualOverride}
          blockedObstacle={safetyBlock?.obstacle || null}
        />
      </div>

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
            onObstacleEvent={handleObstacleEvent}
          />

          {/* 7-Class Mock EEG Trial Epoch Replay */}
          <section className="wc-card">
            <div className="wc-card-head">
              <div>
                <span className="wc-card-kicker">
                  SAVED EEG TRIAL EPOCHS (BCI IV-2A &amp; PHYSIONET)
                </span>
                <h3>Feed EEG Motor-Imagery Epoch into Wheelchair</h3>
              </div>

              <div className="wc-epoch-actions">
                <label className="wc-upload-epoch-btn">
                  <Upload size={14} />
                  Load EEG File
                  <input
                    type="file"
                    accept=".edf,.mat,.csv,.fif"
                    onChange={handleSampleFileUpload}
                    hidden
                  />
                </label>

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
                  {isAutoStreaming ? "Stop EEG Stream" : "Stream EEG Sequence"}
                </button>
              </div>
            </div>

            <p className="wc-card-desc">
              Select a recorded 4-second EEG trial epoch (or load a sample
              .edf/.csv/.mat recording) to observe C3/Cz/C4 signal rhythms,
              7-class EEG Conformer probabilities, and wheelchair navigation.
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
                      pushPrediction(preset, "EEG Trial");
                    }}
                  >
                    <div className="wc-preset-top">
                      <strong>{preset.label}</strong>
                      <span>{preset.confidence}%</span>
                    </div>
                    <span className="wc-preset-trial">{preset.trialCode}</span>
                    <small>Decoded: {mappedCmd}</small>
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
                  isCommandAccepted ? "is-accepted" : "is-rejected"
                }`}
              >
                {isCommandAccepted ? (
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
                {safetyBlock
                  ? `Obstacle Safety Guard: ${safetyBlock.obstacle} blocked FORWARD — halted safely to STOP.`
                  : manualOverride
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
