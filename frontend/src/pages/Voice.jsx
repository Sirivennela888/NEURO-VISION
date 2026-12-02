import { useCallback, useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  ArrowLeft,
  Brain,
  Loader2,
  Play,
  Square,
  Upload,
  Volume2,
  AlertCircle,
  CheckCircle2,
} from "lucide-react";
import {
  SEVEN_CLASS_LABELS,
  getFeatureActions,
  predictEegFile,
  validateEegFileClient,
} from "../services/api";

const FALLBACK_VOICE_COMMANDS = {
  "Left Fist": "Left fist imagined. Turning assistive command left.",
  "Right Fist": "Right fist imagined. Turning assistive command right.",
  "Both Fists": "Both fists imagined. Holding safe stop.",
  "Left Hand": "Left hand imagined. Navigating left.",
  "Right Hand": "Right hand imagined. Navigating right.",
  "Both Feet": "Both feet imagined. Moving forward.",
  Tongue: "Tongue motor imagery detected. Stopping action.",
};

function Voice() {
  const location = useLocation();
  const initialPrediction =
    location.state?.prediction?.status === "real_prediction"
      ? location.state.prediction
      : null;

  const [prediction, setPrediction] = useState(initialPrediction);
  const [featureData, setFeatureData] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [speaking, setSpeaking] = useState(false);
  const [speechRate, setSpeechRate] = useState(1.0);

  const speakText = useCallback(
    (text) => {
      if (!text || typeof window === "undefined" || !("speechSynthesis" in window)) {
        return;
      }
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = speechRate;
      utterance.onstart = () => setSpeaking(true);
      utterance.onend = () => setSpeaking(false);
      utterance.onerror = () => setSpeaking(false);
      window.speechSynthesis.speak(utterance);
    },
    [speechRate]
  );

  const stopSpeech = () => {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeaking(false);
  };

  useEffect(() => {
    return () => {
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  useEffect(() => {
    if (!prediction?.predicted_class) return;
    let active = true;
    getFeatureActions(prediction.predicted_class)
      .then((info) => {
        if (!active) return;
        setFeatureData(info);
        const text =
          info?.voice?.spoken_text || FALLBACK_VOICE_COMMANDS[prediction.predicted_class];
        speakText(text);
      })
      .catch(() => {
        if (!active) return;
        setFeatureData(null);
        speakText(FALLBACK_VOICE_COMMANDS[prediction.predicted_class]);
      });
    return () => {
      active = false;
    };
  }, [prediction, speakText]);

  const handleUploadAndSpeak = async (e) => {
    e.preventDefault();
    const validationErr = validateEegFileClient(selectedFile);
    if (validationErr) {
      setError(validationErr);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const result = await predictEegFile(selectedFile);
      setPrediction(result);
    } catch (err) {
      setError(err.message || "Failed to classify EEG file.");
    } finally {
      setLoading(false);
    }
  };

  const spokenText = prediction
    ? featureData?.voice?.spoken_text ||
      FALLBACK_VOICE_COMMANDS[prediction.predicted_class] ||
      prediction.predicted_class
    : "";

  return (
    <div style={styles.page}>
      <nav style={styles.navbar}>
        <div style={styles.brand}>
          <div style={styles.brandIcon}>
            <Brain size={21} />
          </div>
          <span>NEURO-VISION</span>
        </div>
        <Link to="/dashboard" style={styles.backLink}>
          <ArrowLeft size={17} /> Dashboard
        </Link>
      </nav>

      <main style={styles.main}>
        <div style={styles.header}>
          <span style={styles.badge}>COMMAND-TO-AUDIO ASSISTIVE SYNTHESIS</span>
          <h1 style={styles.title}>Voice Communication</h1>
          <p style={styles.subtitle}>
            Maps real 7-class EEG Conformer motor-imagery predictions to spoken assistive
            command phrases using speech synthesis.
          </p>
        </div>

        <div style={styles.notice}>
          <AlertCircle size={17} style={{ flexShrink: 0 }} />
          <span>
            <strong>Scientific honesty note:</strong> This module speaks mapped command
            phrases from motor-imagery EEG classes. It does <strong>not</strong> decode
            imagined speech or arbitrary sentences.
          </span>
        </div>

        <div style={styles.grid}>
          <section style={styles.card}>
            <h2 style={styles.cardTitle}>Upload EDF / EEG for Voice Output</h2>
            <form onSubmit={handleUploadAndSpeak}>
              <label style={styles.fileBox}>
                <Upload size={18} color="#c4b5fd" />
                <span>{selectedFile ? selectedFile.name : "Choose .edf / .mat / .csv / .fif file"}</span>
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
                style={{
                  ...styles.primaryBtn,
                  opacity: !selectedFile || loading ? 0.6 : 1,
                }}
                disabled={!selectedFile || loading}
              >
                {loading ? <Loader2 size={16} /> : <Play size={16} />}
                {loading ? "Classifying EEG..." : "Classify & Speak Command"}
              </button>
            </form>

            {error && <div style={styles.errorBox}>{error}</div>}

            <div style={{ marginTop: "18px" }}>
              <label style={{ fontSize: "12px", color: "#94a3b8", display: "block", marginBottom: "6px" }}>
                Speech Rate: {speechRate.toFixed(1)}x
              </label>
              <input
                type="range"
                min="0.7"
                max="1.4"
                step="0.1"
                value={speechRate}
                onChange={(e) => setSpeechRate(Number(e.target.value))}
                style={{ width: "100%" }}
              />
            </div>
          </section>

          <section style={styles.card}>
            <h2 style={styles.cardTitle}>Active Voice Command</h2>

            {prediction ? (
              <>
                <div style={styles.resultBox}>
                  <div style={styles.liveTag}>
                    <CheckCircle2 size={14} /> REAL EEG CONFORMER OUTPUT
                  </div>
                  <div style={styles.predClass}>{prediction.predicted_class}</div>
                  <div style={styles.confidence}>
                    Confidence: {prediction.confidence}% · {prediction.num_trials || 1} trial(s)
                  </div>
                </div>

                <div style={styles.speechBubble}>
                  <Volume2 size={22} color="#a78bfa" style={{ flexShrink: 0 }} />
                  <span>"{spokenText}"</span>
                </div>

                <div style={styles.btnRow}>
                  <button
                    type="button"
                    style={styles.primaryBtn}
                    onClick={() => speakText(spokenText)}
                  >
                    <Volume2 size={16} />
                    {speaking ? "Speaking..." : "Replay Spoken Command"}
                  </button>
                  <button type="button" style={styles.secondaryBtn} onClick={stopSpeech}>
                    <Square size={15} /> Stop
                  </button>
                </div>

                <div style={{ marginTop: "18px" }}>
                  {SEVEN_CLASS_LABELS.map((cls) => {
                    const p = Number(prediction.probabilities?.[cls] ?? 0);
                    return (
                      <div key={cls} style={{ margin: "7px 0", fontSize: "12px" }}>
                        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "3px" }}>
                          <span>{cls}</span>
                          <span>{p.toFixed(2)}%</span>
                        </div>
                        <div style={styles.track}>
                          <div style={{ ...styles.fill, width: `${Math.min(100, Math.max(0, p))}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </>
            ) : (
              <div style={styles.emptyBox}>
                No real EEG prediction loaded yet. Upload an EDF/EEG recording on the left
                or navigate here from Results after running classification.
              </div>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}

const styles = {
  page: {
    minHeight: "100vh",
    background: "radial-gradient(ellipse at 12% 10%, #2e2963 0%, transparent 45%), #080c24",
    color: "#f8fafc",
    fontFamily: "Inter, Arial, sans-serif",
  },
  navbar: {
    height: "72px",
    padding: "0 6%",
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    background: "rgba(12, 16, 40, 0.88)",
    borderBottom: "1px solid rgba(167, 139, 250, 0.2)",
  },
  brand: { display: "flex", alignItems: "center", gap: "10px", fontWeight: 700, letterSpacing: "1.3px" },
  brandIcon: {
    width: "38px",
    height: "38px",
    borderRadius: "11px",
    display: "grid",
    placeItems: "center",
    background: "linear-gradient(135deg, #a78bfa, #7542c9)",
  },
  backLink: {
    display: "inline-flex",
    alignItems: "center",
    gap: "7px",
    color: "#c4b5fd",
    textDecoration: "none",
    fontWeight: 600,
    fontSize: "14px",
  },
  main: { width: "min(1050px, 92%)", margin: "0 auto", padding: "32px 0 48px" },
  header: { textAlign: "center", marginBottom: "22px" },
  badge: {
    display: "inline-block",
    padding: "6px 12px",
    borderRadius: "999px",
    background: "rgba(167, 139, 250, 0.14)",
    border: "1px solid rgba(167, 139, 250, 0.3)",
    color: "#c4b5fd",
    fontSize: "11px",
    fontWeight: 700,
  },
  title: { margin: "10px 0 6px", fontSize: "32px" },
  subtitle: { margin: 0, color: "#94a3b8", fontSize: "14px" },
  notice: {
    display: "flex",
    alignItems: "center",
    gap: "10px",
    padding: "12px 16px",
    borderRadius: "12px",
    background: "rgba(251, 191, 36, 0.1)",
    border: "1px solid rgba(251, 191, 36, 0.35)",
    color: "#fde68a",
    fontSize: "13px",
    marginBottom: "22px",
  },
  grid: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: "20px" },
  card: {
    padding: "24px",
    borderRadius: "18px",
    background: "rgba(20, 26, 58, 0.9)",
    border: "1px solid rgba(167, 139, 250, 0.22)",
  },
  cardTitle: { margin: "0 0 14px", fontSize: "18px" },
  fileBox: {
    display: "flex",
    alignItems: "center",
    gap: "10px",
    padding: "14px",
    borderRadius: "12px",
    border: "1.5px dashed rgba(167, 139, 250, 0.55)",
    background: "rgba(167, 139, 250, 0.08)",
    cursor: "pointer",
    fontSize: "13px",
    marginBottom: "12px",
  },
  primaryBtn: {
    width: "100%",
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    gap: "8px",
    padding: "12px 16px",
    border: "none",
    borderRadius: "10px",
    background: "linear-gradient(120deg, #a78bfa, #7542c9)",
    color: "white",
    fontWeight: 700,
    fontSize: "14px",
    cursor: "pointer",
  },
  secondaryBtn: {
    display: "inline-flex",
    alignItems: "center",
    gap: "6px",
    padding: "12px 16px",
    borderRadius: "10px",
    border: "1px solid #334155",
    background: "#1e293b",
    color: "#e2e8f0",
    fontWeight: 600,
    cursor: "pointer",
  },
  btnRow: { display: "flex", gap: "10px", marginTop: "12px" },
  errorBox: {
    marginTop: "12px",
    padding: "10px 12px",
    borderRadius: "10px",
    background: "rgba(239, 68, 68, 0.16)",
    border: "1px solid rgba(248, 113, 113, 0.45)",
    color: "#fecaca",
    fontSize: "13px",
  },
  resultBox: {
    padding: "14px",
    borderRadius: "12px",
    background: "rgba(117, 66, 201, 0.22)",
    border: "1px solid rgba(167, 139, 250, 0.35)",
    marginBottom: "12px",
  },
  liveTag: {
    display: "inline-flex",
    alignItems: "center",
    gap: "6px",
    fontSize: "11px",
    fontWeight: 700,
    color: "#6ee7b7",
  },
  predClass: { fontSize: "24px", fontWeight: 800, margin: "4px 0" },
  confidence: { fontSize: "13px", color: "#cbd5e1" },
  speechBubble: {
    display: "flex",
    alignItems: "center",
    gap: "12px",
    padding: "14px",
    borderRadius: "12px",
    background: "#0f172a",
    border: "1px solid rgba(167, 139, 250, 0.25)",
    fontSize: "15px",
    fontStyle: "italic",
    color: "#e2e8f0",
  },
  track: { height: "6px", borderRadius: "999px", background: "#334155", overflow: "hidden" },
  fill: { height: "100%", borderRadius: "999px", background: "linear-gradient(90deg, #38bdf8, #a78bfa)" },
  emptyBox: {
    padding: "18px",
    borderRadius: "12px",
    background: "rgba(15, 23, 42, 0.65)",
    border: "1px solid rgba(148, 163, 184, 0.2)",
    color: "#94a3b8",
    fontSize: "13px",
    lineHeight: 1.5,
  },
};

export default Voice;
