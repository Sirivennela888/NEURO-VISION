import { useEffect, useRef } from "react";
import { Activity, ArrowRight, Brain, Cpu, ShieldCheck, Waves } from "lucide-react";
import { DEFAULT_CORTEX_PROFILES } from "./eegMockData";
import "./EEGSignalMonitor.css";

const CHANNELS = [
  { key: "c3", label: "C3", subtitle: "Left Cortex", color: "#4f46e5" },
  { key: "cz", label: "Cz", subtitle: "Central / Feet", color: "#059669" },
  { key: "c4", label: "C4", subtitle: "Right Cortex", color: "#9333ea" },
];

function getProfile(predictedClass, accepted) {
  if (!accepted) {
    return DEFAULT_CORTEX_PROFILES.Uncertain;
  }
  return (
    DEFAULT_CORTEX_PROFILES[predictedClass] || DEFAULT_CORTEX_PROFILES.Tongue
  );
}

function EEGSignalMonitor({
  predictedClass = "Tongue",
  confidence = 90,
  accepted = true,
  activeCommand = "STOP",
  trialCode = "BCI IV-2a A01 · Trial 24",
  epochMeta = "22 ch · 128 Hz · 4–40 Hz · 4.0s",
  manualOverride = null,
  blockedObstacle = null,
}) {
  const canvasRef = useRef(null);
  const profile = getProfile(predictedClass, accepted);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;

    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    let animId = 0;
    let phase = 0;
    let lastTime = performance.now();

    const draw = (now) => {
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;
      phase += dt * 4.2;

      const width = canvas.width;
      const height = canvas.height;
      const rowHeight = height / CHANNELS.length;

      ctx.clearRect(0, 0, width, height);

      // Subtle background grid
      ctx.strokeStyle = "#e6e8f6";
      ctx.lineWidth = 1;
      for (let x = 0; x < width; x += 48) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
      for (let i = 1; i < CHANNELS.length; i += 1) {
        ctx.beginPath();
        ctx.moveTo(0, i * rowHeight);
        ctx.lineTo(width, i * rowHeight);
        ctx.stroke();
      }

      // Draw each EEG electrode trace (C3, Cz, C4)
      CHANNELS.forEach((ch, idx) => {
        const baselineY = rowHeight * (idx + 0.5);
        const ampFactor = profile[ch.key] ?? 0.8;
        const baseAmp = 14 * ampFactor;

        // Baseline reference
        ctx.strokeStyle = "#eceef9";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(52, baselineY);
        ctx.lineTo(width - 10, baselineY);
        ctx.stroke();

        // Channel label
        ctx.fillStyle = "#252644";
        ctx.font = "700 12px Inter, Arial, sans-serif";
        ctx.fillText(ch.label, 12, baselineY - 2);
        ctx.fillStyle = "#7a7999";
        ctx.font = "600 9.5px Inter, Arial, sans-serif";
        ctx.fillText(ch.subtitle, 12, baselineY + 11);

        // Simulated 10 Hz Mu + 20 Hz Beta + subtle artifact component
        ctx.strokeStyle = profile.noisy ? "#e11d48" : ch.color;
        ctx.lineWidth = 1.85;
        ctx.beginPath();

        for (let x = 56; x <= width - 10; x += 2) {
          const t = (x - 56) / 36 + phase + idx * 1.1;
          const mu = Math.sin(t * 2.4) * baseAmp;
          const beta = Math.sin(t * 5.7 + 0.7) * (baseAmp * 0.42);
          const artifact = profile.noisy
            ? Math.sin(t * 14.3) * 10 + Math.cos(t * 21.1) * 6
            : Math.sin(t * 9.5) * 1.4;
          const y = baselineY + mu + beta + artifact;

          if (x === 56) {
            ctx.moveTo(x, y);
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
      });

      animId = requestAnimationFrame(draw);
    };

    animId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(animId);
  }, [profile]);

  const isC3Active = profile.activeNode === "C3" || profile.activeNode === "C3+C4";
  const isCzActive = profile.activeNode === "Cz";
  const isC4Active = profile.activeNode === "C4" || profile.activeNode === "C3+C4";

  return (
    <section className="eeg-monitor-card">
      {/* 4-Stage BCI Signal-to-Wheelchair Pipeline */}
      <div className="eeg-pipeline-bar" aria-label="EEG to Wheelchair pipeline">
        <div className="eeg-pipe-step is-active">
          <Waves size={14} />
          <div>
            <span>1. EEG Signal</span>
            <strong>{trialCode}</strong>
          </div>
        </div>
        <ArrowRight size={14} className="eeg-pipe-arrow" />
        <div className="eeg-pipe-step is-active">
          <Cpu size={14} />
          <div>
            <span>2. 7-Class Conformer</span>
            <strong>
              {manualOverride ? "Bypassed (Manual)" : `${predictedClass} (${confidence}%)`}
            </strong>
          </div>
        </div>
        <ArrowRight size={14} className="eeg-pipe-arrow" />
        <div className={`eeg-pipe-step ${(accepted || manualOverride) && !blockedObstacle ? "is-active" : "is-warn"}`}>
          <ShieldCheck size={14} />
          <div>
            <span>3. Safety Gate</span>
            <strong>
              {blockedObstacle
                ? `Blocked (${blockedObstacle})`
                : manualOverride
                ? "Manual Override"
                : accepted
                ? "Accepted"
                : "Rejected -> STOP"}
            </strong>
          </div>
        </div>
        <ArrowRight size={14} className="eeg-pipe-arrow" />
        <div className="eeg-pipe-step is-command">
          <Activity size={14} />
          <div>
            <span>4. Wheelchair</span>
            <strong>{activeCommand}</strong>
          </div>
        </div>
      </div>

      {/* Waveform + Motor Cortex Scalp Map */}
      <div className="eeg-monitor-body">
        <div className="eeg-wave-panel">
          <div className="eeg-wave-header">
            <span className="eeg-wave-title">
              <Waves size={15} />
              Motor-Cortex EEG Monitor (Simulated 8–30 Hz Mu/Beta)
            </span>
            <span className="eeg-wave-meta">{epochMeta}</span>
          </div>

          <canvas
            ref={canvasRef}
            width={520}
            height={168}
            className="eeg-wave-canvas"
          />

          <div className="eeg-wave-caption">
            <Brain size={14} />
            <span>
              <strong>{profile.activeRegion}:</strong> {profile.bandNote}
            </span>
          </div>
        </div>

        {/* Topographic C3-Cz-C4 Map */}
        <div className="eeg-cortex-panel">
          <span className="eeg-cortex-title">Motor Cortex Map</span>
          <svg
            viewBox="0 0 140 145"
            className="eeg-scalp-svg"
            role="img"
            aria-label="Topographic EEG electrode map showing C3, Cz, and C4"
          >
            {/* Nose marker */}
            <polygon points="70,6 62,20 78,20" fill="#cbd0ea" />
            {/* Ears */}
            <ellipse cx="14" cy="76" rx="5" ry="12" fill="#d7dcf2" />
            <ellipse cx="126" cy="76" rx="5" ry="12" fill="#d7dcf2" />
            {/* Head outline */}
            <circle
              cx="70"
              cy="76"
              r="52"
              fill="#f8f9fe"
              stroke="#bcc3e6"
              strokeWidth="2.5"
            />
            {/* Central sulcus guide */}
            <line
              x1="24"
              y1="76"
              x2="116"
              y2="76"
              stroke="#e3e6f6"
              strokeWidth="1.5"
              strokeDasharray="4 3"
            />

            {/* C3 Electrode (Left Hemisphere) */}
            <g>
              <circle
                cx="39"
                cy="76"
                r={isC3Active ? 15 : 11}
                fill={
                  profile.noisy
                    ? "#ffe4e6"
                    : isC3Active
                    ? "rgba(79, 70, 229, 0.22)"
                    : "#eef0fb"
                }
                stroke={profile.noisy ? "#e11d48" : isC3Active ? "#4f46e5" : "#9da5cc"}
                strokeWidth={isC3Active ? 2.5 : 1.5}
              />
              <text x="39" y="80" textAnchor="middle" className="eeg-node-text">
                C3
              </text>
            </g>

            {/* Cz Electrode (Midline) */}
            <g>
              <circle
                cx="70"
                cy="76"
                r={isCzActive ? 15 : 11}
                fill={
                  profile.noisy
                    ? "#ffe4e6"
                    : isCzActive
                    ? "rgba(16, 185, 129, 0.22)"
                    : "#eef0fb"
                }
                stroke={profile.noisy ? "#e11d48" : isCzActive ? "#059669" : "#9da5cc"}
                strokeWidth={isCzActive ? 2.5 : 1.5}
              />
              <text x="70" y="80" textAnchor="middle" className="eeg-node-text">
                Cz
              </text>
            </g>

            {/* C4 Electrode (Right Hemisphere) */}
            <g>
              <circle
                cx="101"
                cy="76"
                r={isC4Active ? 15 : 11}
                fill={
                  profile.noisy
                    ? "#ffe4e6"
                    : isC4Active
                    ? "rgba(147, 51, 234, 0.22)"
                    : "#eef0fb"
                }
                stroke={profile.noisy ? "#e11d48" : isC4Active ? "#9333ea" : "#9da5cc"}
                strokeWidth={isC4Active ? 2.5 : 1.5}
              />
              <text x="101" y="80" textAnchor="middle" className="eeg-node-text">
                C4
              </text>
            </g>
          </svg>
          <span className="eeg-cortex-legend">
            Contralateral ERD drives Left/Right; Cz drives Forward
          </span>
        </div>
      </div>
    </section>
  );
}

export default EEGSignalMonitor;
