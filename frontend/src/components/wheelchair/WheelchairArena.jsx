import { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Compass,
  Navigation,
  OctagonX,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
} from "lucide-react";
import "./WheelchairArena.css";

const ARENA_WIDTH = 560;
const ARENA_HEIGHT = 360;
const WHEELCHAIR_RADIUS = 20;

const INITIAL_POSE = {
  x: 280,
  y: 286,
  angle: -90, // facing North (up)
};

const ROOM_OBSTACLES = [
  { id: "desk", label: "Workstation", x: 34, y: 185, width: 98, height: 78 },
  { id: "table", label: "Lounge Table", x: 422, y: 175, width: 102, height: 86 },
  { id: "pillar", label: "Pillar", x: 188, y: 92, width: 48, height: 48 },
];

const TARGET_ZONE = {
  label: "Docking Zone",
  x: 416,
  y: 30,
  width: 112,
  height: 62,
};

function clampToArenaAndObstacles(nextX, nextY) {
  let clampedX = Math.max(
    WHEELCHAIR_RADIUS + 10,
    Math.min(ARENA_WIDTH - WHEELCHAIR_RADIUS - 10, nextX)
  );
  let clampedY = Math.max(
    WHEELCHAIR_RADIUS + 10,
    Math.min(ARENA_HEIGHT - WHEELCHAIR_RADIUS - 10, nextY)
  );

  let hitObstacle =
    clampedX !== nextX || clampedY !== nextY ? "Room Boundary" : null;

  for (const obs of ROOM_OBSTACLES) {
    const closestX = Math.max(obs.x, Math.min(clampedX, obs.x + obs.width));
    const closestY = Math.max(obs.y, Math.min(clampedY, obs.y + obs.height));
    const dx = clampedX - closestX;
    const dy = clampedY - closestY;
    const distSq = dx * dx + dy * dy;

    if (distSq < WHEELCHAIR_RADIUS * WHEELCHAIR_RADIUS) {
      hitObstacle = obs.label;
      const dist = Math.sqrt(distSq) || 0.001;
      const overlap = WHEELCHAIR_RADIUS - dist;
      clampedX += (dx / dist) * overlap;
      clampedY += (dy / dist) * overlap;
    }
  }

  return { x: clampedX, y: clampedY, hitObstacle };
}

function isInsideZone(x, y, zone) {
  return (
    x >= zone.x &&
    x <= zone.x + zone.width &&
    y >= zone.y &&
    y <= zone.y + zone.height
  );
}

function normalizeHeading(deg) {
  const mod = ((deg + 90) % 360 + 360) % 360;
  return Math.round(mod);
}

function WheelchairArena({
  activeCommand = "STOP",
  isSimRunning = true,
  commandSource = "EEG",
  onToggleSim,
  onReset,
  onManualCommand,
}) {
  const [pose, setPose] = useState(INITIAL_POSE);
  const [trail, setTrail] = useState([{ x: INITIAL_POSE.x, y: INITIAL_POSE.y }]);
  const [obstacleWarning, setObstacleWarning] = useState(null);

  const poseRef = useRef(INITIAL_POSE);

  useEffect(() => {
    if (!isSimRunning || activeCommand === "STOP") {
      return undefined;
    }

    let animationId = 0;
    let lastTime = performance.now();
    let lastTrailDist = 0;

    const step = (now) => {
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;

      const current = poseRef.current;
      let nextX = current.x;
      let nextY = current.y;
      let nextAngle = current.angle;
      let hit = null;

      if (activeCommand === "FORWARD") {
        const speedPxPerSec = 78;
        const rad = (current.angle * Math.PI) / 180;
        const candidateX = current.x + Math.cos(rad) * speedPxPerSec * dt;
        const candidateY = current.y + Math.sin(rad) * speedPxPerSec * dt;
        const resolved = clampToArenaAndObstacles(candidateX, candidateY);
        nextX = resolved.x;
        nextY = resolved.y;
        hit = resolved.hitObstacle;
      } else if (activeCommand === "LEFT") {
        const turnDegPerSec = 82;
        nextAngle = current.angle - turnDegPerSec * dt;
      } else if (activeCommand === "RIGHT") {
        const turnDegPerSec = 82;
        nextAngle = current.angle + turnDegPerSec * dt;
      }

      const movedDist = Math.hypot(nextX - current.x, nextY - current.y);
      const updatedPose = { x: nextX, y: nextY, angle: nextAngle };
      poseRef.current = updatedPose;
      setPose(updatedPose);
      setObstacleWarning(hit);

      lastTrailDist += movedDist;
      if (lastTrailDist >= 10) {
        lastTrailDist = 0;
        setTrail((prev) => [...prev.slice(-49), { x: nextX, y: nextY }]);
      }

      animationId = requestAnimationFrame(step);
    };

    animationId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(animationId);
  }, [activeCommand, isSimRunning]);

  const effectiveCommand = isSimRunning ? activeCommand : "STOP";
  const inDockingZone = isInsideZone(pose.x, pose.y, TARGET_ZONE);
  const headingDeg = normalizeHeading(pose.angle);

  const statusMeta = {
    FORWARD: {
      label: "MOVING FORWARD",
      speed: "0.85 m/s",
      tone: "forward",
    },
    LEFT: {
      label: "TURNING LEFT",
      speed: "0.40 rad/s",
      tone: "turn",
    },
    RIGHT: {
      label: "TURNING RIGHT",
      speed: "0.40 rad/s",
      tone: "turn",
    },
    STOP: {
      label: isSimRunning ? "STOPPED (SAFE NEUTRAL)" : "SIMULATION PAUSED",
      speed: "0.00 m/s",
      tone: "stop",
    },
  }[effectiveCommand];

  const trailPoints = trail.map((pt) => `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(" ");

  return (
    <div className="wc-arena-card">
      <div className="wc-arena-header">
        <div className="wc-arena-title-group">
          <span className="wc-arena-eyebrow">
            <Navigation size={14} />
            VIRTUAL 2D WHEELCHAIR SIMULATOR
          </span>
          <h2>Assistive Navigation Arena</h2>
        </div>

        <div className={`wc-status-badge wc-status-${statusMeta.tone}`}>
          <span className="wc-status-pulse" />
          {statusMeta.label}
        </div>
      </div>

      {/* Telemetry Strip */}
      <div className="wc-telemetry-strip">
        <div className="wc-telemetry-item">
          <span className="wc-telemetry-label">Active Command</span>
          <strong className={`wc-cmd-pill wc-cmd-${effectiveCommand.toLowerCase()}`}>
            {effectiveCommand}
          </strong>
        </div>
        <div className="wc-telemetry-item">
          <span className="wc-telemetry-label">Speed</span>
          <strong>{statusMeta.speed}</strong>
        </div>
        <div className="wc-telemetry-item">
          <span className="wc-telemetry-label">
            <Compass size={13} /> Heading
          </span>
          <strong>{headingDeg}°</strong>
        </div>
        <div className="wc-telemetry-item">
          <span className="wc-telemetry-label">Position (X, Y)</span>
          <strong>
            {Math.round(pose.x)}, {Math.round(pose.y)}
          </strong>
        </div>
        <div className="wc-telemetry-item">
          <span className="wc-telemetry-label">Input Source</span>
          <strong>{commandSource}</strong>
        </div>
      </div>

      {/* Virtual Room SVG */}
      <div className="wc-canvas-frame">
        <svg
          className="wc-svg"
          viewBox={`0 0 ${ARENA_WIDTH} ${ARENA_HEIGHT}`}
          role="img"
          aria-label="Virtual 2D wheelchair simulation arena"
        >
          <defs>
            <pattern
              id="wc-grid"
              width="40"
              height="40"
              patternUnits="userSpaceOnUse"
            >
              <path
                d="M 40 0 L 0 0 0 40"
                fill="none"
                stroke="#e2e6f5"
                strokeWidth="1"
              />
            </pattern>
            <linearGradient id="wc-beam" x1="0%" y1="50%" x2="100%" y2="50%">
              <stop offset="0%" stopColor="#7c3aed" stopOpacity="0.34" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
            </linearGradient>
          </defs>

          {/* Floor + Grid */}
          <rect
            x="0"
            y="0"
            width={ARENA_WIDTH}
            height={ARENA_HEIGHT}
            rx="16"
            fill="#f8f9fe"
          />
          <rect
            x="0"
            y="0"
            width={ARENA_WIDTH}
            height={ARENA_HEIGHT}
            rx="16"
            fill="url(#wc-grid)"
          />

          {/* Room Perimeter Wall */}
          <rect
            x="8"
            y="8"
            width={ARENA_WIDTH - 16}
            height={ARENA_HEIGHT - 16}
            rx="12"
            fill="none"
            stroke="#c7cde8"
            strokeWidth="3"
          />

          {/* Docking Target Zone */}
          <g>
            <rect
              x={TARGET_ZONE.x}
              y={TARGET_ZONE.y}
              width={TARGET_ZONE.width}
              height={TARGET_ZONE.height}
              rx="12"
              fill={inDockingZone ? "rgba(16, 185, 129, 0.22)" : "rgba(124, 58, 237, 0.08)"}
              stroke={inDockingZone ? "#10b981" : "#8b5cf6"}
              strokeWidth="2"
              strokeDasharray="6 4"
            />
            <text
              x={TARGET_ZONE.x + TARGET_ZONE.width / 2}
              y={TARGET_ZONE.y + TARGET_ZONE.height / 2 + 4}
              textAnchor="middle"
              className="wc-zone-label"
              fill={inDockingZone ? "#047857" : "#5b48c7"}
            >
              {inDockingZone ? "DOCKED ✓" : TARGET_ZONE.label}
            </text>
          </g>

          {/* Room Obstacles */}
          {ROOM_OBSTACLES.map((obs) => (
            <g key={obs.id}>
              <rect
                x={obs.x}
                y={obs.y}
                width={obs.width}
                height={obs.height}
                rx="10"
                fill="#e9ecf8"
                stroke="#b8c0e0"
                strokeWidth="2"
              />
              <text
                x={obs.x + obs.width / 2}
                y={obs.y + obs.height / 2 + 4}
                textAnchor="middle"
                className="wc-obstacle-label"
              >
                {obs.label}
              </text>
            </g>
          ))}

          {/* Start Marker */}
          <circle
            cx={INITIAL_POSE.x}
            cy={INITIAL_POSE.y}
            r="6"
            fill="rgba(124, 58, 237, 0.22)"
            stroke="#7c3aed"
            strokeWidth="1.5"
          />

          {/* Movement Trail */}
          {trail.length > 1 && (
            <polyline
              points={trailPoints}
              fill="none"
              stroke="#7c3aed"
              strokeWidth="3"
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeDasharray="5 5"
              opacity="0.65"
            />
          )}

          {/* Top-down Virtual Wheelchair */}
          <g transform={`translate(${pose.x}, ${pose.y}) rotate(${pose.angle})`}>
            {/* Forward Guidance Cone */}
            <polygon
              points="16,-12 72,-28 72,28 16,12"
              fill="url(#wc-beam)"
              opacity={effectiveCommand === "FORWARD" ? 0.95 : 0.4}
            />

            {/* Status Aura */}
            <circle
              cx="0"
              cy="0"
              r="25"
              fill={
                effectiveCommand === "STOP"
                  ? "rgba(244, 63, 94, 0.14)"
                  : effectiveCommand === "FORWARD"
                  ? "rgba(16, 185, 129, 0.16)"
                  : "rgba(99, 102, 241, 0.18)"
              }
            />

            {/* Left & Right Main Drive Wheels (top/bottom in local +X facing frame) */}
            <rect
              x="-13"
              y="-20"
              width="24"
              height="6"
              rx="3"
              fill="#272946"
            />
            <rect
              x="-13"
              y="14"
              width="24"
              height="6"
              rx="3"
              fill="#272946"
            />

            {/* Front Caster Wheels */}
            <circle cx="14" cy="-11" r="3.2" fill="#4f46e5" />
            <circle cx="14" cy="11" r="3.2" fill="#4f46e5" />

            {/* Wheelchair Seat & Frame */}
            <rect
              x="-12"
              y="-13"
              width="24"
              height="26"
              rx="6"
              fill="#6d4aff"
              stroke="#ffffff"
              strokeWidth="2"
            />

            {/* Backrest */}
            <rect
              x="-15"
              y="-12"
              width="6"
              height="24"
              rx="3"
              fill="#312e81"
            />

            {/* Armrests */}
            <rect x="-8" y="-15" width="16" height="3.5" rx="1.5" fill="#c4b5fd" />
            <rect x="-8" y="11.5" width="16" height="3.5" rx="1.5" fill="#c4b5fd" />

            {/* Forward Heading Indicator */}
            <polygon
              points="14,0 5,-6 5,6"
              fill="#ffffff"
            />
          </g>
        </svg>

        {obstacleWarning && (
          <div className="wc-obstacle-alert">
            <ShieldAlert size={16} />
            <span>Safety Guard: Contact with {obstacleWarning}</span>
          </div>
        )}
      </div>

      {/* Directional Controls & Sim Actions */}
      <div className="wc-controls-bar">
        <div className="wc-dpad" role="group" aria-label="Wheelchair directional controls">
          <button
            type="button"
            className={`wc-dir-btn ${effectiveCommand === "LEFT" ? "is-active" : ""}`}
            onClick={() => onManualCommand?.("LEFT")}
          >
            <ArrowLeft size={16} />
            LEFT
          </button>
          <button
            type="button"
            className={`wc-dir-btn ${effectiveCommand === "FORWARD" ? "is-active" : ""}`}
            onClick={() => onManualCommand?.("FORWARD")}
          >
            <ArrowUp size={16} />
            FORWARD
          </button>
          <button
            type="button"
            className={`wc-dir-btn ${effectiveCommand === "RIGHT" ? "is-active" : ""}`}
            onClick={() => onManualCommand?.("RIGHT")}
          >
            <ArrowRight size={16} />
            RIGHT
          </button>
          <button
            type="button"
            className={`wc-dir-btn wc-dir-stop ${effectiveCommand === "STOP" ? "is-active" : ""}`}
            onClick={() => onManualCommand?.("STOP")}
          >
            <OctagonX size={16} />
            STOP
          </button>
        </div>

        <div className="wc-sim-actions">
          <button
            type="button"
            className="wc-action-btn wc-action-primary"
            onClick={onToggleSim}
          >
            {isSimRunning ? <Pause size={16} /> : <Play size={16} />}
            {isSimRunning ? "Pause Sim" : "Start Sim"}
          </button>

          <button
            type="button"
            className="wc-action-btn"
            onClick={() => {
              poseRef.current = INITIAL_POSE;
              setPose(INITIAL_POSE);
              setTrail([{ x: INITIAL_POSE.x, y: INITIAL_POSE.y }]);
              setObstacleWarning(null);
              onReset?.();
            }}
          >
            <RotateCcw size={16} />
            Reset
          </button>
        </div>
      </div>
    </div>
  );
}

export default WheelchairArena;
