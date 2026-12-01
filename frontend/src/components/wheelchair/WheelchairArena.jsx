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
  Route,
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

function clampToArenaAndObstacles(nextX, nextY, extraMargin = 0) {
  const margin = WHEELCHAIR_RADIUS + extraMargin;
  let clampedX = Math.max(
    margin + 10,
    Math.min(ARENA_WIDTH - margin - 10, nextX)
  );
  let clampedY = Math.max(
    margin + 10,
    Math.min(ARENA_HEIGHT - margin - 10, nextY)
  );

  let hitObstacle =
    clampedX !== nextX || clampedY !== nextY ? "Room Boundary" : null;

  for (const obs of ROOM_OBSTACLES) {
    const closestX = Math.max(obs.x, Math.min(clampedX, obs.x + obs.width));
    const closestY = Math.max(obs.y, Math.min(clampedY, obs.y + obs.height));
    const dx = clampedX - closestX;
    const dy = clampedY - closestY;
    const distSq = dx * dx + dy * dy;

    if (distSq < margin * margin) {
      hitObstacle = obs.label;
      const dist = Math.sqrt(distSq) || 0.001;
      const overlap = margin - dist;
      clampedX += (dx / dist) * overlap;
      clampedY += (dy / dist) * overlap;
    }
  }

  return { x: clampedX, y: clampedY, hitObstacle };
}

function probeForwardClearance(x, y, angleDeg, distance = 28) {
  const rad = (angleDeg * Math.PI) / 180;
  for (let d = 8; d <= distance; d += 6) {
    const px = x + Math.cos(rad) * d;
    const py = y + Math.sin(rad) * d;
    const check = clampToArenaAndObstacles(px, py, 2);
    if (check.hitObstacle) {
      return { clear: false, blockedBy: check.hitObstacle };
    }
  }
  return { clear: true, blockedBy: null };
}

function chooseAlternateDetour(x, y, currentAngle) {
  const targetCenterX = TARGET_ZONE.x + TARGET_ZONE.width / 2;
  const targetCenterY = TARGET_ZONE.y + TARGET_ZONE.height / 2;
  const candidateOffsets = [-55, 55, -85, 85, -115, 115];

  let bestOption = null;

  for (const offset of candidateOffsets) {
    const testAngle = currentAngle + offset;
    const shortProbe = probeForwardClearance(x, y, testAngle, 48);
    if (!shortProbe.clear) continue;

    const longProbe = probeForwardClearance(x, y, testAngle, 86);
    const rad = (testAngle * Math.PI) / 180;
    const lookX = x + Math.cos(rad) * 56;
    const lookY = y + Math.sin(rad) * 56;
    const distToGoal = Math.hypot(targetCenterX - lookX, targetCenterY - lookY);

    // Prefer long clear corridors, smaller deviations, and progress toward Docking Zone
    const score =
      (longProbe.clear ? 220 : 0) - Math.abs(offset) * 0.8 - distToGoal * 0.25;

    if (!bestOption || score > bestOption.score) {
      bestOption = {
        turnDir: offset < 0 ? "LEFT" : "RIGHT",
        minTurn: Math.max(42, Math.abs(offset) * 0.75),
        score,
      };
    }
  }

  return bestOption;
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
  onObstacleEvent,
}) {
  const [pose, setPose] = useState(INITIAL_POSE);
  const [trail, setTrail] = useState([{ x: INITIAL_POSE.x, y: INITIAL_POSE.y }]);
  const [obstacleWarning, setObstacleWarning] = useState(null);
  const [showManualOverride, setShowManualOverride] = useState(false);
  const [autoAvoid, setAutoAvoid] = useState(true);
  const [avoidanceBanner, setAvoidanceBanner] = useState(null);

  const poseRef = useRef(INITIAL_POSE);
  const avoidanceRef = useRef(null);
  const onObstacleEventRef = useRef(onObstacleEvent);

  useEffect(() => {
    onObstacleEventRef.current = onObstacleEvent;
  }, [onObstacleEvent]);

  useEffect(() => {
    if (!isSimRunning || activeCommand === "STOP") {
      avoidanceRef.current = null;
      return undefined;
    }

    if (activeCommand !== "FORWARD") {
      avoidanceRef.current = null;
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
        // 1. If currently executing an alternate detour around an obstacle
        if (avoidanceRef.current) {
          const av = avoidanceRef.current;

          if (av.phase === "TURN") {
            const turnStep = 96 * dt;
            nextAngle =
              av.turnDir === "LEFT"
                ? current.angle - turnStep
                : current.angle + turnStep;
            av.turnedDeg += turnStep;

            const aheadCheck = probeForwardClearance(
              current.x,
              current.y,
              nextAngle,
              46
            );

            if (av.turnedDeg >= av.minTurn && aheadCheck.clear) {
              av.phase = "BYPASS";
              av.forwardDist = 0;
              setAvoidanceBanner({
                mode: "BYPASS",
                command: "FORWARD",
                message: `Clear path found — bypassing ${av.obstacle}`,
              });
            } else if (av.turnedDeg >= 145) {
              // Cornered on all sides: stop command safely
              avoidanceRef.current = null;
              setAvoidanceBanner(null);
              setObstacleWarning(av.obstacle);
              onObstacleEventRef.current?.({
                type: "STOP",
                obstacle: av.obstacle,
              });
              return;
            }
          } else if (av.phase === "BYPASS") {
            const speedPxPerSec = 78;
            const rad = (current.angle * Math.PI) / 180;
            const aheadBypass = probeForwardClearance(
              current.x,
              current.y,
              current.angle,
              24
            );

            if (!aheadBypass.clear) {
              // Another obstacle encountered during bypass
              const newDetour = chooseAlternateDetour(
                current.x,
                current.y,
                current.angle
              );
              if (newDetour) {
                avoidanceRef.current = {
                  phase: "TURN",
                  turnDir: newDetour.turnDir,
                  minTurn: newDetour.minTurn,
                  obstacle: aheadBypass.blockedBy,
                  turnedDeg: 0,
                  forwardDist: 0,
                };
                setAvoidanceBanner({
                  mode: "TURN",
                  command: newDetour.turnDir,
                  message: `Blocked by ${aheadBypass.blockedBy} — rerouting ${newDetour.turnDir}`,
                });
              } else {
                avoidanceRef.current = null;
                setAvoidanceBanner(null);
                setObstacleWarning(aheadBypass.blockedBy);
                onObstacleEventRef.current?.({
                  type: "STOP",
                  obstacle: aheadBypass.blockedBy,
                });
                return;
              }
            } else {
              const candidateX = current.x + Math.cos(rad) * speedPxPerSec * dt;
              const candidateY = current.y + Math.sin(rad) * speedPxPerSec * dt;
              const resolved = clampToArenaAndObstacles(candidateX, candidateY);
              nextX = resolved.x;
              nextY = resolved.y;
              av.forwardDist += Math.hypot(nextX - current.x, nextY - current.y);

              if (av.forwardDist >= 56) {
                avoidanceRef.current = null;
                setAvoidanceBanner(null);
              }
            }
          }
        } else {
          // 2. Normal FORWARD motion: proactively check clearance ahead first
          const forwardCheck = probeForwardClearance(
            current.x,
            current.y,
            current.angle,
            26
          );

          if (!forwardCheck.clear) {
            hit = forwardCheck.blockedBy;

            if (autoAvoid) {
              const detour = chooseAlternateDetour(
                current.x,
                current.y,
                current.angle
              );

              if (detour) {
                avoidanceRef.current = {
                  phase: "TURN",
                  turnDir: detour.turnDir,
                  minTurn: detour.minTurn,
                  obstacle: forwardCheck.blockedBy,
                  turnedDeg: 0,
                  forwardDist: 0,
                };
                setAvoidanceBanner({
                  mode: "TURN",
                  command: detour.turnDir,
                  message: `Stopped FORWARD at ${forwardCheck.blockedBy} — rerouting ${detour.turnDir}`,
                });
                onObstacleEventRef.current?.({
                  type: "REROUTE",
                  obstacle: forwardCheck.blockedBy,
                  turnDir: detour.turnDir,
                });
              } else {
                setObstacleWarning(forwardCheck.blockedBy);
                onObstacleEventRef.current?.({
                  type: "STOP",
                  obstacle: forwardCheck.blockedBy,
                });
                return;
              }
            } else {
              // Smart reroute disabled: halt FORWARD command immediately
              setObstacleWarning(forwardCheck.blockedBy);
              onObstacleEventRef.current?.({
                type: "STOP",
                obstacle: forwardCheck.blockedBy,
              });
              return;
            }
          } else {
            const speedPxPerSec = 78;
            const rad = (current.angle * Math.PI) / 180;
            const candidateX = current.x + Math.cos(rad) * speedPxPerSec * dt;
            const candidateY = current.y + Math.sin(rad) * speedPxPerSec * dt;
            const resolved = clampToArenaAndObstacles(candidateX, candidateY);
            nextX = resolved.x;
            nextY = resolved.y;

            if (resolved.hitObstacle) {
              setObstacleWarning(resolved.hitObstacle);
              onObstacleEventRef.current?.({
                type: "STOP",
                obstacle: resolved.hitObstacle,
              });
              return;
            }
            setAvoidanceBanner(null);
          }
        }
      } else if (activeCommand === "LEFT") {
        const turnDegPerSec = 82;
        nextAngle = current.angle - turnDegPerSec * dt;
        setAvoidanceBanner(null);
      } else if (activeCommand === "RIGHT") {
        const turnDegPerSec = 82;
        nextAngle = current.angle + turnDegPerSec * dt;
        setAvoidanceBanner(null);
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
  }, [activeCommand, autoAvoid, isSimRunning]);

  const activeAvoidanceBanner =
    isSimRunning && activeCommand === "FORWARD" ? avoidanceBanner : null;

  const effectiveCommand = !isSimRunning
    ? "STOP"
    : activeAvoidanceBanner?.command || activeCommand;
  const inDockingZone = isInsideZone(pose.x, pose.y, TARGET_ZONE);
  const headingDeg = normalizeHeading(pose.angle);

  const statusMeta = activeAvoidanceBanner
    ? {
        label:
          activeAvoidanceBanner.mode === "TURN"
            ? `REROUTING ${activeAvoidanceBanner.command}`
            : "BYPASSING OBSTACLE",
        speed: activeAvoidanceBanner.mode === "TURN" ? "0.45 rad/s" : "0.85 m/s",
        tone: "reroute",
      }
    : {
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

  const trailPoints = trail
    .map((pt) => `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
    .join(" ");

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
          <strong>{activeAvoidanceBanner ? "Smart Detour" : commandSource}</strong>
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
              fill={
                inDockingZone
                  ? "rgba(16, 185, 129, 0.22)"
                  : "rgba(124, 58, 237, 0.08)"
              }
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
            {/* Forward Guidance & Proximity Sensor Cone */}
            <polygon
              points="16,-12 72,-28 72,28 16,12"
              fill="url(#wc-beam)"
              opacity={effectiveCommand === "FORWARD" ? 0.95 : 0.4}
            />
            <path
              d="M 28 -18 Q 36 0 28 18"
              fill="none"
              stroke={
                obstacleWarning
                  ? "#e11d48"
                  : activeAvoidanceBanner
                  ? "#d97706"
                  : "#6366f1"
              }
              strokeWidth="2"
              strokeDasharray="3 3"
              opacity="0.8"
            />

            {/* Status Aura */}
            <circle
              cx="0"
              cy="0"
              r="25"
              fill={
                activeAvoidanceBanner
                  ? "rgba(245, 158, 11, 0.18)"
                  : effectiveCommand === "STOP"
                  ? "rgba(244, 63, 94, 0.14)"
                  : effectiveCommand === "FORWARD"
                  ? "rgba(16, 185, 129, 0.16)"
                  : "rgba(99, 102, 241, 0.18)"
              }
            />

            {/* Left & Right Main Drive Wheels */}
            <rect x="-13" y="-20" width="24" height="6" rx="3" fill="#272946" />
            <rect x="-13" y="14" width="24" height="6" rx="3" fill="#272946" />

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
            <rect x="-15" y="-12" width="6" height="24" rx="3" fill="#312e81" />

            {/* Armrests */}
            <rect x="-8" y="-15" width="16" height="3.5" rx="1.5" fill="#c4b5fd" />
            <rect x="-8" y="11.5" width="16" height="3.5" rx="1.5" fill="#c4b5fd" />

            {/* Forward Heading Indicator */}
            <polygon points="14,0 5,-6 5,6" fill="#ffffff" />
          </g>
        </svg>

        {activeAvoidanceBanner && (
          <div className="wc-reroute-alert">
            <Route size={16} />
            <span>{activeAvoidanceBanner.message}</span>
          </div>
        )}

        {!activeAvoidanceBanner && obstacleWarning && (
          <div className="wc-obstacle-alert">
            <ShieldAlert size={16} />
            <span>
              Blocked by {obstacleWarning} — FORWARD command halted (STOP)
            </span>
          </div>
        )}
      </div>

      {/* EEG-Driven Directional Indicators + Sim Actions */}
      <div className="wc-controls-bar">
        <div
          className="wc-dpad"
          role="group"
          aria-label="Wheelchair directional command status"
        >
          {[
            { cmd: "LEFT", Icon: ArrowLeft },
            { cmd: "FORWARD", Icon: ArrowUp },
            { cmd: "RIGHT", Icon: ArrowRight },
            { cmd: "STOP", Icon: OctagonX, isStop: true },
          ].map(({ cmd, Icon, isStop }) => {
            const isActive = effectiveCommand === cmd;
            if (showManualOverride) {
              return (
                <button
                  key={cmd}
                  type="button"
                  className={`wc-dir-btn ${isStop ? "wc-dir-stop" : ""} ${
                    isActive ? "is-active" : ""
                  }`}
                  onClick={() => {
                    avoidanceRef.current = null;
                    setAvoidanceBanner(null);
                    setObstacleWarning(null);
                    onManualCommand?.(cmd);
                  }}
                >
                  <Icon size={16} />
                  {cmd}
                </button>
              );
            }
            return (
              <div
                key={cmd}
                className={`wc-dir-indicator ${isStop ? "wc-dir-stop" : ""} ${
                  isActive ? "is-active" : ""
                }`}
              >
                <Icon size={16} />
                {cmd}
              </div>
            );
          })}
        </div>

        <div className="wc-sim-actions">
          <button
            type="button"
            className={`wc-action-btn ${autoAvoid ? "wc-action-reroute" : ""}`}
            onClick={() => {
              avoidanceRef.current = null;
              setAvoidanceBanner(null);
              setAutoAvoid((prev) => !prev);
            }}
            title="Automatically stop blocked FORWARD and steer around obstacles"
          >
            <Route size={15} />
            Smart Reroute: {autoAvoid ? "ON" : "OFF"}
          </button>

          <button
            type="button"
            className={`wc-action-btn ${showManualOverride ? "wc-action-warn" : ""}`}
            onClick={() => setShowManualOverride((prev) => !prev)}
            title="Toggle manual directional override for simulator testing"
          >
            {showManualOverride ? "Lock to EEG Only" : "Manual Override"}
          </button>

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
              avoidanceRef.current = null;
              poseRef.current = INITIAL_POSE;
              setPose(INITIAL_POSE);
              setTrail([{ x: INITIAL_POSE.x, y: INITIAL_POSE.y }]);
              setObstacleWarning(null);
              setAvoidanceBanner(null);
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
