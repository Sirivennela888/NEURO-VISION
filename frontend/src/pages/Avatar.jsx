import { Component, useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { VRMLoaderPlugin } from "@pixiv/three-vrm";
import {
  Activity,
  ArrowLeft,
  Brain,
  CheckCircle2,
  FileAudio,
  Loader2,
  Play,
  RotateCcw,
  Sparkles,
  Upload,
} from "lucide-react";
import {
  SEVEN_CLASS_LABELS,
  getFeatureActions,
  getModelStatus,
  predictEegFile,
  validateEegFileClient,
} from "../services/api";
import "./Avatar.css";

const ANIMATION_DESCRIPTIONS = {
  Idle: "Standing ready — upload an EDF recording and click Launch.",
  "Left Fist":
    "Left arm relaxed at side; curling all five left fingers into a clenching fist.",
  "Right Fist":
    "Right arm relaxed at side; curling all five right fingers into a clenching fist.",
  "Both Fists":
    "Both arms relaxed at sides; curling both hands into synchronized clenching fists.",
  "Left Hand": "Moving left arm outward and performing an open-hand gesture.",
  "Right Hand": "Moving right arm outward and performing an open-hand gesture.",
  "Both Feet": "Upper body natural; alternating leg and foot stepping motion.",
  Tongue:
    "Mouth-articulation VRM facial expressions (aa/oh) — VRM 1.0 rig has no tongue bone/blendshape.",
};

class StageErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, message: error?.message || "3D rendering error" };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{ padding: "40px", textAlign: "center", color: "#fecaca" }}>
          Unable to initialize 3D WebGL scene: {this.state.message}
        </div>
      );
    }
    return this.props.children;
  }
}

const FINGER_NAMES = ["Index", "Middle", "Ring", "Little"];
const FINGER_SEGMENTS = ["Proximal", "Intermediate", "Distal"];

function applyFingerCurl(humanoid, side, targetCurl, spread, lerpFactor) {
  const sign = side === "left" ? -1 : 1;
  FINGER_NAMES.forEach((finger, idx) => {
    FINGER_SEGMENTS.forEach((seg, sIdx) => {
      const node = humanoid.getNormalizedBoneNode(`${side}${finger}${seg}`);
      if (!node) return;
      const segFactor = sIdx === 0 ? 1.0 : sIdx === 1 ? 1.12 : 0.9;
      const targetZ = sign * targetCurl * segFactor;
      const targetY = spread ? sign * (idx - 1.5) * 0.05 : 0;
      node.rotation.z = THREE.MathUtils.lerp(node.rotation.z, targetZ, lerpFactor);
      node.rotation.y = THREE.MathUtils.lerp(node.rotation.y, targetY, lerpFactor);
    });
  });

  const thumbMeta = humanoid.getNormalizedBoneNode(`${side}ThumbMetacarpal`);
  const thumbProx = humanoid.getNormalizedBoneNode(`${side}ThumbProximal`);
  const thumbDist = humanoid.getNormalizedBoneNode(`${side}ThumbDistal`);
  if (thumbMeta) {
    thumbMeta.rotation.y = THREE.MathUtils.lerp(
      thumbMeta.rotation.y,
      sign * targetCurl * 0.45,
      lerpFactor
    );
  }
  if (thumbProx) {
    thumbProx.rotation.z = THREE.MathUtils.lerp(
      thumbProx.rotation.z,
      sign * targetCurl * 0.45,
      lerpFactor
    );
  }
  if (thumbDist) {
    thumbDist.rotation.z = THREE.MathUtils.lerp(
      thumbDist.rotation.z,
      sign * targetCurl * 0.6,
      lerpFactor
    );
  }
}

function lerpBone(node, rx, ry, rz, alpha) {
  if (!node) return;
  node.rotation.x = THREE.MathUtils.lerp(node.rotation.x, rx, alpha);
  node.rotation.y = THREE.MathUtils.lerp(node.rotation.y, ry, alpha);
  node.rotation.z = THREE.MathUtils.lerp(node.rotation.z, rz, alpha);
}

function updateVRMPose(vrm, targetState, t, delta) {
  const alpha = Math.min(1, delta * 7.5);
  const humanoid = vrm.humanoid;
  const bone = (name) => humanoid.getNormalizedBoneNode(name);

  const hips = bone("hips");
  const chest = bone("chest");
  const head = bone("head");
  const leftShoulder = bone("leftShoulder");
  const leftUpperArm = bone("leftUpperArm");
  const leftLowerArm = bone("leftLowerArm");
  const leftHand = bone("leftHand");
  const rightShoulder = bone("rightShoulder");
  const rightUpperArm = bone("rightUpperArm");
  const rightLowerArm = bone("rightLowerArm");
  const rightHand = bone("rightHand");
  const leftUpperLeg = bone("leftUpperLeg");
  const leftLowerLeg = bone("leftLowerLeg");
  const leftFoot = bone("leftFoot");
  const rightUpperLeg = bone("rightUpperLeg");
  const rightLowerLeg = bone("rightLowerLeg");
  const rightFoot = bone("rightFoot");

  // Relaxed natural standing posture (arms down at sides)
  const lShldr = [0, 0, 0];
  const rShldr = [0, 0, 0];
  let lArm = [0.06, -0.05, -1.25];
  let lFore = [0, -0.15, 0];
  let lWrist = [0, 0, 0];
  let lCurl = 0.12;
  let lSpread = false;

  let rArm = [0.06, 0.05, 1.25];
  let rFore = [0, 0.15, 0];
  let rWrist = [0, 0, 0];
  let rCurl = 0.12;
  let rSpread = false;

  let lLeg = [0, 0, 0.03];
  let lKnee = [0, 0, 0];
  let lAnkle = [0, 0, 0];
  let rLeg = [0, 0, -0.03];
  let rKnee = [0, 0, 0];
  let rAnkle = [0, 0, 0];

  let headRot = [0.02, Math.sin(t * 0.7) * 0.05, 0];
  const chestRot = [Math.sin(t * 1.6) * 0.02, 0, 0];
  let hipPosY = 0;

  // Fist classes: arms remain relaxed down at sides; only fingers curl & clench subtly
  if (targetState === "Left Fist" || targetState === "Both Fists") {
    const clench = Math.sin(t * 5.5);
    lCurl = 1.32 + clench * 0.12;
    lWrist = [0, 0, -0.08 + clench * 0.06];
  }

  if (targetState === "Right Fist" || targetState === "Both Fists") {
    const clench = Math.sin(t * 5.5);
    rCurl = 1.32 + clench * 0.12;
    rWrist = [0, 0, 0.08 - clench * 0.06];
  }

  // Open-hand classes: move arm outward with open hand gesture
  if (targetState === "Left Hand") {
    const wave = Math.sin(t * 3.8) * 0.22;
    lArm = [-0.1, -0.55, -0.45];
    lFore = [0, -0.55, 0];
    lWrist = [0, 0, -0.25 + wave];
    lCurl = 0.02;
    lSpread = true;
  }

  if (targetState === "Right Hand") {
    const wave = Math.sin(t * 3.8) * 0.22;
    rArm = [-0.1, 0.55, 0.45];
    rFore = [0, 0.55, 0];
    rWrist = [0, 0, 0.25 + wave];
    rCurl = 0.02;
    rSpread = true;
  }

  // Both Feet: natural upper body, animate legs and feet
  if (targetState === "Both Feet") {
    const step = Math.sin(t * 4.2);
    const opp = -step;
    lLeg = [step * 0.42, 0, 0.04];
    lKnee = [-Math.max(0, step) * 0.72, 0, 0];
    lAnkle = [Math.max(0, -step) * 0.2, 0, 0];

    rLeg = [opp * 0.42, 0, -0.04];
    rKnee = [-Math.max(0, opp) * 0.72, 0, 0];
    rAnkle = [Math.max(0, -opp) * 0.2, 0, 0];

    hipPosY = Math.abs(Math.cos(t * 4.2)) * 0.045;
  }

  // Tongue: supported VRM facial expressions for mouth gesture, natural standing body
  if (targetState === "Tongue") {
    headRot = [0.06 + Math.sin(t * 3.0) * 0.06, Math.sin(t * 1.5) * 0.12, 0.04];
  }

  lerpBone(leftShoulder, lShldr[0], lShldr[1], lShldr[2], alpha);
  lerpBone(leftUpperArm, lArm[0], lArm[1], lArm[2], alpha);
  lerpBone(leftLowerArm, lFore[0], lFore[1], lFore[2], alpha);
  lerpBone(leftHand, lWrist[0], lWrist[1], lWrist[2], alpha);
  applyFingerCurl(humanoid, "left", lCurl, lSpread, alpha);

  lerpBone(rightShoulder, rShldr[0], rShldr[1], rShldr[2], alpha);
  lerpBone(rightUpperArm, rArm[0], rArm[1], rArm[2], alpha);
  lerpBone(rightLowerArm, rFore[0], rFore[1], rFore[2], alpha);
  lerpBone(rightHand, rWrist[0], rWrist[1], rWrist[2], alpha);
  applyFingerCurl(humanoid, "right", rCurl, rSpread, alpha);

  lerpBone(leftUpperLeg, lLeg[0], lLeg[1], lLeg[2], alpha);
  lerpBone(leftLowerLeg, lKnee[0], lKnee[1], lKnee[2], alpha);
  lerpBone(leftFoot, lAnkle[0], lAnkle[1], lAnkle[2], alpha);

  lerpBone(rightUpperLeg, rLeg[0], rLeg[1], rLeg[2], alpha);
  lerpBone(rightLowerLeg, rKnee[0], rKnee[1], rKnee[2], alpha);
  lerpBone(rightFoot, rAnkle[0], rAnkle[1], rAnkle[2], alpha);

  lerpBone(head, headRot[0], headRot[1], headRot[2], alpha);
  lerpBone(chest, chestRot[0], chestRot[1], chestRot[2], alpha);
  if (hips) {
    hips.position.y = THREE.MathUtils.lerp(hips.position.y, 0.9 + hipPosY, alpha);
  }

  if (vrm.expressionManager) {
    const blinkCycle = t % 4.2;
    const blinkVal =
      blinkCycle > 4.05 ? Math.sin(((blinkCycle - 4.05) / 0.15) * Math.PI) : 0;
    vrm.expressionManager.setValue("blink", blinkVal);

    if (targetState === "Tongue") {
      const mouthWave = 0.5 + 0.5 * Math.sin(t * 6.0);
      vrm.expressionManager.setValue("aa", 0.45 + 0.55 * mouthWave);
      vrm.expressionManager.setValue("oh", 0.35 * (1 - mouthWave));
      vrm.expressionManager.setValue("happy", 0.25);
    } else {
      vrm.expressionManager.setValue("aa", 0);
      vrm.expressionManager.setValue("oh", 0);
      vrm.expressionManager.setValue("happy", 0.08);
    }
  }

  vrm.update(delta);
}

function VRMStage({ activeClass, predictionKey }) {
  const containerRef = useRef(null);
  const stateRef = useRef({ activeClass, resetRemaining: 0, lastKey: null });
  const vrmRef = useRef(null);
  const [vrmLoading, setVrmLoading] = useState(true);
  const [vrmError, setVrmError] = useState("");

  useEffect(() => {
    stateRef.current.activeClass = activeClass;
    if (stateRef.current.lastKey !== predictionKey) {
      stateRef.current.lastKey = predictionKey;
      stateRef.current.resetRemaining = 0.22;
      if (vrmRef.current?.expressionManager) {
        vrmRef.current.expressionManager.setValue("aa", 0);
        vrmRef.current.expressionManager.setValue("oh", 0);
        vrmRef.current.expressionManager.setValue("happy", 0);
      }
    }
  }, [activeClass, predictionKey]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return undefined;

    let disposed = false;
    const scene = new THREE.Scene();

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 520;

    const camera = new THREE.PerspectiveCamera(35, width / height, 0.1, 30);
    camera.position.set(0, 1.08, 4.05);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(width, height);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.78, 0);
    controls.enablePan = false;
    controls.enableZoom = true;
    controls.update();

    const ambient = new THREE.AmbientLight(0xffffff, 1.35);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.85);
    keyLight.position.set(2.5, 4.5, 4.5);
    const rimLight = new THREE.DirectionalLight(0xa78bfa, 0.7);
    rimLight.position.set(-2.5, 2.0, -3.0);
    scene.add(ambient, keyLight, rimLight);

    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    loader.load(
      "/models/neurovision_avatar.vrm",
      (gltf) => {
        if (disposed) return;
        const vrm = gltf.userData.vrm;
        vrmRef.current = vrm;
        scene.add(vrm.scene);
        setVrmLoading(false);
      },
      undefined,
      (err) => {
        if (disposed) return;
        setVrmError(err?.message || "Failed to load VRM avatar model.");
        setVrmLoading(false);
      }
    );

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 640;
      const h = container.clientHeight || 520;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);

    let rafId = 0;
    let lastTime = performance.now();
    let elapsed = 0;

    // Throttle to ~30fps so software WebGL renders smoothly without starving browser UI events
    const animate = (now) => {
      if (disposed) return;
      rafId = requestAnimationFrame(animate);
      const dt = (now - lastTime) / 1000;
      if (dt < 1 / 32) return;
      lastTime = now;
      const clampedDt = Math.min(dt, 0.1);
      elapsed += clampedDt;

      if (vrmRef.current) {
        if (stateRef.current.resetRemaining > 0) {
          stateRef.current.resetRemaining = Math.max(
            0,
            stateRef.current.resetRemaining - clampedDt
          );
        }
        const targetState =
          stateRef.current.resetRemaining > 0
            ? "Idle"
            : stateRef.current.activeClass;
        updateVRMPose(vrmRef.current, targetState, elapsed, clampedDt);
      }

      controls.update();
      renderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      vrmRef.current = null;
    };
  }, []);

  return (
    <div ref={containerRef} style={{ width: "100%", height: "100%", position: "relative" }}>
      {vrmLoading && !vrmError && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "grid",
            placeItems: "center",
            color: "#e2e8f0",
            fontSize: "14px",
            pointerEvents: "none",
          }}
        >
          Loading 3D VRM anime avatar...
        </div>
      )}
      {vrmError && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "grid",
            placeItems: "center",
            color: "#fecaca",
            fontSize: "14px",
            padding: "20px",
            textAlign: "center",
          }}
        >
          {vrmError}
        </div>
      )}
    </div>
  );
}

export default function Avatar() {
  const location = useLocation();
  const initialPrediction =
    location.state?.prediction?.status === "real_prediction"
      ? location.state.prediction
      : null;

  const [selectedFile, setSelectedFile] = useState(null);
  const [prediction, setPrediction] = useState(initialPrediction);
  const [featureInfo, setFeatureInfo] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [statusLoading, setStatusLoading] = useState(true);
  const [statusError, setStatusError] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [uploadedName, setUploadedName] = useState(location.state?.filename || "");
  const [predictionCount, setPredictionCount] = useState(initialPrediction ? 1 : 0);

  const checkModelStatus = () => {
    setStatusLoading(true);
    setStatusError(false);
    getModelStatus()
      .then((data) => {
        setModelStatus(data);
        setStatusError(false);
      })
      .catch(() => {
        setModelStatus(null);
        setStatusError(true);
      })
      .finally(() => {
        setStatusLoading(false);
      });
  };

  useEffect(() => {
    let active = true;
    getModelStatus()
      .then((data) => {
        if (!active) return;
        setModelStatus(data);
        setStatusError(false);
      })
      .catch(() => {
        if (!active) return;
        setModelStatus(null);
        setStatusError(true);
      })
      .finally(() => {
        if (active) setStatusLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!prediction?.predicted_class) return;
    getFeatureActions(prediction.predicted_class)
      .then((info) => setFeatureInfo(info))
      .catch(() => setFeatureInfo(null));
  }, [prediction]);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0] || null;
    setSelectedFile(file);
    setError("");
  };

  const handleResetToIdle = () => {
    setPrediction(null);
    setFeatureInfo(null);
    setUploadedName("");
    setError("");
    setPredictionCount((c) => c + 1);
  };

  const handleLaunch = async (event) => {
    event.preventDefault();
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
      setPredictionCount((c) => c + 1);
      setUploadedName(selectedFile.name);
    } catch (err) {
      setError(err.message || "EEG processing failed.");
    } finally {
      setLoading(false);
    }
  };

  const activeClass = prediction?.predicted_class || "Idle";
  const probabilities = prediction?.probabilities || {};

  return (
    <div className="avatar-page">
      <nav className="avatar-navbar">
        <div className="avatar-brand">
          <div className="avatar-brand-icon">
            <Brain size={21} />
          </div>
          <span>NEURO-VISION</span>
        </div>

        <Link to="/dashboard" className="avatar-back-link">
          <ArrowLeft size={17} />
          Back to Dashboard
        </Link>
      </nav>

      <main className="avatar-main">
        <div className="avatar-header">
          <div>
            <span className="avatar-eyebrow">
              <Sparkles size={13} />
              AUTOMATIC 3D VRM AVATAR RESPONSE
            </span>
            <h1>EEG-Controlled 3D Anime Avatar</h1>
            <p>
              Select an EDF recording and click Launch once to extract motor-imagery
              trials, run the 7-class EEG Conformer, and trigger automatic avatar motion.
            </p>
          </div>

          <div
            className={`avatar-status-pill ${
              modelStatus?.model_loaded ? "ready" : statusError ? "error" : ""
            }`}
          >
            <Activity size={15} />
            <span>
              {modelStatus?.model_loaded
                ? "EEG Conformer Loaded (7 Classes · 22ch × 512 @ 128Hz)"
                : statusLoading
                ? "Checking hosted EEG Conformer status..."
                : "Hosted backend may be waking up (~30–60s). Wait briefly and retry — the app is not necessarily broken."}
            </span>
            {statusError && (
              <button
                type="button"
                className="avatar-retry-btn"
                onClick={checkModelStatus}
                disabled={statusLoading}
              >
                Retry
              </button>
            )}
          </div>
        </div>

        <div className="avatar-grid">
          <div className="avatar-stage-card">
            <div className="avatar-hud-top">
              <div className="avatar-hud-badge">
                <span className={`avatar-hud-dot ${prediction ? "active" : ""}`} />
                {prediction
                  ? `Active Class: ${activeClass} (${prediction.confidence}%)`
                  : "State: Idle (Awaiting EDF Launch)"}
              </div>

              {featureInfo?.avatar?.label && (
                <div className="avatar-hud-badge">{featureInfo.avatar.label}</div>
              )}
            </div>

            <StageErrorBoundary>
              <VRMStage
                activeClass={activeClass}
                predictionKey={`${activeClass}-${predictionCount}`}
              />
            </StageErrorBoundary>

            <div className="avatar-hud-bottom">
              <span>{ANIMATION_DESCRIPTIONS[activeClass] || ANIMATION_DESCRIPTIONS.Idle}</span>
              <span style={{ color: "#a78bfa", fontWeight: 700, whiteSpace: "nowrap" }}>
                {prediction ? `${prediction.num_trials || 1} trial(s)` : "VRM 1.0 Rig"}
              </span>
            </div>
          </div>

          <div className="avatar-side-panel">
            <section className="avatar-card">
              <h2>Upload EEG & Launch</h2>
              <p className="avatar-muted">
                Supported formats: <strong>.edf</strong> (recommended), .mat, .csv, .fif.
                Channels are aligned automatically to the 22 canonical sensors.
              </p>

              <form onSubmit={handleLaunch}>
                <label className="avatar-file-label">
                  <span style={{ display: "flex", alignItems: "center", gap: "10px", minWidth: 0 }}>
                    <Upload size={18} color="#c4b5fd" />
                    <span
                      style={{
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {selectedFile ? selectedFile.name : "Choose EDF / EEG recording..."}
                    </span>
                  </span>
                  <span style={{ color: "#c4b5fd", fontWeight: 700, fontSize: "12px" }}>
                    Browse
                  </span>
                  <input
                    type="file"
                    accept=".edf,.mat,.csv,.fif"
                    onChange={handleFileChange}
                  />
                </label>

                <div className="avatar-btn-row">
                  <button
                    type="submit"
                    className="avatar-launch-btn"
                    disabled={!selectedFile || loading}
                  >
                    {loading ? (
                      <>
                        <Loader2 size={17} />
                        Processing EEG & Running Conformer...
                      </>
                    ) : (
                      <>
                        <Play size={17} />
                        Launch
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    className="avatar-reset-btn"
                    onClick={handleResetToIdle}
                    disabled={loading || !prediction}
                  >
                    <RotateCcw size={16} />
                    Reset to Idle
                  </button>
                </div>
              </form>

              {error && <div className="avatar-error-box">{error}</div>}
            </section>

            <section className="avatar-card">
              <h3>Real Conformer Prediction</h3>

              {prediction ? (
                <>
                  <div className="avatar-result-banner">
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "6px",
                        fontSize: "11px",
                        color: "#6ee7b7",
                        fontWeight: 700,
                      }}
                    >
                      <CheckCircle2 size={14} />
                      REAL MODEL PREDICTION ({prediction.model || "EEG Conformer"})
                    </div>
                    <div className="avatar-result-class">{prediction.predicted_class}</div>
                    <div className="avatar-result-meta">
                      <span>Confidence: {prediction.confidence}%</span>
                      <span>{uploadedName || "Uploaded recording"}</span>
                    </div>
                  </div>

                  {SEVEN_CLASS_LABELS.map((label) => {
                    const val = Number(probabilities[label] ?? 0);
                    return (
                      <div key={label} className="avatar-prob-row">
                        <div className="avatar-prob-head">
                          <span>{label}</span>
                          <span>{val.toFixed(2)}%</span>
                        </div>
                        <div className="avatar-prob-track">
                          <div
                            className="avatar-prob-fill"
                            style={{ width: `${Math.min(100, Math.max(0, val))}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}

                  {activeClass === "Tongue" && (
                    <div className="avatar-limitation-note">
                      <strong>Rig note:</strong> `neurovision_avatar.vrm` uses VRM 1.0 standard
                      bones/expressions and has no tongue bone or tongue-out blendshape.
                      Displaying synchronized mouth-articulation and head-cue animation.
                    </div>
                  )}
                </>
              ) : (
                <div className="avatar-limitation-note" style={{ marginTop: 0 }}>
                  <FileAudio size={15} style={{ verticalAlign: "middle", marginRight: "6px" }} />
                  No EEG prediction yet. Upload an EDF recording and click <strong>Launch</strong>{" "}
                  above (or upload via the Dashboard) to trigger automatic avatar animation.
                </div>
              )}
            </section>
          </div>
        </div>
      </main>
    </div>
  );
}
