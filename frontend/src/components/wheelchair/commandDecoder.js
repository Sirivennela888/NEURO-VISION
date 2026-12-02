import { DEFAULT_CLASS_TO_COMMAND, EEG_CLASSES } from "./eegMockData.js";

const VALID_COMMANDS = new Set(["LEFT", "RIGHT", "FORWARD", "STOP"]);

export function parseConfidenceValue(rawValue) {
  if (
    rawValue === null ||
    rawValue === undefined ||
    typeof rawValue === "boolean" ||
    (typeof rawValue === "string" && rawValue.trim() === "")
  ) {
    return NaN;
  }
  return Number(rawValue);
}

export function isValidConfidence(rawValue) {
  return Number.isFinite(parseConfidenceValue(rawValue));
}

/**
 * Normalizes incoming EEG predictions from either Results.jsx (0-100 ints)
 * or future backend payloads (0-1 floats).
 */
export function normalizePrediction(rawPrediction) {
  if (!rawPrediction || typeof rawPrediction !== "object") {
    return null;
  }

  const predictedClass =
    rawPrediction.predicted_class || rawPrediction.predictedClass || "";

  if (!predictedClass) {
    return null;
  }

  const rawConfidence = parseConfidenceValue(rawPrediction.confidence);
  const confidenceValid = Number.isFinite(rawConfidence);
  const rawProbs = rawPrediction.probabilities || {};
  const numericVals = Object.values(rawProbs)
    .map((v) => Number(v))
    .filter((v) => Number.isFinite(v));
  const totalProb = numericVals.reduce((acc, v) => acc + v, 0);
  const isUnitScale =
    confidenceValid &&
    rawPrediction.status !== "real_prediction" &&
    rawConfidence <= 1 &&
    totalProb <= 1.05;

  const exactConfidence = confidenceValid
    ? Math.max(
        0,
        Math.min(100, isUnitScale && rawConfidence > 0 ? rawConfidence * 100 : rawConfidence)
      )
    : 0;
  const confidence = Math.round(exactConfidence * 100) / 100;

  const probabilities = {};

  for (const cls of EEG_CLASSES) {
    const val = Number(rawProbs[cls.name]);
    if (Number.isFinite(val)) {
      probabilities[cls.name] =
        isUnitScale && val > 0
          ? Math.round(val * 100)
          : Math.round(val * 10) / 10;
    } else {
      probabilities[cls.name] = cls.name === predictedClass ? confidence : 0;
    }
  }

  return {
    predicted_class: predictedClass,
    confidence: Math.max(0, Math.min(100, confidence)),
    exactConfidence,
    confidenceValid,
    probabilities,
    timestamp: rawPrediction.timestamp || Date.now(),
  };
}

/**
 * Decodes a 7-class EEG prediction into one of the 4 virtual wheelchair
 * commands (LEFT, RIGHT, FORWARD, STOP) using confidence thresholding and
 * optional consecutive-prediction temporal smoothing.
 *
 * Uncertain, unmapped, or inconsistent predictions always default to STOP.
 */
export function decodeWheelchairCommand({
  prediction,
  confidenceThreshold = 75,
  smoothingWindow = 1,
  recentRawCommands = [],
  classToCommand = DEFAULT_CLASS_TO_COMMAND,
  appendCurrent = true,
}) {
  const normalized = normalizePrediction(prediction);

  if (!normalized) {
    return {
      accepted: false,
      rawCommand: "STOP",
      command: "STOP",
      reason: "Invalid or missing EEG prediction — defaulting safely to STOP.",
      nextRecentRawCommands: [],
    };
  }

  const mappedCommand = classToCommand[normalized.predicted_class];
  const rawCommand = VALID_COMMANDS.has(mappedCommand) ? mappedCommand : "STOP";

  if (!VALID_COMMANDS.has(mappedCommand)) {
    return {
      accepted: false,
      rawCommand: "STOP",
      command: "STOP",
      reason: `Unmapped EEG class "${normalized.predicted_class}" — defaulting to STOP.`,
      nextRecentRawCommands: [],
    };
  }

  if (!normalized.confidenceValid) {
    return {
      accepted: false,
      rawCommand: "STOP",
      command: "STOP",
      reason: "Invalid or missing confidence score — defaulting safely to STOP.",
      nextRecentRawCommands: [],
    };
  }

  const exactConfidence = normalized.exactConfidence;
  if (exactConfidence < confidenceThreshold) {
    const shownConfidence =
      normalized.confidence < confidenceThreshold
        ? normalized.confidence
        : exactConfidence;
    return {
      accepted: false,
      rawCommand,
      command: "STOP",
      reason: `Rejected: confidence ${shownConfidence}% is below the ${confidenceThreshold}% safety threshold.`,
      nextRecentRawCommands: [],
    };
  }

  const windowSize = Math.max(1, Math.min(5, Number(smoothingWindow) || 1));
  const nextRecentRawCommands = (
    appendCurrent ? [...recentRawCommands, rawCommand] : [...recentRawCommands]
  ).slice(-windowSize);

  if (windowSize > 1) {
    const hasEnoughFrames = nextRecentRawCommands.length >= windowSize;
    const allMatch = nextRecentRawCommands.every((cmd) => cmd === rawCommand);

    if (!hasEnoughFrames || !allMatch) {
      return {
        accepted: false,
        rawCommand,
        command: "STOP",
        reason: `Temporal smoothing (${nextRecentRawCommands.length}/${windowSize} matching frames) — holding STOP until stable.`,
        nextRecentRawCommands,
      };
    }
  }

  return {
    accepted: true,
    rawCommand,
    command: rawCommand,
    reason: `Accepted (${normalized.confidence}% >= ${confidenceThreshold}% threshold) -> ${rawCommand}.`,
    nextRecentRawCommands,
  };
}
