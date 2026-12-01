export const EEG_CLASSES = [
  {
    id: 0,
    name: "Left Fist",
    source: "PhysioNet",
    imagery: "Left-hand fist motor imagery",
    accent: "#6366f1",
  },
  {
    id: 1,
    name: "Right Fist",
    source: "PhysioNet",
    imagery: "Right-hand fist motor imagery",
    accent: "#a855f7",
  },
  {
    id: 2,
    name: "Both Fists",
    source: "PhysioNet",
    imagery: "Bilateral fist motor imagery",
    accent: "#ec4899",
  },
  {
    id: 3,
    name: "Both Feet",
    source: "BCI IV-2a + PhysioNet",
    imagery: "Bilateral feet motor imagery",
    accent: "#10b981",
  },
  {
    id: 4,
    name: "Left Hand",
    source: "BCI IV-2a",
    imagery: "Left-hand motor imagery",
    accent: "#4f46e5",
  },
  {
    id: 5,
    name: "Right Hand",
    source: "BCI IV-2a",
    imagery: "Right-hand motor imagery",
    accent: "#9333ea",
  },
  {
    id: 6,
    name: "Tongue",
    source: "BCI IV-2a",
    imagery: "Tongue motor imagery",
    accent: "#f43f5e",
  },
];

export const WHEELCHAIR_COMMANDS = ["LEFT", "RIGHT", "FORWARD", "STOP"];

export const DEFAULT_CLASS_TO_COMMAND = {
  "Left Fist": "LEFT",
  "Left Hand": "LEFT",
  "Right Fist": "RIGHT",
  "Right Hand": "RIGHT",
  "Both Feet": "FORWARD",
  Tongue: "STOP",
  "Both Fists": "STOP",
};

export const MOCK_CLASS_PRESETS = [
  {
    id: "left-fist",
    label: "Left Fist",
    predicted_class: "Left Fist",
    confidence: 87,
    probabilities: {
      "Left Fist": 87,
      "Right Fist": 3,
      "Both Fists": 2,
      "Both Feet": 2,
      "Left Hand": 4,
      "Right Hand": 1,
      Tongue: 1,
    },
  },
  {
    id: "right-fist",
    label: "Right Fist",
    predicted_class: "Right Fist",
    confidence: 91,
    probabilities: {
      "Left Fist": 2,
      "Right Fist": 91,
      "Both Fists": 2,
      "Both Feet": 1,
      "Left Hand": 1,
      "Right Hand": 2,
      Tongue: 1,
    },
  },
  {
    id: "both-fists",
    label: "Both Fists",
    predicted_class: "Both Fists",
    confidence: 89,
    probabilities: {
      "Left Fist": 3,
      "Right Fist": 3,
      "Both Fists": 89,
      "Both Feet": 2,
      "Left Hand": 1,
      "Right Hand": 1,
      Tongue: 1,
    },
  },
  {
    id: "both-feet",
    label: "Both Feet",
    predicted_class: "Both Feet",
    confidence: 88,
    probabilities: {
      "Left Fist": 2,
      "Right Fist": 2,
      "Both Fists": 2,
      "Both Feet": 88,
      "Left Hand": 2,
      "Right Hand": 2,
      Tongue: 2,
    },
  },
  {
    id: "left-hand",
    label: "Left Hand",
    predicted_class: "Left Hand",
    confidence: 86,
    probabilities: {
      "Left Fist": 5,
      "Right Fist": 2,
      "Both Fists": 2,
      "Both Feet": 2,
      "Left Hand": 86,
      "Right Hand": 2,
      Tongue: 1,
    },
  },
  {
    id: "right-hand",
    label: "Right Hand",
    predicted_class: "Right Hand",
    confidence: 85,
    probabilities: {
      "Left Fist": 2,
      "Right Fist": 5,
      "Both Fists": 2,
      "Both Feet": 2,
      "Left Hand": 2,
      "Right Hand": 85,
      Tongue: 2,
    },
  },
  {
    id: "tongue",
    label: "Tongue",
    predicted_class: "Tongue",
    confidence: 90,
    probabilities: {
      "Left Fist": 1,
      "Right Fist": 2,
      "Both Fists": 2,
      "Both Feet": 2,
      "Left Hand": 1,
      "Right Hand": 2,
      Tongue: 90,
    },
  },
  {
    id: "uncertain",
    label: "Uncertain Trial (54%)",
    predicted_class: "Both Feet",
    confidence: 54,
    probabilities: {
      "Left Fist": 14,
      "Right Fist": 11,
      "Both Fists": 6,
      "Both Feet": 54,
      "Left Hand": 7,
      "Right Hand": 5,
      Tongue: 3,
    },
  },
];

// Realistic sequential demo trials showing navigation + safety rejection + stop
export const MOCK_EEG_STREAM_SEQUENCE = [
  MOCK_CLASS_PRESETS[3], // Both Feet -> FORWARD
  MOCK_CLASS_PRESETS[3], // Both Feet -> FORWARD
  MOCK_CLASS_PRESETS[0], // Left Fist -> LEFT
  MOCK_CLASS_PRESETS[3], // Both Feet -> FORWARD
  MOCK_CLASS_PRESETS[7], // Uncertain (54%) -> REJECTED -> STOP
  MOCK_CLASS_PRESETS[5], // Right Hand -> RIGHT
  MOCK_CLASS_PRESETS[3], // Both Feet -> FORWARD
  MOCK_CLASS_PRESETS[6], // Tongue -> STOP
];
