export const API_BASE_URL =
  (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

export const SEVEN_CLASS_LABELS = [
  "Left Fist",
  "Right Fist",
  "Both Fists",
  "Left Hand",
  "Right Hand",
  "Both Feet",
  "Tongue",
];

export const SUPPORTED_EXTENSIONS = [".edf", ".mat", ".csv", ".fif"];

export function validateEegFileClient(file) {
  if (!file) {
    return "Please select an EEG recording file (.edf, .mat, .csv, or .fif).";
  }
  const lower = (file.name || "").toLowerCase();
  const hasSupportedExt = SUPPORTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
  if (!hasSupportedExt) {
    return `Unsupported file format. Allowed formats: ${SUPPORTED_EXTENSIONS.join(", ")}.`;
  }
  if (file.size === 0) {
    return "The selected EEG file is empty.";
  }
  return null;
}

async function parseJsonSafe(response) {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

export async function getHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  const data = await parseJsonSafe(response);
  if (!response.ok) {
    throw new Error(data?.detail || "Unable to reach backend health endpoint.");
  }
  return data;
}

export async function getModelStatus() {
  const response = await fetch(`${API_BASE_URL}/model/status`);
  const data = await parseJsonSafe(response);
  if (!response.ok) {
    throw new Error(data?.detail || "Unable to fetch 7-class EEG Conformer status.");
  }
  return data;
}

export async function uploadEegFile(file) {
  const validationError = validateEegFileClient(file);
  if (validationError) {
    throw new Error(validationError);
  }
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(`${API_BASE_URL}/upload-eeg`, {
    method: "POST",
    body: formData,
  });
  const data = await parseJsonSafe(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Upload validation failed (HTTP ${response.status}).`);
  }
  return data;
}

export async function predictEegFile(file) {
  const validationError = validateEegFileClient(file);
  if (validationError) {
    throw new Error(validationError);
  }
  const formData = new FormData();
  formData.append("file", file);

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/predict/file`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error(
      `Cannot connect to NEURO-VISION backend at ${API_BASE_URL}. Make sure FastAPI is running.`
    );
  }

  const data = await parseJsonSafe(response);
  if (!response.ok) {
    throw new Error(data?.detail || `EEG prediction failed (HTTP ${response.status}).`);
  }
  return data;
}

export async function getFeatureActions(className) {
  const response = await fetch(
    `${API_BASE_URL}/features/${encodeURIComponent(className)}`
  );
  const data = await parseJsonSafe(response);
  if (!response.ok) {
    throw new Error(data?.detail || "Failed to load assistive feature mapping.");
  }
  return data;
}

export async function getPredictionHistory(limit = 100) {
  const response = await fetch(`${API_BASE_URL}/history?limit=${encodeURIComponent(limit)}`);
  const data = await parseJsonSafe(response);
  if (!response.ok) {
    throw new Error(data?.detail || "Failed to load prediction history.");
  }
  return data;
}

export async function getHistoryDetail(itemId) {
  const response = await fetch(`${API_BASE_URL}/history/${encodeURIComponent(itemId)}`);
  const data = await parseJsonSafe(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Failed to load prediction record #${itemId}.`);
  }
  return data;
}

export async function clearPredictionHistory() {
  const response = await fetch(`${API_BASE_URL}/history?confirm=true`, {
    method: "DELETE",
  });
  const data = await parseJsonSafe(response);
  if (!response.ok) {
    throw new Error(data?.detail || "Failed to clear prediction history.");
  }
  return data;
}
