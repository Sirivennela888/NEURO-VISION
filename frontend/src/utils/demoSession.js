const DEMO_SESSION_KEY = "neurovision_demo_session";

/**
 * Check whether an active client-side demo session exists in sessionStorage.
 * Demo Mode is strictly for non-authenticated demonstration routing and is not
 * production security.
 */
export function hasDemoSession() {
  if (typeof window === "undefined" || !window.sessionStorage) {
    return false;
  }
  try {
    const raw = window.sessionStorage.getItem(DEMO_SESSION_KEY);
    if (!raw) return false;
    const parsed = JSON.parse(raw);
    return (
      Boolean(parsed) &&
      parsed.active === true &&
      parsed.mode === "demo" &&
      typeof parsed.userLabel === "string" &&
      parsed.userLabel.trim().length > 0
    );
  } catch {
    return false;
  }
}

/**
 * Establish a client-side demo session flag in sessionStorage without storing
 * passwords or sensitive personal information.
 */
export function startDemoSession(userId) {
  if (typeof window === "undefined" || !window.sessionStorage) {
    return;
  }
  const cleanUserLabel = String(userId || "").trim() || "demo-user";
  const payload = {
    active: true,
    mode: "demo",
    userLabel: cleanUserLabel,
    startedAt: new Date().toISOString(),
  };
  window.sessionStorage.setItem(DEMO_SESSION_KEY, JSON.stringify(payload));
}

/**
 * Clear the active demo session from sessionStorage on logout.
 */
export function clearDemoSession() {
  if (typeof window === "undefined" || !window.sessionStorage) {
    return;
  }
  window.sessionStorage.removeItem(DEMO_SESSION_KEY);
}
