export function reportError(message, error) {
  console.warn(message, error);
  if (typeof window !== 'undefined') window.dispatchEvent(new CustomEvent('racer-error', { detail: message }));
}

export function readStorage(key) {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? null : JSON.parse(raw);
  } catch (error) {
    reportError(`Could not read ${key}: storage is blocked or contains invalid JSON.`, error);
    return null;
  }
}

export function writeStorage(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch (error) {
    reportError(`Could not save ${key}: browser storage may be full or blocked.`, error);
    return false;
  }
}
