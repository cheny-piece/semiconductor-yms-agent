export const THEME_STORAGE_KEY = "yms-theme";

export function normalizeTheme(value) {
  return value === "dark" ? "dark" : "light";
}

export function readStoredTheme(storage) {
  try {
    const store = storage !== undefined ? storage : typeof localStorage !== "undefined" ? localStorage : null;
    if (!store || typeof store.getItem !== "function") return "light";
    return normalizeTheme(store.getItem(THEME_STORAGE_KEY));
  } catch {
    return "light";
  }
}

export function persistTheme(theme, storage) {
  const normalized = normalizeTheme(theme);
  try {
    const store = storage !== undefined ? storage : typeof localStorage !== "undefined" ? localStorage : null;
    if (store && typeof store.setItem === "function") {
      store.setItem(THEME_STORAGE_KEY, normalized);
    }
  } catch {
    // Ignore storage quota or private-mode security errors
  }
  return normalized;
}
