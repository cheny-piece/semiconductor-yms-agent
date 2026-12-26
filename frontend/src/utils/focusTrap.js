export const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

/**
 * Compute the next focus target inside a modal dialog/drawer when Tab or Shift+Tab is pressed.
 *
 * @param {number} focusableCount Number of visible focusable elements inside the modal container.
 * @param {number} activeIndex Index of document.activeElement inside focusables (-1 if outside).
 * @param {boolean} shiftKey Whether Shift is held.
 * @returns {{ action: "focus_container" | "focus_index" | "allow_default", index?: number }}
 */
export function getNextFocusTrapIndex(focusableCount, activeIndex, shiftKey = false) {
  const count = Number.isInteger(focusableCount) && focusableCount > 0 ? focusableCount : 0;
  if (count === 0) {
    return { action: "focus_container" };
  }
  const idx =
    Number.isInteger(activeIndex) && activeIndex >= 0 && activeIndex < count ? activeIndex : -1;
  if (shiftKey) {
    if (idx <= 0) {
      return { action: "focus_index", index: count - 1 };
    }
    return { action: "allow_default" };
  }
  if (idx === -1 || idx >= count - 1) {
    return { action: "focus_index", index: 0 };
  }
  return { action: "allow_default" };
}

/**
 * Decide whether a child view's inline popover should handle global Escape / auto-focus.
 * Blocks child Escape handling whenever the view is inactive, has no open popover, or a top-level
 * modal/mobile navigation drawer is currently open above it.
 */
export function shouldHandleChildEscape({ active = false, hasTarget = false, modalBlocked = false } = {}) {
  return Boolean(active && hasTarget && !modalBlocked);
}
