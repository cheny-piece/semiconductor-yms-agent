/**
 * Resolve next tab index for WAI-ARIA horizontal tablist keyboard navigation.
 * Supports ArrowRight / ArrowLeft (with wrap-around), Home, and End.
 */
export function resolveNextTabIndex(key, currentIndex, tabCount) {
  if (!Number.isInteger(tabCount) || tabCount <= 0) return null;
  const cur =
    Number.isInteger(currentIndex) && currentIndex >= 0 && currentIndex < tabCount
      ? currentIndex
      : 0;
  if (key === "ArrowRight") return (cur + 1) % tabCount;
  if (key === "ArrowLeft") return (cur - 1 + tabCount) % tabCount;
  if (key === "Home") return 0;
  if (key === "End") return tabCount - 1;
  return null;
}
