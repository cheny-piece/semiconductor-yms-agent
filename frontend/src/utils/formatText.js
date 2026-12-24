/**
 * Split text into alternating plain and **bold** segments without HTML injection.
 * Unclosed, whitespace-padded, or empty `**` markers remain plain text.
 */
export function splitInlineBoldSegments(raw) {
  if (raw == null) return [];
  const text = String(raw);
  if (!text) return [];

  const segments = [];
  const pattern = /\*\*([^\s*](?:[^*]*?[^\s*])?)\*\*/g;
  let lastIndex = 0;
  let match;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ text: text.slice(lastIndex, match.index), bold: false });
    }
    segments.push({ text: match[1], bold: true });
    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    segments.push({ text: text.slice(lastIndex), bold: false });
  }
  return segments;
}
