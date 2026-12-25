/**
 * Encode a UTF-8 string into standard Base64 without deprecated escape/unescape APIs.
 * Processes bytes in chunks to avoid call-stack overflow on multi-megabyte CSV uploads.
 */
export function encodeUtf8ToBase64(text) {
  const bytes = new TextEncoder().encode(String(text ?? ""));
  const chunkSize = 8192;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const sub = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...sub);
  }
  return btoa(binary);
}
