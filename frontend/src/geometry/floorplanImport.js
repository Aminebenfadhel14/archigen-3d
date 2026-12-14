// Identify the bundled two-storey sheet by its bytes, never its filename.
// Other multi-panel plans remain separate until the user registers their floors.
const SAMPLE_SHA256 = 'c79b292ef9aa1c25e9f38980f37e3294c36571777fa3039f5138922f14f1f158';
const knownUploads = new WeakMap();

export function isBundledSampleUpload(file) {
  if (!knownUploads.has(file)) {
    knownUploads.set(file, (async () => {
      try {
        if (!globalThis.crypto?.subtle) return false;
        const digest = await globalThis.crypto.subtle.digest('SHA-256', await file.arrayBuffer());
        const fingerprint = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
        return fingerprint === SAMPLE_SHA256;
      } catch {
        return false;
      }
    })());
  }
  return knownUploads.get(file);
}
