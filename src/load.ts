/**
 * Load a provider SDK only when that provider is actually used.
 *
 * The SDKs are optional peer dependencies: an app that only talks to Claude
 * never needs the OpenAI or Google packages installed. The module name goes
 * through a variable so TypeScript does not try to resolve packages that may
 * not be present.
 */
export async function loadSdk(moduleName: string): Promise<any> {
  try {
    return await import(moduleName);
  } catch {
    throw new Error(`The "${moduleName}" package is not installed. Run: npm install ${moduleName}`);
  }
}

/** Parse tool-call arguments that may arrive as a JSON string or an object. */
export function parseArgs(raw: unknown): Record<string, unknown> {
  if (raw && typeof raw === 'object') return raw as Record<string, unknown>;
  try {
    const v = JSON.parse(String(raw ?? '{}'));
    return v && typeof v === 'object' ? v : {};
  } catch {
    return {};
  }
}

/** `data:<mime>;base64,<data>` -> parts, or null for anything else. */
export function parseDataUrl(url: string): { mimeType: string; data: string } | null {
  const m = /^data:([^;]+);base64,(.*)$/s.exec(url || '');
  return m ? { mimeType: m[1], data: m[2] } : null;
}
