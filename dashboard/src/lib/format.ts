// Port of the Mac app's `Format` helpers (Formatters.swift) so the web panel
// renders the same strings the app shows: tps grouping, duration units,
// Finder-style memory bytes, SHA-256 session fingerprints, relative ages.

const K = [
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
  0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
  0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
  0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
  0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
  0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
  0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
  0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const rotr = (x: number, n: number) => ((x >>> n) | (x << (32 - n))) >>> 0;

/** Sync SHA-256 (hex), same input the app hashes with CryptoKit. */
export function sha256Hex(text: string): string {
  const data = new TextEncoder().encode(text);
  const len = data.length;
  const blocks = new Uint8Array((((len + 8) >> 6) + 1) << 6);
  blocks.set(data);
  blocks[len] = 0x80;
  const view = new DataView(blocks.buffer);
  view.setUint32(blocks.length - 8, Math.floor(len / 0x20000000), false);
  view.setUint32(blocks.length - 4, (len << 3) >>> 0, false);
  const h = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ];
  const w = new Uint32Array(64);
  for (let i = 0; i < blocks.length; i += 64) {
    for (let t = 0; t < 16; t++) w[t] = view.getUint32(i + t * 4, false);
    for (let t = 16; t < 64; t++) {
      const a15 = w[t - 15];
      const a2 = w[t - 2];
      const s0 = rotr(a15, 7) ^ rotr(a15, 18) ^ (a15 >>> 3);
      const s1 = rotr(a2, 17) ^ rotr(a2, 19) ^ (a2 >>> 10);
      w[t] = (w[t - 16] + s0 + w[t - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, hh] = h;
    for (let t = 0; t < 64; t++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const t1 = (hh + S1 + ch + K[t] + w[t]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      hh = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h[0] = (h[0] + a) >>> 0; h[1] = (h[1] + b) >>> 0; h[2] = (h[2] + c) >>> 0;
    h[3] = (h[3] + d) >>> 0; h[4] = (h[4] + e) >>> 0; h[5] = (h[5] + f) >>> 0;
    h[6] = (h[6] + g) >>> 0; h[7] = (h[7] + hh) >>> 0;
  }
  return h.map((x) => x.toString(16).padStart(8, "0")).join("");
}

const fingerprints = new Map<string, string>();

export const fmt = {
  /** Format.tps: >=100 groups whole numbers, >=10 one decimal, else two. */
  tps(value: number | null | undefined): string {
    if (value === null || value === undefined || !Number.isFinite(value)) return "--";
    if (value >= 100) {
      const whole = Math.round(value);
      return whole >= 1000 ? fmt.integer(whole) : String(whole);
    }
    if (value >= 10) return value.toFixed(1);
    return value.toFixed(2);
  },
  /** Format.integer: locale-grouped whole number. */
  integer(value: number | null | undefined): string {
    if (value === null || value === undefined || !Number.isFinite(value)) return "--";
    return Math.trunc(value).toLocaleString();
  },
  /** Format.duration: ms below 1s, %.1fs below a minute, then m/s, h/m. */
  duration(seconds: number | null | undefined): string {
    if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return "--";
    if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
    if (seconds < 60) return `${seconds.toFixed(1)}s`;
    if (seconds < 3600) {
      const m = Math.floor(seconds / 60);
      const s = Math.floor(seconds) % 60;
      return `${m}m ${String(s).padStart(2, "0")}s`;
    }
    const h = Math.floor(seconds / 3600);
    const m = (Math.floor(seconds) % 3600) / 60 | 0;
    return `${h}h ${String(m).padStart(2, "0")}m`;
  },
  /** Format.milliseconds: %.1f ms. */
  milliseconds(seconds: number | null | undefined): string {
    if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return "--";
    return `${(seconds * 1000).toFixed(1)} ms`;
  },
  /** Format.bytes: ByteCountFormatter .memory style (binary units). */
  bytes(value: number | null | undefined): string {
    if (value === null || value === undefined || !Number.isFinite(value) || value < 0) return "--";
    const units = ["KB", "MB", "GB"];
    let v = Number(value) / 1024;
    let i = 0;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    const digits = v >= 100 ? 0 : 1;
    return `${v.toFixed(digits)} ${units[i]}`;
  },
  /** Format.percent: 0…1 value as "NN%". */
  percent(value: number | null | undefined, fractionDigits = 1): string {
    if (value === null || value === undefined || !Number.isFinite(value)) return "--";
    return `${(value * 100).toFixed(fractionDigits)}%`;
  },
  /** Format.gigabytes: compact GB-only with one decimal ("27.5 GB"). */
  gigabytes(value: number | null | undefined): string {
    if (value === null || value === undefined || !Number.isFinite(value) || value < 0) return "--";
    return `${(Number(value) / 1024 / 1024 / 1024).toFixed(1)} GB`;
  },
  /** Format.fileSize: Finder/HF counting, 1 GB = 1,000,000,000 bytes. */
  fileSize(value: number | null | undefined, fractionDigits = 1): string {
    if (value === null || value === undefined || !Number.isFinite(value) || value < 0) return "--";
    const gb = Number(value) / 1_000_000_000;
    if (gb >= 1) return `${gb.toFixed(fractionDigits === 2 ? 2 : 1)} GB`;
    const mb = Number(value) / 1_000_000;
    if (mb > 0 && mb < 1) return "<1 MB";
    return `${Math.round(mb)} MB`;
  },
  /** Format.relative: "now", "3s ago", "12m ago", "5h ago". */
  relative(ageS: number | null | undefined): string {
    if (ageS === null || ageS === undefined || !Number.isFinite(ageS) || ageS < 0) return "--";
    if (ageS < 2) return "now";
    if (ageS < 60) return `${Math.floor(ageS)}s ago`;
    if (ageS < 3600) return `${Math.floor(ageS / 60)}m ago`;
    return `${Math.floor(ageS / 3600)}h ago`;
  },
  /** Format.shortId: "#"+first 8 chars after the request-id prefix. */
  shortId(id: string | null | undefined): string {
    if (!id) return "--";
    const prefix = id.startsWith("chatcmpl-") ? "chatcmpl-" : "req_";
    const start = id.startsWith(prefix) ? prefix.length : 0;
    return "#" + id.slice(start, start + 8);
  },
  /** Format.sessionFingerprint: first 4 bytes of SHA-256 as hex. */
  fingerprint(id: string | null | undefined): string {
    const trimmed = id?.trim();
    if (!trimmed) return "--";
    let fp = fingerprints.get(trimmed);
    if (!fp) {
      fp = sha256Hex(trimmed).slice(0, 8);
      fingerprints.set(trimmed, fp);
    }
    return fp;
  },
  /** TurnThinking.seconds: tenths below 10s, whole to a minute, then duration. */
  thinkingSeconds(value: number): string {
    if (value < 10) return `${value.toFixed(1)} s`;
    if (value < 60) return `${Math.round(value)} s`;
    return fmt.duration(value);
  },
};

// Localizable strings use C format specifiers: positional (%1$@) or
// sequential (%@). The app substitutes them with String(format:); the web
// does the same job here so every locale renders filled sentences.
export function fill(template: string, args: Array<string | number>): string {
  let out = template.replace(/%(\d+)\$@/g, (_, idx: string) => String(args[Number(idx) - 1] ?? ""));
  let cursor = 0;
  out = out.replace(/%@/g, () => String(args[cursor++] ?? ""));
  return out;
}

// String(format:) with the numeric specifiers the Forge strings carry:
// %lld/%d take whole numbers, %.Nf take decimals, %@ takes text — each
// consumed once, in order, exactly like the app's String(format:).
export function cfmt(template: string, args: Array<string | number | null | undefined>): string {
  let cursor = 0;
  return template.replace(/%lld|%d|%\.\d+f|%@/g, (match) => {
    const value = args[cursor++];
    if (value === null || value === undefined) return match;
    if (match === "%@") return String(value);
    if (match === "%lld" || match === "%d") return String(Math.trunc(Number(value)));
    const digits = Number(match.slice(2, -1));
    return Number(value).toFixed(digits);
  });
}