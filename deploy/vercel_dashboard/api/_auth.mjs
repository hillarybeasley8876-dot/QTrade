import crypto from "node:crypto";

export const COOKIE_NAME = "qtrade_dash_session";
const SESSION_TTL_SEC = 7 * 24 * 3600;

function getSecret() {
  return process.env.DASHBOARD_SESSION_SECRET || "";
}

export function getExpectedCredentials() {
  return {
    username: (process.env.DASHBOARD_USERNAME || "admin").trim(),
    password: process.env.DASHBOARD_PASSWORD || "",
  };
}

function timingSafeEqualStr(a, b) {
  const ha = crypto.createHash("sha256").update(String(a)).digest();
  const hb = crypto.createHash("sha256").update(String(b)).digest();
  return crypto.timingSafeEqual(ha, hb);
}

export function verifyCredentials(username, password) {
  const expected = getExpectedCredentials();
  if (!expected.password) return false;
  return (
    timingSafeEqualStr(String(username || "").trim(), expected.username) &&
    timingSafeEqualStr(String(password || ""), expected.password)
  );
}

export function signSessionToken(username) {
  const secret = getSecret();
  if (!secret) throw new Error("Missing DASHBOARD_SESSION_SECRET");
  const exp = Math.floor(Date.now() / 1000) + SESSION_TTL_SEC;
  const payload = Buffer.from(JSON.stringify({ u: username, exp })).toString("base64url");
  const sig = crypto.createHmac("sha256", secret).update(payload).digest("base64url");
  return `${payload}.${sig}`;
}

export function parseCookieHeader(cookieHeader) {
  const out = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(";")) {
    const idx = part.indexOf("=");
    if (idx <= 0) continue;
    const k = part.slice(0, idx).trim();
    const v = part.slice(idx + 1).trim();
    out[k] = decodeURIComponent(v);
  }
  return out;
}

export function verifySessionRequest(request) {
  const secret = getSecret();
  const expected = getExpectedCredentials();
  if (!secret || !expected.password) {
    return { authenticated: false, reason: "auth_not_configured" };
  }
  const cookies = parseCookieHeader(request?.headers?.get?.("cookie") || "");
  const token = cookies[COOKIE_NAME];
  if (!token || !token.includes(".")) {
    return { authenticated: false, reason: "missing_cookie" };
  }
  const [payload, sig] = token.split(".", 2);
  const expectedSig = crypto.createHmac("sha256", secret).update(payload).digest("base64url");
  if (!timingSafeEqualStr(sig, expectedSig)) {
    return { authenticated: false, reason: "invalid_signature" };
  }
  try {
    const data = JSON.parse(Buffer.from(payload, "base64url").toString("utf8"));
    if (!data?.exp || data.exp < Math.floor(Date.now() / 1000)) {
      return { authenticated: false, reason: "expired" };
    }
    return { authenticated: true, username: String(data.u || expected.username) };
  } catch {
    return { authenticated: false, reason: "corrupt_payload" };
  }
}

export function buildSetSessionCookie(token) {
  const isProd = process.env.VERCEL === "1" || process.env.NODE_ENV === "production";
  const attrs = [
    `${COOKIE_NAME}=${encodeURIComponent(token)}`,
    "Path=/",
    `Max-Age=${SESSION_TTL_SEC}`,
    "HttpOnly",
    "SameSite=Lax",
  ];
  if (isProd) attrs.push("Secure");
  return attrs.join("; ");
}

export function buildClearSessionCookie() {
  const isProd = process.env.VERCEL === "1" || process.env.NODE_ENV === "production";
  const attrs = [`${COOKIE_NAME}=`, "Path=/", "Max-Age=0", "HttpOnly", "SameSite=Lax"];
  if (isProd) attrs.push("Secure");
  return attrs.join("; ");
}
