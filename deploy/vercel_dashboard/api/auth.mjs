import { metric } from "@vercel/functions";
import {
  buildClearSessionCookie,
  buildSetSessionCookie,
  signSessionToken,
  verifyCredentials,
  verifySessionRequest,
} from "./_auth.mjs";

const NO_STORE_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Cache-Control": "private, no-store",
};

export async function GET(request) {
  const session = verifySessionRequest(request);
  return new Response(
    JSON.stringify({
      ok: true,
      authenticated: session.authenticated,
      username: session.authenticated ? session.username : null,
      mode: "READ_ONLY_PAPER_SIMULATION",
      live_trading_enabled: false,
    }),
    { status: 200, headers: NO_STORE_HEADERS },
  );
}

export async function POST(request) {
  const startedAt = performance.now();
  try {
    const body = await request.json().catch(() => ({}));
    const username = String(body?.username || "admin").trim();
    const password = String(body?.password || "");

    if (!verifyCredentials(username, password)) {
      metric("qtrade.dashboard.auth", 1, { outcome: "denied" });
      return new Response(
        JSON.stringify({ ok: false, error: "账号或密码错误，请重新输入" }),
        { status: 401, headers: NO_STORE_HEADERS },
      );
    }

    const token = signSessionToken(username);
    metric("qtrade.dashboard.auth", 1, { outcome: "success" });
    metric("qtrade.dashboard.auth_duration_ms", Math.round(performance.now() - startedAt));

    return new Response(
      JSON.stringify({
        ok: true,
        authenticated: true,
        username,
        mode: "READ_ONLY_PAPER_SIMULATION",
        live_trading_enabled: false,
      }),
      {
        status: 200,
        headers: {
          ...NO_STORE_HEADERS,
          "Set-Cookie": buildSetSessionCookie(token),
        },
      },
    );
  } catch (err) {
    metric("qtrade.dashboard.auth", 1, { outcome: "error" });
    return new Response(
      JSON.stringify({
        ok: false,
        error: err instanceof Error ? err.message : "Authentication error",
      }),
      { status: 500, headers: NO_STORE_HEADERS },
    );
  }
}

export async function DELETE() {
  metric("qtrade.dashboard.auth", 1, { outcome: "logout" });
  return new Response(JSON.stringify({ ok: true, authenticated: false }), {
    status: 200,
    headers: {
      ...NO_STORE_HEADERS,
      "Set-Cookie": buildClearSessionCookie(),
    },
  });
}
