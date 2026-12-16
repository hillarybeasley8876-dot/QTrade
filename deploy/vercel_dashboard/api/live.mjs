import { metric } from "@vercel/functions";
import { verifySessionRequest } from "./_auth.mjs";
import { BASE_SNAPSHOT } from "./_snapshot.mjs";

// Optional 15s in-memory cache for GitHub private repo live ledger refreshes (bypassed on ?force=1)
let githubLedgerCache = { ts: 0, hk: null, us: null, ashareSnap: null, dailyReview: null };

function formatTencentTime(raw) {
  const s = String(raw || "").trim();
  if (/^\d{14}$/.test(s)) {
    return `${s.slice(8, 10)}:${s.slice(10, 12)}:${s.slice(12, 14)}`;
  }
  const m = s.match(/(\d{2}:\d{2}:\d{2})/);
  return m ? m[1] : "";
}

function parseTimestampMs(val) {
  if (!val) return 0;
  const t = Date.parse(String(val));
  return Number.isFinite(t) ? t : 0;
}

function pickNewer(remoteObj, localObj, keys) {
  if (!remoteObj) return localObj;
  if (!localObj) return remoteObj;
  const getTs = (obj) => {
    for (const k of keys) {
      const ms = parseTimestampMs(obj?.[k]);
      if (ms > 0) return ms;
    }
    return 0;
  };
  return getTs(remoteObj) >= getTs(localObj) ? remoteObj : localObj;
}

function applyIntradayExecEvents(baseAccounts, events, shanghaiDate, lastSettledSession) {
  const cloned = {};
  for (const [k, acc] of Object.entries(baseAccounts || {})) {
    cloned[k] = {
      ...acc,
      holdings: (acc.holdings || []).map((h) => ({ ...h })),
      equity_curve: [...(acc.equity_curve || [])],
    };
  }
  if (!Array.isArray(events) || !events.length) return cloned;
  if (lastSettledSession && shanghaiDate <= lastSettledSession) return cloned;

  // Determine target account (default top20_v3_8d_drop2 if any sell symbol matches it)
  const targetKey =
    events.find((e) => e.account_id && cloned[e.account_id])?.account_id ||
    (events.some(
      (e) =>
        String(e.action || "").includes("SELL") &&
        (cloned.top20_v3_8d_drop2?.holdings || []).some((h) => h.symbol === e.symbol),
    )
      ? "top20_v3_8d_drop2"
      : events.some(
            (e) =>
              String(e.action || "").includes("SELL") &&
              (cloned.top20_v3_5d_drop2?.holdings || []).some((h) => h.symbol === e.symbol),
          )
        ? "top20_v3_5d_drop2"
        : null);

  if (!targetKey || !cloned[targetKey]) return cloned;
  const acc = cloned[targetKey];
  const bySym = new Map(acc.holdings.map((h) => [h.symbol, h]));
  let cash = Number(acc.cash_cny || 0);

  for (const ev of events) {
    const act = String(ev.action || "");
    const sym = String(ev.symbol || "");
    const qty = Number(ev.quantity || 0);
    const px = Number(ev.exec_px || 0);
    if (!sym || qty <= 0 || px <= 0) continue;

    if (act.includes("SELL") && bySym.has(sym)) {
      const existing = bySym.get(sym);
      const sellQty = Math.min(qty, Number(existing.quantity || qty));
      const gross = sellQty * px;
      const fee = Math.max(5, gross * 0.00025) + gross * 0.00051;
      cash += gross - fee;
      if (sellQty >= Number(existing.quantity || 0)) {
        bySym.delete(sym);
      } else {
        existing.quantity -= sellQty;
      }
    } else if (act.includes("BUY")) {
      const gross = qty * px;
      const fee = Math.max(5, gross * 0.00025) + gross * 0.00001;
      cash -= gross + fee;
      bySym.set(sym, {
        symbol: sym,
        name: ev.name || sym,
        quantity: qty,
        avg_cost: px,
        prev_close: px,
        held_sessions: 0,
        bought_today: true,
      });
    }
  }

  acc.cash_cny = round2(cash);
  acc.holdings = Array.from(bySym.values());
  return cloned;
}

function round2(n) {
  return Math.round((Number(n) || 0) * 100) / 100;
}

function round3(n) {
  return Math.round((Number(n) || 0) * 1000) / 1000;
}

function round4(n) {
  return Math.round((Number(n) || 0) * 10000) / 10000;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 4500) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function fetchTencentQuotes(codes) {
  if (!codes.length) return {};
  const unique = Array.from(new Set(codes));
  const out = {};
  const chunks = [];
  for (let i = 0; i < unique.length; i += 45) {
    chunks.push(unique.slice(i, i + 45));
  }

  await Promise.allSettled(
    chunks.map(async (chunk) => {
      const url = `https://qt.gtimg.cn/q=${chunk.join(",")}&_r=${Date.now()}`;
      const res = await fetchWithTimeout(
        url,
        {
          cache: "no-store",
          headers: {
            "User-Agent": "Mozilla/5.0 (compatible; QTradeDashboard/1.0)",
            Referer: "https://gu.qq.com/",
            "Cache-Control": "no-cache, no-store",
            Pragma: "no-cache",
          },
        },
        4000,
      );
      if (!res.ok) return;
      const buf = await res.arrayBuffer();
      let text = "";
      try {
        text = new TextDecoder("gb18030").decode(buf);
      } catch {
        text = new TextDecoder("utf-8").decode(buf);
      }

      for (const line of text.split("\n")) {
        const m = line.match(/^v_([^=]+)="([^"]*)";?/);
        if (!m) continue;
        const rawCode = m[1];
        const parts = m[2].split("~");
        if (parts.length < 35) continue;

        const name = (parts[1] || "").trim();
        const last = Number.parseFloat(parts[3]);
        const prevClose = Number.parseFloat(parts[4]);
        const open = Number.parseFloat(parts[5]);
        const chgPct =
          Number.isFinite(Number.parseFloat(parts[32])) && parts[32] !== ""
            ? Number.parseFloat(parts[32])
            : prevClose > 0 && last > 0
              ? ((last - prevClose) / prevClose) * 100
              : 0;
        const timeStr = (parts[30] || "").trim();

        if (!Number.isFinite(last) || last <= 0) continue;

        out[rawCode] = {
          code: rawCode,
          name,
          last,
          prevClose: Number.isFinite(prevClose) && prevClose > 0 ? prevClose : last,
          open: Number.isFinite(open) && open > 0 ? open : last,
          chgPct: round2(chgPct),
          time: timeStr,
          quoteTime: formatTencentTime(timeStr),
          source: "tencent_rt",
        };
      }
    }),
  );

  return out;
}

function hkTickerToTencent(tk) {
  const num = tk.replace(".HK", "").padStart(5, "0");
  return `r_hk${num}`;
}

function usTickerToTencent(tk) {
  return `us${tk}`;
}

async function fetchYahooSingleQuote(ticker) {
  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(
    ticker,
  )}?interval=1m&range=1d&_r=${Date.now()}`;
  const res = await fetchWithTimeout(
    url,
    {
      cache: "no-store",
      headers: {
        "User-Agent":
          "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
        Accept: "application/json",
        "Cache-Control": "no-cache",
      },
    },
    4500,
  );
  if (!res.ok) return null;
  const payload = await res.json();
  const result = payload?.chart?.result?.[0];
  const meta = result?.meta;
  if (!meta) return null;

  const last = Number(meta.regularMarketPrice);
  const prevClose = Number(meta.chartPreviousClose || meta.previousClose || last);
  if (!Number.isFinite(last) || last <= 0) return null;

  const chgPct = prevClose > 0 ? ((last - prevClose) / prevClose) * 100 : 0;
  return {
    ticker,
    last: round4(last),
    prevClose: round4(prevClose),
    chgPct: round2(chgPct),
    marketState: meta.marketState || "REGULAR",
    marketTime: meta.regularMarketTime || null,
    source: "yahoo_rt",
  };
}

async function fetchYahooBatchQuotes(tickers) {
  const unique = Array.from(new Set(tickers));
  const out = {};
  const settled = await Promise.allSettled(
    unique.map(async (tk) => {
      const q = await fetchYahooSingleQuote(tk);
      if (q) out[tk] = q;
    }),
  );
  void settled;
  return out;
}

async function maybeFetchGithubLedgers(forceRefresh = false) {
  const token = process.env.CLOUD_REPO_READ_TOKEN;
  if (!token) return null;
  const now = Date.now();
  if (!forceRefresh && now - githubLedgerCache.ts < 15_000 && (githubLedgerCache.hk || githubLedgerCache.us)) {
    return githubLedgerCache;
  }

  const repo = process.env.CLOUD_REPO || BASE_SNAPSHOT.cloud_repo || "";
  const headers = {
    Authorization: `Bearer ${token}`,
    Accept: "application/vnd.github.raw+json",
    "User-Agent": "QTradeDashboard/1.0",
    "Cache-Control": "no-cache",
  };
  const paths = [
    ["hk", "platform/runtime/hk_live/hk_paper_ledger.json"],
    ["us", "platform/runtime/us_live/us_paper_ledger.json"],
    ["ashareSnap", "platform/runtime/intraday_live/latest_ashare_snapshot.json"],
    ["dailyReview", "platform/runtime/reviews/latest_daily_review.json"],
  ];

  const fetched = { ts: now, hk: null, us: null, ashareSnap: null, dailyReview: null };
  await Promise.allSettled(
    paths.map(async ([key, path]) => {
      const res = await fetchWithTimeout(
        `https://api.github.com/repos/${repo}/contents/${path}`,
        { headers },
        3500,
      );
      if (res.ok) {
        fetched[key] = await res.json();
      }
    }),
  );

  if (fetched.hk || fetched.us || fetched.ashareSnap || fetched.dailyReview) {
    githubLedgerCache = fetched;
    return fetched;
  }
  return null;
}

function getMarketSessions(nowDate) {
  const fmt = (tz) => {
    const parts = new Intl.DateTimeFormat("en-GB", {
      timeZone: tz,
      weekday: "short",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).formatToParts(nowDate);
    const map = Object.fromEntries(parts.map((p) => [p.type, p.value]));
    const hhmm = Number(`${map.hour}${map.minute}`);
    const isWeekday = !["Sat", "Sun"].includes(map.weekday);
    return { time: `${map.hour}:${map.minute}:${map.second}`, hhmm, isWeekday, weekday: map.weekday };
  };

  const cn = fmt("Asia/Shanghai");
  const hk = fmt("Asia/Hong_Kong");
  const ny = fmt("America/New_York");

  const cnState = !cn.isWeekday
    ? "休市"
    : (cn.hhmm >= 930 && cn.hhmm <= 1130) || (cn.hhmm >= 1300 && cn.hhmm <= 1500)
      ? "交易中"
      : cn.hhmm > 1130 && cn.hhmm < 1300
        ? "午间休市"
        : "已收盘";

  const hkState = !hk.isWeekday
    ? "休市"
    : (hk.hhmm >= 930 && hk.hhmm <= 1200) || (hk.hhmm >= 1300 && hk.hhmm <= 1600)
      ? "交易中"
      : hk.hhmm > 1200 && hk.hhmm < 1300
        ? "午间休市"
        : "已收盘";

  const usState = !ny.isWeekday
    ? "休市"
    : ny.hhmm >= 930 && ny.hhmm <= 1600
      ? "交易中"
      : ny.hhmm >= 400 && ny.hhmm < 930
        ? "盘前"
        : ny.hhmm > 1600 && ny.hhmm <= 2000
          ? "盘后"
          : "已收盘";

  return {
    cn: { clock: cn.time, status: cnState, open: cnState === "交易中" },
    hk: { clock: hk.time, status: hkState, open: hkState === "交易中" },
    us: { clock: ny.time, status: usState, open: usState === "交易中" },
  };
}

function markAShareAccount(acc, tencentQuotes, todayDateStr) {
  let mv = 0;
  let liveHits = 0;
  const holdings = (acc.holdings || []).map((h) => {
    const q = tencentQuotes[h.symbol];
    const last = q ? q.last : h.prev_close;
    const prevClose = q ? q.prevClose : h.prev_close;
    const chgPct = q ? q.chgPct : 0;
    if (q) liveHits += 1;

    const marketValue = last * h.quantity;
    const costBasis = h.avg_cost * h.quantity;
    const unrealizedPnl = marketValue - costBasis;
    const unrealizedPct = costBasis > 0 ? (unrealizedPnl / costBasis) * 100 : 0;
    const todayPnl = (last - (h.bought_today ? h.avg_cost : prevClose)) * h.quantity;
    mv += marketValue;

    return {
      symbol: h.symbol,
      name: q?.name || h.name || h.symbol,
      quantity: h.quantity,
      avg_cost: round4(h.avg_cost),
      prev_close: round4(prevClose),
      last_px: round4(last),
      chg_pct: round2(chgPct),
      quote_time: q?.quoteTime || "",
      market_value_cny: round2(marketValue),
      unrealized_pnl_cny: round2(unrealizedPnl),
      unrealized_pct: round2(unrealizedPct),
      today_pnl_cny: round2(todayPnl),
      held_sessions: h.held_sessions,
      bought_today: Boolean(h.bought_today),
    };
  });

  holdings.sort((a, b) => b.unrealized_pnl_cny - a.unrealized_pnl_cny);

  const nav = acc.cash_cny + mv;
  const totalPnl = nav - acc.opening_cash_cny;
  const totalRetPct = acc.opening_cash_cny > 0 ? (totalPnl / acc.opening_cash_cny) * 100 : 0;
  const todayPnl = nav - acc.prev_nav_cny;
  const todayRetPct = acc.prev_nav_cny > 0 ? (todayPnl / acc.prev_nav_cny) * 100 : 0;

  // Separate true live-watch P&L (since 2026-12-15 open / 2026-12-14 close) from pre-live replay
  const liveBasePt = (acc.equity_curve || []).find((p) => p.date === "2026-12-14");
  const liveBaseNav = liveBasePt ? Number(liveBasePt.nav) : Number(acc.prev_nav_cny);
  const liveWatchPnl = nav - liveBaseNav;
  const liveWatchRetPct = liveBaseNav > 0 ? (liveWatchPnl / liveBaseNav) * 100 : 0;

  for (const h of holdings) {
    h.weight_pct = nav > 0 ? round2((h.market_value_cny / nav) * 100) : 0;
  }
  const longPct = nav > 0 ? round2((mv / nav) * 100) : 0;
  const cashPct = nav > 0 ? round2((acc.cash_cny / nav) * 100) : 0;

  const curve = [...(acc.equity_curve || [])];
  if (curve.length > 0 && curve[curve.length - 1].date !== todayDateStr) {
    const csi = tencentQuotes.sh000300;
    const lastBench = curve[curve.length - 1].bench || acc.opening_cash_cny;
    const liveBench = csi ? lastBench * (1 + csi.chgPct / 100) : lastBench;
    curve.push({
      date: `${todayDateStr} 实时`,
      nav: round2(nav),
      bench: round2(liveBench),
    });
  }

  return {
    display_name: acc.display_name,
    opening_cash_cny: acc.opening_cash_cny,
    prev_nav_cny: round2(acc.prev_nav_cny),
    cash_cny: round2(acc.cash_cny),
    market_value_cny: round2(mv),
    nav_cny: round2(nav),
    total_pnl_cny: round2(totalPnl),
    total_return_pct: round2(totalRetPct),
    today_pnl_cny: round2(todayPnl),
    today_return_pct: round2(todayRetPct),
    live_watch_start_date: "2026-12-15",
    live_watch_base_nav_cny: round2(liveBaseNav),
    live_watch_pnl_cny: round2(liveWatchPnl),
    live_watch_return_pct: round2(liveWatchRetPct),
    max_drawdown_pct: acc.max_drawdown_pct,
    holdings_count: holdings.length,
    live_quote_hits: liveHits,
    exposure: {
      long_pct: longPct,
      short_pct: 0,
      cash_pct: cashPct,
      net_pct: longPct,
      gross_pct: longPct,
    },
    holdings,
    equity_curve: curve,
  };
}

function markHKLedger(hkLedger, tencentQuotes, yahooQuotes) {
  let mv = 0;
  let hedgePnl = 0;
  let longPnl = 0;
  let liveHits = 0;

  const positions = (hkLedger.open_positions || []).map((p) => {
    const tq = tencentQuotes[hkTickerToTencent(p.ticker)];
    const yq = yahooQuotes[p.ticker];
    const q = tq || yq;
    const last = q ? q.last : p.last_px;
    const chgPct = q ? q.chgPct : 0;
    if (q) liveHits += 1;

    const marketValue = last * p.shares;
    const unrealizedPnl = (last - p.entry_px) * p.shares;
    const unrealizedPct = p.entry_px > 0 ? ((last - p.entry_px) / p.entry_px) * 100 : 0;
    mv += marketValue;
    if (p.role === "INVERSE_HEDGE_ETF") hedgePnl += unrealizedPnl;
    else longPnl += unrealizedPnl;

    return {
      ticker: p.ticker,
      name: p.name || tq?.name || p.ticker,
      role: p.role,
      shares: p.shares,
      entry_px: round4(p.entry_px),
      last_px: round4(last),
      today_chg_pct: round2(chgPct),
      quote_time: tq?.quoteTime || "",
      market_value_hkd: round2(marketValue),
      unrealized_pnl_hkd: round2(unrealizedPnl),
      unrealized_pct: round2(unrealizedPct),
      entry_ts: p.entry_ts,
    };
  });

  positions.sort((a, b) => b.unrealized_pnl_hkd - a.unrealized_pnl_hkd);

  const nav = Number(hkLedger.cash_hkd) + mv;
  const totalPnl = nav - Number(hkLedger.opening_cash_hkd || 1_000_000);
  const totalRetPct = (totalPnl / Number(hkLedger.opening_cash_hkd || 1_000_000)) * 100;

  let hkEqMv = 0;
  let hkInvMv = 0;
  for (const p of positions) {
    p.weight_pct = nav > 0 ? round2((p.market_value_hkd / nav) * 100) : 0;
    if (p.role === "INVERSE_HEDGE_ETF") hkInvMv += p.market_value_hkd;
    else hkEqMv += p.market_value_hkd;
  }
  const hkLongPct = nav > 0 ? round2((hkEqMv / nav) * 100) : 0;
  const hkInvPct = nav > 0 ? round2((hkInvMv / nav) * 100) : 0;
  const hkCashPct = nav > 0 ? round2((Number(hkLedger.cash_hkd) / nav) * 100) : 0;
  const hkNetBetaPct = nav > 0 ? round2(((hkEqMv - 2 * hkInvMv) / nav) * 100) : 0;

  const hsiQ = tencentQuotes[hkTickerToTencent("2800.HK")] || yahooQuotes["2800.HK"];
  const hstechQ = tencentQuotes[hkTickerToTencent("3033.HK")] || yahooQuotes["3033.HK"];
  const gldQ = tencentQuotes[hkTickerToTencent("2840.HK")] || yahooQuotes["2840.HK"];

  const hsiChg = hsiQ ? hsiQ.chgPct : Number(hkLedger.hsi_2800_chg_pct || 0);
  const hstechChg = hstechQ ? hstechQ.chgPct : Number(hkLedger.hstech_3033_chg_pct || 0);
  const gldChg = gldQ ? gldQ.chgPct : Number(hkLedger.gld_2840_chg_pct || 0);

  return {
    strategy: hkLedger.strategy,
    regime: hkLedger.regime,
    last_rebalance_date: hkLedger.last_rebalance_date,
    opening_cash_hkd: Number(hkLedger.opening_cash_hkd || 1_000_000),
    cash_hkd: round2(hkLedger.cash_hkd),
    market_value_hkd: round2(mv),
    nav_hkd: round2(nav),
    total_pnl_hkd: round2(totalPnl),
    total_return_pct: round3(totalRetPct),
    total_fees_hkd: round2(hkLedger.total_fees_hkd || 0),
    hedge_pnl_hkd: round2(hedgePnl),
    long_pnl_hkd: round2(longPnl),
    hsi_2800_chg_pct: round2(hsiChg),
    hstech_3033_chg_pct: round2(hstechChg),
    gld_2840_chg_pct: round2(gldChg),
    alpha_vs_hsi_pct: round2(totalRetPct - hsiChg),
    net_hsi_beta_est: round3(hkNetBetaPct / 100),
    exposure: {
      long_pct: hkLongPct,
      hedge_etf_pct: hkInvPct,
      cash_pct: hkCashPct,
      net_beta_pct: hkNetBetaPct,
      gross_pct: round2(hkLongPct + hkInvPct),
    },
    live_quote_hits: liveHits,
    positions,
  };
}

function markUSLedger(usLedger, tencentQuotes, yahooQuotes) {
  let mv = 0;
  let hedgePnl = 0;
  let longPnl = 0;
  let liveHits = 0;

  const positions = (usLedger.open_positions || []).map((p) => {
    const q = yahooQuotes[p.ticker] || tencentQuotes[usTickerToTencent(p.ticker)];
    const last = q ? q.last : p.last_px;
    const chgPct = q ? q.chgPct : 0;
    if (q) liveHits += 1;

    const marketValue = last * p.shares;
    const unrealizedPnl = (last - p.entry_px) * p.shares;
    const costAbs = Math.abs(p.entry_px * p.shares);
    const unrealizedPct = costAbs > 0 ? (unrealizedPnl / costAbs) * 100 : 0;
    mv += marketValue;
    if (p.side === "SHORT_HEDGE" || p.shares < 0) hedgePnl += unrealizedPnl;
    else longPnl += unrealizedPnl;

    return {
      ticker: p.ticker,
      side: p.side,
      shares: p.shares,
      entry_px: round3(p.entry_px),
      last_px: round3(last),
      today_chg_pct: round2(chgPct),
      quote_time: tencentQuotes[usTickerToTencent(p.ticker)]?.quoteTime || "",
      market_value_usd: round2(marketValue),
      unrealized_pnl_usd: round2(unrealizedPnl),
      unrealized_pct: round2(unrealizedPct),
      entry_ts: p.entry_ts,
    };
  });

  positions.sort((a, b) => b.unrealized_pnl_usd - a.unrealized_pnl_usd);

  const nav = Number(usLedger.cash_usd) + mv;
  const opening = Number(usLedger.opening_cash_usd || 100_000);
  const totalPnl = nav - opening;
  const totalRetPct = (totalPnl / opening) * 100;

  let usLongMv = 0;
  let usShortAbs = 0;
  for (const p of positions) {
    p.weight_pct = nav > 0 ? round2((p.market_value_usd / nav) * 100) : 0;
    if (p.market_value_usd >= 0) usLongMv += p.market_value_usd;
    else usShortAbs += Math.abs(p.market_value_usd);
  }
  const usLongPct = nav > 0 ? round2((usLongMv / nav) * 100) : 0;
  const usShortPct = nav > 0 ? round2((usShortAbs / nav) * 100) : 0;
  const usNetPct = round2(usLongPct - usShortPct);
  const usCashDefensePct = round2(Math.max(0, 100 - usLongPct));

  const qqqQ = yahooQuotes.QQQ || tencentQuotes[usTickerToTencent("QQQ")];
  const spyQ = yahooQuotes.SPY || tencentQuotes[usTickerToTencent("SPY")];
  const gldQ = yahooQuotes.GLD || tencentQuotes[usTickerToTencent("GLD")];
  const qqqChg = qqqQ ? qqqQ.chgPct : Number(usLedger.qqq_chg_pct || 0);
  const spyChg = spyQ ? spyQ.chgPct : Number(usLedger.spy_chg_pct || 0);
  const gldChg = gldQ ? gldQ.chgPct : Number(usLedger.gld_chg_pct || 0);

  const realizedPnl = (usLedger.closed_trades || []).reduce(
    (acc, tr) => acc + Number(tr.realized_pnl_usd || 0),
    0,
  );

  return {
    strategy: usLedger.strategy,
    regime: usLedger.regime,
    last_rebalance_date: usLedger.last_rebalance_date,
    opening_cash_usd: opening,
    cash_usd: round2(usLedger.cash_usd),
    market_value_usd: round2(mv),
    nav_usd: round2(nav),
    total_pnl_usd: round2(totalPnl),
    total_return_pct: round3(totalRetPct),
    v2_live_pnl_usd: round2(hedgePnl + longPnl),
    v1_legacy_realized_pnl_usd: round2(realizedPnl),
    hedge_pnl_usd: round2(hedgePnl),
    long_pnl_usd: round2(longPnl),
    qqq_chg_pct: round2(qqqChg),
    spy_chg_pct: round2(spyChg),
    gld_chg_pct: round2(gldChg),
    alpha_vs_qqq_pct: round2(totalRetPct - qqqChg),
    net_equity_exposure: round3(usNetPct / 100),
    exposure: {
      long_pct: usLongPct,
      short_pct: usShortPct,
      cash_pct: usCashDefensePct,
      net_pct: usNetPct,
      gross_pct: round2(usLongPct + usShortPct),
    },
    live_quote_hits: liveHits,
    positions,
    closed_trades: usLedger.closed_trades || [],
  };
}

export async function GET(request) {
  const startedAt = performance.now();
  const session = verifySessionRequest(request);
  if (!session.authenticated) {
    metric("qtrade.dashboard.fetch", 1, { outcome: "unauthorized" });
    return new Response(
      JSON.stringify({
        ok: false,
        authenticated: false,
        error: "Authentication required",
        mode: "READ_ONLY_PAPER_SIMULATION",
        live_trading_enabled: false,
      }),
      {
        status: 401,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "private, no-store",
        },
      },
    );
  }
  try {
    const reqUrl = new URL(request.url);
    const forceRefresh = reqUrl.searchParams.get("force") === "1";

    const now = new Date();
    const shanghaiParts = new Intl.DateTimeFormat("en-CA", {
      timeZone: "Asia/Shanghai",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).format(now);

    // 1. Optional live ledger refresh from private GitHub repo — ALWAYS pick newer timestamp
    const ghLedgers = await maybeFetchGithubLedgers(forceRefresh);
    const hkLedger = pickNewer(ghLedgers?.hk, BASE_SNAPSHOT.hk, ["updated_at_hk", "updated_at_shanghai"]);
    const usLedger = pickNewer(ghLedgers?.us, BASE_SNAPSHOT.us, ["updated_at_shanghai", "updated_at_et"]);
    const dailyReview = pickNewer(ghLedgers?.dailyReview, BASE_SNAPSHOT.daily_review, [
      "generated_at_shanghai",
      "review_date",
    ]);

    const ghEventsDate = String(ghLedgers?.ashareSnap?.updated_at_shanghai || "").slice(0, 10);
    const activeExecEvents =
      ghEventsDate === shanghaiParts && Array.isArray(ghLedgers?.ashareSnap?.events) && ghLedgers.ashareSnap.events.length
        ? ghLedgers.ashareSnap.events
        : BASE_SNAPSHOT.ashare.today_exec_v5d_events || [];

    const ashareAccounts = applyIntradayExecEvents(
      BASE_SNAPSHOT.ashare.accounts,
      activeExecEvents,
      shanghaiParts,
      BASE_SNAPSHOT.ashare.last_settled_session,
    );

    // 2. Collect all tickers across CN, HK, US
    const cnCodes = ["sh000300", "sh000001", "sz399006"];
    for (const acc of Object.values(ashareAccounts)) {
      for (const h of acc.holdings || []) cnCodes.push(h.symbol);
    }
    for (const etf of BASE_SNAPSHOT.ashare.t0_etfs || []) cnCodes.push(etf.symbol);

    const hkTickers = Array.from(
      new Set([
        ...(hkLedger.open_positions || []).map((p) => p.ticker),
        "2800.HK",
        "3033.HK",
        "2840.HK",
      ]),
    );
    const hkTencentCodes = hkTickers.map(hkTickerToTencent);

    const usTickers = Array.from(
      new Set([...(usLedger.open_positions || []).map((p) => p.ticker), "QQQ", "SPY", "GLD"]),
    );
    const usTencentCodes = usTickers.map(usTickerToTencent);

    // 3. Fetch CN + HK + US in one ultra-fast parallel Tencent batch (~300ms, zero rate limit)
    const tencentQuotes = await fetchTencentQuotes([
      ...cnCodes,
      ...hkTencentCodes,
      ...usTencentCodes,
    ]);

    // Fallback Yahoo fetch only for any missed HK or US tickers
    const missedYahoo = [
      ...hkTickers.filter((tk) => !tencentQuotes[hkTickerToTencent(tk)]),
      ...usTickers.filter((tk) => !tencentQuotes[usTickerToTencent(tk)]),
    ];
    const yahooFallback = missedYahoo.length ? await fetchYahooBatchQuotes(missedYahoo) : {};

    const markedAShare = {};
    for (const [k, acc] of Object.entries(ashareAccounts)) {
      markedAShare[k] = markAShareAccount(acc, tencentQuotes, shanghaiParts);
    }

    const t0Etfs = (BASE_SNAPSHOT.ashare.t0_etfs || []).map((e) => {
      const q = tencentQuotes[e.symbol];
      return {
        symbol: e.symbol,
        name: q?.name || e.name,
        last_px: q ? round4(q.last) : null,
        chg_pct: q ? q.chgPct : 0,
      };
    });

    const hkMarked = markHKLedger(hkLedger, tencentQuotes, yahooFallback);
    const usMarked = markUSLedger(usLedger, tencentQuotes, yahooFallback);

    const csi300 = tencentQuotes.sh000300 || null;
    const sse = tencentQuotes.sh000001 || null;
    const latencyMs = Math.round(performance.now() - startedAt);
    const totalHits =
      (markedAShare.top20_v3_5d_drop2?.live_quote_hits || 0) +
      hkMarked.live_quote_hits +
      usMarked.live_quote_hits;

    metric("qtrade.dashboard.fetch", 1, { outcome: totalHits > 0 ? "success" : "degraded" });
    metric("qtrade.dashboard.duration_ms", latencyMs, {
      outcome: totalHits > 0 ? "success" : "degraded",
    });

    const body = {
      ok: true,
      mode: "READ_ONLY_PAPER_SIMULATION",
      live_trading_enabled: false,
      generated_at_iso: now.toISOString(),
      shanghai_date: shanghaiParts,
      latency_ms: latencyMs,
      live_quote_count: Object.keys(tencentQuotes).length + Object.keys(yahooFallback).length,
      quote_clocks: {
        cn: csi300?.quoteTime || sse?.quoteTime || "",
        hk: tencentQuotes[hkTickerToTencent("2800.HK")]?.quoteTime || "",
        us: tencentQuotes[usTickerToTencent("QQQ")]?.quoteTime || "",
      },
      ledger_source: ghLedgers ? "github+snapshot_merged" : "cloud_snapshot",
      sessions: getMarketSessions(now),
      ashare: {
        inception_date: BASE_SNAPSHOT.ashare.inception_date,
        last_settled_session: BASE_SNAPSHOT.ashare.last_settled_session,
        benchmarks: {
          csi300: csi300 ? { last: round2(csi300.last), chg_pct: csi300.chgPct } : null,
          sse: sse ? { last: round2(sse.last), chg_pct: sse.chgPct } : null,
        },
        accounts: markedAShare,
        t0_etfs: t0Etfs,
        today_exec_v5d_events: activeExecEvents,
      },
      hk: hkMarked,
      us: usMarked,
      benchmarks_oos: BASE_SNAPSHOT.benchmarks_oos,
      us_7d_1m_audit: BASE_SNAPSHOT.us_7d_1m_audit,
      daily_review: dailyReview || null,
      cloud_schedule: [
        { bjt: "09:32", market: "A股 + 港股", action: "开盘计划执行 & 防跳空评估" },
        { bjt: "10:16", market: "港股", action: "10:15 防跳空截止成交 & 早盘盯市" },
        { bjt: "14:00", market: "A股 + 港股", action: "午盘实时盯市" },
        { bjt: "15:18", market: "A股", action: "收盘 1m 高频微结构因子入库" },
        { bjt: "16:18", market: "港股 + 亚太复盘", action: "16:10 官收结算 + 亚太策略/调参六维复盘" },
        { bjt: "22:32", market: "美股", action: "美东 09:32 开盘调仓与对冲" },
        { bjt: "23:32", market: "美股", action: "美东 10:30 防跳空 VWAP 截止成交" },
        { bjt: "02:00", market: "美股", action: "美股午盘实时盯市" },
        { bjt: "05:05", market: "美股 + 全天复盘", action: "美股收盘最终结算 + 三市场调参决策更新" },
      ],
    };

    return new Response(JSON.stringify(body), {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "private, no-store",
      },
    });
  } catch (err) {
    const latencyMs = Math.round(performance.now() - startedAt);
    metric("qtrade.dashboard.fetch", 1, { outcome: "error" });
    metric("qtrade.dashboard.duration_ms", latencyMs, { outcome: "error" });
    return new Response(
      JSON.stringify({
        ok: false,
        mode: "READ_ONLY_PAPER_SIMULATION",
        live_trading_enabled: false,
        error: err instanceof Error ? err.message : "Unknown error",
      }),
      {
        status: 500,
        headers: { "Content-Type": "application/json; charset=utf-8" },
      },
    );
  }
}
