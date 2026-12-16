const state = {
  authenticated: false,
  data: null,
  activeTab: "overview",
  activeAShareAccount: "top20_v3_8d_drop2",
  ashareSortKey: "unrealized_pnl_cny",
  positionsFilter: "all",
  positionsSortKey: "abs_weight",
  refreshIntervalMs: Number(localStorage.getItem("qtrade_refresh_ms_v2") ?? 2000),
  inFlight: false,
  prevPrices: {},
  tickDelta: {},
  lastChangedCount: 0,
  palette: localStorage.getItem("qtrade_palette") || "cn",
  timerId: null,
};

function tickCls(key) {
  const d = state.tickDelta[key];
  if (d > 0) return "tick-up";
  if (d < 0) return "tick-down";
  return "";
}

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtNum(n, digits = 2) {
  const num = Number(n);
  if (!Number.isFinite(num)) return "--";
  return num.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtSigned(n, prefix = "", digits = 2) {
  const num = Number(n);
  if (!Number.isFinite(num)) return "--";
  const sign = num > 0 ? "+" : num < 0 ? "-" : "";
  return `${sign}${prefix}${fmtNum(Math.abs(num), digits)}`;
}

function fmtPct(n, digits = 2) {
  const num = Number(n);
  if (!Number.isFinite(num)) return "--";
  const sign = num > 0 ? "+" : "";
  return `${sign}${num.toFixed(digits)}%`;
}

function dirCls(n) {
  const num = Number(n);
  if (num > 0) return "is-up";
  if (num < 0) return "is-down";
  return "";
}

function bgDirCls(n) {
  const num = Number(n);
  if (num > 0) return "bg-up";
  if (num < 0) return "bg-down";
  return "";
}

function applyPalette() {
  document.body.dataset.palette = state.palette;
  const btn = document.getElementById("paletteToggle");
  if (btn) btn.textContent = state.palette === "cn" ? "红涨绿跌" : "绿涨红跌";
}

function renderSessions(data) {
  const s = data.sessions;
  const strip = document.getElementById("sessionStrip");
  if (!strip || !s) return;
  const items = [
    ["A股", s.cn],
    ["港股", s.hk],
    ["美股", s.us],
  ];
  strip.innerHTML = items
    .map(
      ([label, info]) =>
        `<span class="sess-pill ${info.open ? "is-open" : ""}">
          <span class="sess-dot"></span>${esc(label)} ${esc(info.clock.slice(0, 5))} · ${esc(info.status)}
        </span>`,
    )
    .join("");

  const sub = document.getElementById("metaSubtitle");
  if (sub) {
    const dt = new Date(data.generated_at_iso).toLocaleTimeString("zh-CN", { hour12: false });
    const qc = data.quote_clocks || {};
    const clockParts = [
      qc.cn ? `A股 ${qc.cn}` : "",
      qc.hk ? `港股 ${qc.hk}` : "",
      qc.us ? `美股 ${qc.us}` : "",
    ]
      .filter(Boolean)
      .join(" · ");
    const chgNote = state.lastChangedCount > 0 ? ` · 本跳变动 ${state.lastChangedCount} 只` : "";
    sub.textContent = `同步 ${dt}${clockParts ? ` · 行情时刻 [${clockParts}]` : ""} · 延迟 ${data.latency_ms}ms${chgNote}`;
  }
}

function renderHeroCards(data) {
  const a5 = data.ashare.accounts.top20_v3_5d_drop2;
  const a8 = data.ashare.accounts.top20_v3_8d_drop2;
  const csi = data.ashare.benchmarks.csi300;
  const hk = data.hk;
  const us = data.us;

  const html = `
    <article class="card">
      <div class="hero-top">
        <span class="market-tag"><span class="flag-chip">CN</span>A股主板 Top-20 v3</span>
        <span class="regime-pill bull">8天换2 主轨 / 5天换2</span>
      </div>
      <div class="nav-big">¥${fmtNum(a8.nav_cny)}</div>
      <div class="pnl-row">
        <span class="pill-val ${bgDirCls(a8.live_watch_pnl_cny)}">12-15跟盘以来 ${fmtPct(a8.live_watch_return_pct)} (${fmtSigned(a8.live_watch_pnl_cny, "¥", 0)})</span>
        <span class="${dirCls(a8.today_pnl_cny)}">今日 ${fmtSigned(a8.today_pnl_cny, "¥", 0)} (${fmtPct(a8.today_return_pct)})</span>
      </div>
      <div class="hero-metrics">
        <div class="hm-item">
          <span class="hm-label">11-02起连续回放+实盘 (8d / 5d)</span>
          <span class="hm-val ${dirCls(a8.total_pnl_cny)}">${fmtPct(a8.total_return_pct)} / ¥${fmtNum(a5.nav_cny, 0)} (${fmtPct(a5.total_return_pct)})</span>
        </div>
        <div class="hm-item">
          <span class="hm-label">沪深300 今日基准</span>
          <span class="hm-val ${dirCls(csi?.chg_pct)}">${csi ? `${fmtNum(csi.last, 1)} (${fmtPct(csi.chg_pct)})` : "--"}</span>
        </div>
      </div>
    </article>

    <article class="card">
      <div class="hero-top">
        <span class="market-tag"><span class="flag-chip">HK</span>港股 Core65 + 7500对冲</span>
        <span class="regime-pill">${esc(hk.regime)}</span>
      </div>
      <div class="nav-big">HK$${fmtNum(hk.nav_hkd)}</div>
      <div class="pnl-row">
        <span class="pill-val ${bgDirCls(hk.total_pnl_hkd)}">实时 ${fmtPct(hk.total_return_pct, 2)} (${fmtSigned(hk.total_pnl_hkd, "HK$", 0)})</span>
        <span class="${dirCls(hk.alpha_vs_hsi_pct)}">超额恒指 ${fmtPct(hk.alpha_vs_hsi_pct)}</span>
      </div>
      <div class="hero-metrics">
        <div class="hm-item">
          <span class="hm-label">7500.HK 免税反指对冲腿</span>
          <span class="hm-val ${dirCls(hk.hedge_pnl_hkd)}">${fmtSigned(hk.hedge_pnl_hkd, "HK$", 0)} (净Beta ${(Number(hk.net_hsi_beta_est) * 100).toFixed(0)}%)</span>
        </div>
        <div class="hm-item">
          <span class="hm-label">恒指 2800 / 恒科 3033</span>
          <span class="hm-val ${dirCls(hk.hsi_2800_chg_pct)}">${fmtPct(hk.hsi_2800_chg_pct)} / ${fmtPct(hk.hstech_3033_chg_pct)}</span>
        </div>
      </div>
    </article>

    <article class="card">
      <div class="hero-top">
        <span class="market-tag"><span class="flag-chip">US</span>美股纳指 C6_BlendV2</span>
        <span class="regime-pill">${esc(us.regime)}</span>
      </div>
      <div class="nav-big">$${fmtNum(us.nav_usd)}</div>
      <div class="pnl-row">
        <span class="pill-val ${bgDirCls(us.total_pnl_usd)}">连续 ${fmtPct(us.total_return_pct, 2)} (${fmtSigned(us.total_pnl_usd, "$", 2)})</span>
        <span class="${dirCls(us.v2_live_pnl_usd)}">新引擎净赚 ${fmtSigned(us.v2_live_pnl_usd, "$", 2)}</span>
      </div>
      <div class="hero-metrics">
        <div class="hm-item">
          <span class="hm-label">QQQ -30 空头对冲腿</span>
          <span class="hm-val ${dirCls(us.hedge_pnl_usd)}">${fmtSigned(us.hedge_pnl_usd, "$", 2)} (净敞口 0%)</span>
        </div>
        <div class="hm-item">
          <span class="hm-label">QQQ / SPY / GLD</span>
          <span class="hm-val ${dirCls(us.qqq_chg_pct)}">${fmtPct(us.qqq_chg_pct)} / ${fmtPct(us.spy_chg_pct)} / ${fmtPct(us.gld_chg_pct)}</span>
        </div>
      </div>
    </article>
  `;

  document.getElementById("heroCards").innerHTML = html;
}

function renderEquityChart(data) {
  const wrap = document.getElementById("equityChartWrap");
  const c5 = data.ashare.accounts.top20_v3_5d_drop2.equity_curve || [];
  const c8 = data.ashare.accounts.top20_v3_8d_drop2.equity_curve || [];
  if (!wrap || c5.length < 2) return;

  const W = 720;
  const H = 250;
  const pad = { top: 18, right: 16, bottom: 28, left: 60 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const allVals = [
    ...c5.map((p) => p.nav),
    ...c5.map((p) => p.bench),
    ...c8.map((p) => p.nav),
  ];
  const minV = Math.min(...allVals) * 0.992;
  const maxV = Math.max(...allVals) * 1.008;
  const spanV = Math.max(1, maxV - minV);

  const xOf = (idx) => pad.left + (idx / Math.max(1, c5.length - 1)) * plotW;
  const yOf = (val) => pad.top + ((maxV - val) / spanV) * plotH;

  const buildPath = (arr, key) =>
    arr
      .map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p[key]).toFixed(1)}`)
      .join(" ");

  const ticks = 4;
  let gridSvg = "";
  for (let i = 0; i <= ticks; i += 1) {
    const val = minV + (spanV * i) / ticks;
    const y = yOf(val).toFixed(1);
    gridSvg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3,4" />`;
    gridSvg += `<text x="${pad.left - 8}" y="${Number(y) + 4}" fill="#64748b" font-size="10.5" font-family="JetBrains Mono, monospace" text-anchor="end">${(val / 10000).toFixed(1)}w</text>`;
  }

  const labelStep = Math.max(1, Math.floor(c5.length / 5));
  let xLabelsSvg = "";
  for (let i = 0; i < c5.length; i += labelStep) {
    const lbl = c5[i].date.slice(5);
    xLabelsSvg += `<text x="${xOf(i).toFixed(1)}" y="${H - 6}" fill="#64748b" font-size="10.5" font-family="JetBrains Mono, monospace" text-anchor="middle">${esc(lbl)}</text>`;
  }

  const p5 = buildPath(c5, "nav");
  const p8 = c8.length === c5.length ? buildPath(c8, "nav") : "";
  const pb = buildPath(c5, "bench");
  const area5 = `${p5} L${xOf(c5.length - 1).toFixed(1)},${(H - pad.bottom).toFixed(1)} L${pad.left},${(H - pad.bottom).toFixed(1)} Z`;

  wrap.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="250" id="eqSvg" style="display:block;overflow:visible">
      <defs>
        <linearGradient id="g5" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.24" />
          <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.0" />
        </linearGradient>
      </defs>
      ${gridSvg}
      ${xLabelsSvg}
      <path d="${area5}" fill="url(#g5)" />
      <path d="${pb}" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,4" />
      ${p8 ? `<path d="${p8}" fill="none" stroke="#f59e0b" stroke-width="2" />` : ""}
      <path d="${p5}" fill="none" stroke="#38bdf8" stroke-width="2.4" />
      <line id="eqCross" x1="0" y1="${pad.top}" x2="0" y2="${H - pad.bottom}" stroke="rgba(148,163,184,0.45)" stroke-dasharray="3,3" style="display:none" />
      <circle id="eqDot5" r="4" fill="#38bdf8" stroke="#060911" stroke-width="2" style="display:none" />
      <circle id="eqDot8" r="4" fill="#f59e0b" stroke="#060911" stroke-width="2" style="display:none" />
    </svg>
    <div class="chart-tooltip" id="eqTip"></div>
  `;

  const svg = document.getElementById("eqSvg");
  const tip = document.getElementById("eqTip");
  const cross = document.getElementById("eqCross");
  const dot5 = document.getElementById("eqDot5");
  const dot8 = document.getElementById("eqDot8");

  svg.addEventListener("mousemove", (ev) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((ev.clientX - rect.left) / rect.width) * W;
    const idx = Math.max(
      0,
      Math.min(c5.length - 1, Math.round(((relX - pad.left) / plotW) * (c5.length - 1))),
    );
    const pt5 = c5[idx];
    const pt8 = c8[idx];
    const cx = xOf(idx);

    cross.setAttribute("x1", cx.toFixed(1));
    cross.setAttribute("x2", cx.toFixed(1));
    cross.style.display = "block";
    dot5.setAttribute("cx", cx.toFixed(1));
    dot5.setAttribute("cy", yOf(pt5.nav).toFixed(1));
    dot5.style.display = "block";
    if (pt8) {
      dot8.setAttribute("cx", cx.toFixed(1));
      dot8.setAttribute("cy", yOf(pt8.nav).toFixed(1));
      dot8.style.display = "block";
    }

    tip.innerHTML = `
      <div style="color:#94a3b8;margin-bottom:4px">${esc(pt5.date)}</div>
      <div style="color:#38bdf8">5天换2: ¥${fmtNum(pt5.nav, 0)}</div>
      ${pt8 ? `<div style="color:#f59e0b">8天换2: ¥${fmtNum(pt8.nav, 0)}</div>` : ""}
      <div style="color:#94a3b8">沪深300: ¥${fmtNum(pt5.bench, 0)}</div>
    `;
    tip.style.display = "block";
    const pxX = ev.clientX - rect.left;
    tip.style.left = `${pxX > rect.width * 0.62 ? pxX - 165 : pxX + 14}px`;
    tip.style.top = "12px";
  });

  svg.addEventListener("mouseleave", () => {
    cross.style.display = "none";
    dot5.style.display = "none";
    dot8.style.display = "none";
    tip.style.display = "none";
  });
}

function renderT0AndEvents(data) {
  const t0El = document.getElementById("t0Strip");
  t0El.innerHTML = (data.ashare.t0_etfs || [])
    .map(
      (e) => `
      <div class="t0-chip">
        <div class="t0-name">${esc(e.name)}</div>
        <div class="t0-row">
          <span>${e.last_px ? fmtNum(e.last_px, 3) : "--"}</span>
          <span class="${dirCls(e.chg_pct)}">${fmtPct(e.chg_pct)}</span>
        </div>
      </div>`,
    )
    .join("");

  const evEl = document.getElementById("execEventsList");
  const events = data.ashare.today_exec_v5d_events || [];
  evEl.innerHTML = events.length
    ? events
        .map((ev) => {
          const isSell = String(ev.action || "").includes("SELL");
          return `
            <div class="ev-row">
              <div>
                <span class="ev-badge ${isSell ? "ev-sell" : "ev-buy"}">${isSell ? "开盘即卖" : "开盘即买"}</span>
                <strong style="margin-left:6px">${esc(ev.name || ev.symbol)}</strong>
                <span class="sym-name">${esc(ev.symbol)}</span>
              </div>
              <div style="font-family:var(--mono);font-size:12px">
                ${fmtNum(ev.quantity, 0)}股 @ <strong>${fmtNum(ev.exec_px, 2)}</strong>
                <span class="${dirCls(ev.open_gap_pct)}" style="margin-left:6px">(${fmtPct(ev.open_gap_pct)})</span>
              </div>
            </div>`;
        })
        .join("")
    : `<div class="card-sub">今日无调仓委托</div>`;
}

function renderHedgeSummary(data) {
  const a5 = data.ashare.accounts.top20_v3_5d_drop2;
  const eg = data.ashare.accounts.etf30k_v3_growth;
  const es = data.ashare.accounts.etf30k_v3_safe;
  const hk = data.hk;
  const us = data.us;

  document.getElementById("hedgeSummaryGrid").innerHTML = `
    <div class="hedge-box">
      <h3>A 股极端踩踏熔断 + 30k ETF 双稳仓</h3>
      <div class="hedge-stat"><span>Top-20 5d 累计超额</span><strong class="${dirCls(a5.total_return_pct)}">${fmtPct(a5.total_return_pct)} (历史最大回撤 ${a5.max_drawdown_pct}%)</strong></div>
      <div class="hedge-stat"><span>3万 19-ETF 进取轮动</span><strong class="${dirCls(eg.total_pnl_cny)}">¥${fmtNum(eg.nav_cny, 2)} (${fmtPct(eg.total_return_pct)})</strong></div>
      <div class="hedge-stat"><span>3万 19-ETF 稳健低撤</span><strong class="${dirCls(es.total_pnl_cny)}">¥${fmtNum(es.nav_cny, 2)} (${fmtPct(es.total_return_pct)})</strong></div>
    </div>
    <div class="hedge-box">
      <h3>港股 Core65 + 免税 7500.HK 护盘</h3>
      <div class="hedge-stat"><span>8 只多头核心股盈亏</span><strong class="${dirCls(hk.long_pnl_hkd)}">${fmtSigned(hk.long_pnl_hkd, "HK$", 0)}</strong></div>
      <div class="hedge-stat"><span>7500.HK 两倍反指盈亏</span><strong class="${dirCls(hk.hedge_pnl_hkd)}">${fmtSigned(hk.hedge_pnl_hkd, "HK$", 0)}</strong></div>
      <div class="hedge-stat"><span>已付首日印花税+佣金</span><strong>HK$${fmtNum(hk.total_fees_hkd, 2)}</strong></div>
    </div>
    <div class="hedge-box">
      <h3>美股纳指 C6_BlendV2 + QQQ 空头护盘</h3>
      <div class="hedge-stat"><span>6 只低波龙头多头盈亏</span><strong class="${dirCls(us.long_pnl_usd)}">${fmtSigned(us.long_pnl_usd, "$", 2)}</strong></div>
      <div class="hedge-stat"><span>QQQ -30 空头对冲盈利</span><strong class="${dirCls(us.hedge_pnl_usd)}">${fmtSigned(us.hedge_pnl_usd, "$", 2)}</strong></div>
      <div class="hedge-stat"><span>旧版 ORB 历史平仓（已退役）</span><strong class="${dirCls(us.v1_legacy_realized_pnl_usd)}">${fmtSigned(us.v1_legacy_realized_pnl_usd, "$", 2)}</strong></div>
    </div>
  `;
}

function renderAllocCard(item) {
  const longW = Math.max(0, Math.min(100, Number(item.longPct || 0)));
  const hedgeW = Math.max(0, Math.min(100 - longW, Number(item.hedgePct || 0)));
  const cashW = Math.max(0, Math.min(100 - longW - hedgeW, Number(item.cashPct || 0)));
  return `
    <div class="alloc-box">
      <div class="alloc-top">
        <div>
          <span class="flag-chip">${esc(item.tag)}</span>
          <strong class="alloc-name">${esc(item.title)}</strong>
        </div>
        <span class="alloc-net">净敞口 <strong>${esc(item.netLabel)}</strong></span>
      </div>
      <div class="alloc-bar" title="多头 ${longW.toFixed(1)}% / 对冲 ${hedgeW.toFixed(1)}% / 现金 ${cashW.toFixed(1)}%">
        ${longW > 0.2 ? `<div class="ab-seg ab-long" style="width:${longW.toFixed(1)}%"></div>` : ""}
        ${hedgeW > 0.2 ? `<div class="ab-seg ab-hedge" style="width:${hedgeW.toFixed(1)}%"></div>` : ""}
        ${cashW > 0.2 ? `<div class="ab-seg ab-cash" style="width:${cashW.toFixed(1)}%"></div>` : ""}
      </div>
      <div class="alloc-foot">
        <span>多头 <strong>${longW.toFixed(1)}%</strong></span>
        ${item.hedgeText ? `<span>${esc(item.hedgeText)}</span>` : ""}
        <span>现金 <strong>${cashW.toFixed(1)}%</strong></span>
        <span>${esc(item.countLabel)}</span>
      </div>
    </div>`;
}

function renderPositionsBoard(data) {
  const a8 = data.ashare.accounts.top20_v3_8d_drop2;
  const a5 = data.ashare.accounts.top20_v3_5d_drop2;
  const eg = data.ashare.accounts.etf30k_v3_growth;
  const es = data.ashare.accounts.etf30k_v3_safe;
  const hk = data.hk;
  const us = data.us;

  const hkExp = hk.exposure || { long_pct: 65, hedge_etf_pct: 30, cash_pct: 5, net_beta_pct: 5 };
  const usExp = us.exposure || { long_pct: 20, short_pct: 19, cash_pct: 80, net_pct: 1 };
  const a8Exp = a8.exposure || { long_pct: 99.9, cash_pct: 0.1, net_pct: 99.9 };
  const a5Exp = a5.exposure || { long_pct: 99.8, cash_pct: 0.2, net_pct: 99.8 };
  const egExp = eg.exposure || { long_pct: 90.3, cash_pct: 9.7, net_pct: 90.3 };
  const esExp = es.exposure || { long_pct: 74.8, cash_pct: 25.2, net_pct: 74.8 };

  const overviewItems = [
    {
      tag: "CN",
      title: "A股 Top-20 (8天换2)",
      longPct: a8Exp.long_pct,
      hedgePct: 0,
      cashPct: a8Exp.cash_pct,
      netLabel: `+${fmtNum(a8Exp.net_pct, 1)}%`,
      hedgeText: "满仓轮动",
      countLabel: `${a8.holdings_count} 只`,
    },
    {
      tag: "HK",
      title: "港股 Core65 + 7500对冲",
      longPct: hkExp.long_pct,
      hedgePct: hkExp.hedge_etf_pct,
      cashPct: hkExp.cash_pct,
      netLabel: `${fmtPct(hkExp.net_beta_pct, 1)} Beta`,
      hedgeText: `7500反指 ${fmtNum(hkExp.hedge_etf_pct, 1)}%`,
      countLabel: `${hk.positions.length} 只`,
    },
    {
      tag: "US",
      title: "美股纳指 多空中性",
      longPct: usExp.long_pct,
      hedgePct: usExp.short_pct,
      cashPct: Math.max(0, 100 - usExp.long_pct - usExp.short_pct),
      netLabel: `${fmtPct(usExp.net_pct, 1)}`,
      hedgeText: `QQQ空 -${fmtNum(usExp.short_pct, 1)}%`,
      countLabel: `${us.positions.length} 只`,
    },
  ];

  const ovEl = document.getElementById("overviewAllocGrid");
  if (ovEl) ovEl.innerHTML = overviewItems.map(renderAllocCard).join("");

  const fullItems = [
    ...overviewItems,
    {
      tag: "CN",
      title: "A股 Top-20 (5天换2)",
      longPct: a5Exp.long_pct,
      hedgePct: 0,
      cashPct: a5Exp.cash_pct,
      netLabel: `+${fmtNum(a5Exp.net_pct, 1)}%`,
      hedgeText: "满仓轮动",
      countLabel: `${a5.holdings_count} 只`,
    },
    {
      tag: "CN",
      title: "A股 3w 19-ETF 进取",
      longPct: egExp.long_pct,
      hedgePct: 0,
      cashPct: egExp.cash_pct,
      netLabel: `+${fmtNum(egExp.net_pct, 1)}%`,
      hedgeText: "国债+红利",
      countLabel: `${eg.holdings_count} 只`,
    },
    {
      tag: "CN",
      title: "A股 3w 19-ETF 稳健",
      longPct: esExp.long_pct,
      hedgePct: 0,
      cashPct: esExp.cash_pct,
      netLabel: `+${fmtNum(esExp.net_pct, 1)}%`,
      hedgeText: "国债防守",
      countLabel: `${es.holdings_count} 只`,
    },
  ];
  const fullEl = document.getElementById("positionsAllocGrid");
  if (fullEl) fullEl.innerHTML = fullItems.map(renderAllocCard).join("");

  // Build unified positions rows
  const allRows = [];
  const pushA = (key, label, acc) => {
    for (const h of acc.holdings || []) {
      const w = Number(h.weight_pct ?? (acc.nav_cny > 0 ? (h.market_value_cny / acc.nav_cny) * 100 : 0));
      allRows.push({
        group: key,
        groupLabel: label,
        tag: "CN",
        symbol: h.symbol,
        name: h.name || h.symbol,
        role: h.bought_today ? "今日新进" : "多头",
        isHedge: false,
        weight_pct: w,
        abs_weight: Math.abs(w),
        shares: h.quantity,
        entry_px: h.avg_cost,
        last_px: h.last_px,
        pxDigits: h.last_px < 5 ? 3 : 2,
        chg_pct: h.chg_pct,
        mvText: `¥${fmtNum(h.market_value_cny, 0)}`,
        pnl: h.unrealized_pnl_cny,
        pnlText: `${fmtSigned(h.unrealized_pnl_cny, "¥", 0)} (${fmtPct(h.unrealized_pct)})`,
        unrealized_pct: h.unrealized_pct,
      });
    }
  };
  pushA("cn_8d", "A股 8天换2", a8);
  pushA("cn_5d", "A股 5天换2", a5);
  pushA("cn_etf", "A股 3w ETF进取", eg);
  pushA("cn_etf", "A股 3w ETF稳健", es);

  for (const p of hk.positions || []) {
    const isHedge = p.role === "INVERSE_HEDGE_ETF";
    const w = Number(p.weight_pct ?? (hk.nav_hkd > 0 ? (p.market_value_hkd / hk.nav_hkd) * 100 : 0));
    allRows.push({
      group: "hk",
      groupLabel: "港股 Core65",
      tag: "HK",
      symbol: p.ticker,
      name: p.name || p.ticker,
      role: isHedge ? "免税反指 -2x" : "Core65 龙头",
      isHedge,
      weight_pct: w,
      abs_weight: Math.abs(w),
      shares: p.shares,
      entry_px: p.entry_px,
      last_px: p.last_px,
      pxDigits: 3,
      chg_pct: p.today_chg_pct,
      mvText: `HK$${fmtNum(p.market_value_hkd, 0)}`,
      pnl: p.unrealized_pnl_hkd,
      pnlText: `${fmtSigned(p.unrealized_pnl_hkd, "HK$", 0)} (${fmtPct(p.unrealized_pct)})`,
      unrealized_pct: p.unrealized_pct,
    });
  }

  for (const p of us.positions || []) {
    const isShort = p.side === "SHORT_HEDGE" || p.shares < 0;
    const w = Number(p.weight_pct ?? (us.nav_usd > 0 ? (p.market_value_usd / us.nav_usd) * 100 : 0));
    allRows.push({
      group: "us",
      groupLabel: "美股 纳指",
      tag: "US",
      symbol: p.ticker,
      name: isShort ? "纳指100空头对冲" : "低波多头龙头",
      role: isShort ? "做空对冲" : "多头",
      isHedge: isShort,
      weight_pct: w,
      abs_weight: Math.abs(w),
      shares: p.shares,
      entry_px: p.entry_px,
      last_px: p.last_px,
      pxDigits: 2,
      chg_pct: p.today_chg_pct,
      mvText: `$${fmtNum(p.market_value_usd, 0)}`,
      pnl: p.unrealized_pnl_usd,
      pnlText: `${fmtSigned(p.unrealized_pnl_usd, "$", 2)} (${fmtPct(p.unrealized_pct)})`,
      unrealized_pct: p.unrealized_pct,
    });
  }

  const filters = [
    ["all", `全部主仓 (${allRows.filter((r) => r.group !== "cn_5d").length})`],
    ["us", `美股 (${us.positions.length})`],
    ["hk", `港股 (${hk.positions.length})`],
    ["cn_8d", `A股 8天换2 (${a8.holdings.length})`],
    ["cn_5d", `A股 5天换2 (${a5.holdings.length})`],
    ["cn_etf", `A股 3w ETF (${eg.holdings.length + es.holdings.length})`],
  ];
  const filterEl = document.getElementById("positionsFilterPills");
  if (filterEl) {
    filterEl.innerHTML = filters
      .map(
        ([k, lbl]) =>
          `<button class="chip ${state.positionsFilter === k ? "active" : ""}" data-pfilter="${k}">${esc(lbl)}</button>`,
      )
      .join("");
  }

  let shown =
    state.positionsFilter === "all"
      ? allRows.filter((r) => r.group !== "cn_5d")
      : allRows.filter((r) => r.group === state.positionsFilter);
  shown = [...shown].sort(
    (a, b) => Number(b[state.positionsSortKey] || 0) - Number(a[state.positionsSortKey] || 0),
  );

  const badgeEl = document.getElementById("positionsCountBadge");
  if (badgeEl) {
    badgeEl.innerHTML = `<span class="sess-pill">当前展示 <strong>${shown.length}</strong> 条实时持仓</span>`;
  }

  const tbody = document.getElementById("unifiedPositionsBody");
  if (tbody) {
    tbody.innerHTML = shown
      .map((r) => {
        const barW = Math.min(100, r.abs_weight * 2.5);
        return `
          <tr>
            <td><span class="flag-chip">${esc(r.tag)}</span> <span style="font-size:12px;color:var(--muted)">${esc(r.groupLabel)}</span></td>
            <td><span class="sym-code">${esc(r.symbol)}</span><span class="sym-name">${esc(r.name)}</span></td>
            <td><span class="role-tag ${r.isHedge ? "hedge" : ""}">${esc(r.role)}</span></td>
            <td class="num">
              <div class="wt-cell">
                <span>${r.weight_pct >= 0 ? "" : "-"}${Math.abs(r.weight_pct).toFixed(2)}%</span>
                <div class="wt-track"><div class="wt-fill ${r.isHedge ? "is-hedge" : ""}" style="width:${barW.toFixed(1)}%"></div></div>
              </div>
            </td>
            <td class="num">${fmtNum(r.shares, 0)}</td>
            <td class="num">${fmtNum(r.entry_px, r.pxDigits)}</td>
            <td class="num ${tickCls(r.symbol)}"><strong>${fmtNum(r.last_px, r.pxDigits)}</strong></td>
            <td class="num ${dirCls(r.chg_pct)} ${tickCls(r.symbol)}">${fmtPct(r.chg_pct)}</td>
            <td class="num">${esc(r.mvText)}</td>
            <td class="num ${dirCls(r.pnl)}">${esc(r.pnlText)}</td>
          </tr>`;
      })
      .join("");
  }
}

function renderAShareTab(data) {
  const accounts = data.ashare.accounts;
  const pillsEl = document.getElementById("ashareAccountPills");
  const keys = [
    ["top20_v3_5d_drop2", "100w Top-20 (5天换2)"],
    ["top20_v3_8d_drop2", "100w Top-20 (8天换2)"],
    ["etf30k_v3_growth", "3w 19-ETF 进取"],
    ["etf30k_v3_safe", "3w 19-ETF 稳健"],
  ];

  pillsEl.innerHTML = keys
    .map(
      ([k, lbl]) =>
        `<button class="chip ${state.activeAShareAccount === k ? "active" : ""}" data-acc="${k}">${esc(lbl)}</button>`,
    )
    .join("");

  const csi = data.ashare.benchmarks.csi300;
  const sse = data.ashare.benchmarks.sse;
  document.getElementById("ashareBenchPills").innerHTML = `
    <span class="sess-pill">沪深300 <strong class="${dirCls(csi?.chg_pct)}">${csi ? fmtPct(csi.chg_pct) : "--"}</strong></span>
    <span class="sess-pill">上证指数 <strong class="${dirCls(sse?.chg_pct)}">${sse ? fmtPct(sse.chg_pct) : "--"}</strong></span>
  `;

  const acc = accounts[state.activeAShareAccount] || accounts.top20_v3_5d_drop2;
  document.getElementById("ashareTableTitle").textContent = `${acc.display_name} · 实时持仓 (${acc.holdings_count}只)`;

  document.getElementById("ashareMiniKpis").innerHTML = `
    <div class="mini-kpi">
      <div class="label">实时总净值</div>
      <div class="value">¥${fmtNum(acc.nav_cny)}</div>
      <div class="sub">现金 ¥${fmtNum(acc.cash_cny, 0)} · 市值 ¥${fmtNum(acc.market_value_cny, 0)}</div>
    </div>
    <div class="mini-kpi">
      <div class="label">今日实时盈亏</div>
      <div class="value ${dirCls(acc.today_pnl_cny)}">${fmtSigned(acc.today_pnl_cny, "¥", 0)}</div>
      <div class="sub ${dirCls(acc.today_return_pct)}">${fmtPct(acc.today_return_pct)} (昨收 ¥${fmtNum(acc.prev_nav_cny, 0)})</div>
    </div>
    <div class="mini-kpi">
      <div class="label">12-15 实盘跟盘以来</div>
      <div class="value ${dirCls(acc.live_watch_pnl_cny)}">${fmtPct(acc.live_watch_return_pct)}</div>
      <div class="sub ${dirCls(acc.live_watch_pnl_cny)}">${fmtSigned(acc.live_watch_pnl_cny, "¥", 0)} · 11-02连续 ${fmtPct(acc.total_return_pct)}</div>
    </div>
    <div class="mini-kpi">
      <div class="label">实盘最大回撤</div>
      <div class="value">${acc.max_drawdown_pct}%</div>
      <div class="sub">实时报价命中 ${acc.live_quote_hits}/${acc.holdings_count} 只</div>
    </div>
  `;

  const sorted = [...acc.holdings].sort(
    (a, b) => Number(b[state.ashareSortKey] || 0) - Number(a[state.ashareSortKey] || 0),
  );

  document.getElementById("ashareHoldingsBody").innerHTML = sorted
    .map(
      (h) => `
      <tr>
        <td>
          <span class="sym-code">${esc(h.symbol)}</span>
          <span class="sym-name">${esc(h.name)}</span>
          ${h.bought_today ? '<span class="role-tag new" style="margin-left:5px">今日新进</span>' : ""}
        </td>
        <td class="num"><strong>${fmtNum(h.weight_pct ?? (acc.nav_cny > 0 ? (h.market_value_cny / acc.nav_cny) * 100 : 0), 2)}%</strong></td>
        <td class="num">${fmtNum(h.quantity, 0)}</td>
        <td class="num">${fmtNum(h.avg_cost, 2)}</td>
        <td class="num ${tickCls(h.symbol)}"><strong>${fmtNum(h.last_px, 2)}</strong></td>
        <td class="num ${dirCls(h.chg_pct)} ${tickCls(h.symbol)}">${fmtPct(h.chg_pct)}</td>
        <td class="num">${fmtNum(h.market_value_cny, 0)}</td>
        <td class="num ${dirCls(h.today_pnl_cny)}">${fmtSigned(h.today_pnl_cny, "", 0)}</td>
        <td class="num ${dirCls(h.unrealized_pnl_cny)}">${fmtSigned(h.unrealized_pnl_cny, "", 0)} (${fmtPct(h.unrealized_pct)})</td>
        <td class="num">${h.held_sessions}d</td>
      </tr>`,
    )
    .join("");
}

function renderHKTab(data) {
  const hk = data.hk;
  document.getElementById("hkMiniKpis").innerHTML = `
    <div class="mini-kpi">
      <div class="label">港股模拟盘实时净值</div>
      <div class="value">HK$${fmtNum(hk.nav_hkd)}</div>
      <div class="sub">现金 HK$${fmtNum(hk.cash_hkd, 0)} · 持仓 HK$${fmtNum(hk.market_value_hkd, 0)}</div>
    </div>
    <div class="mini-kpi">
      <div class="label">实时净盈亏（含首日税费）</div>
      <div class="value ${dirCls(hk.total_pnl_hkd)}">${fmtSigned(hk.total_pnl_hkd, "HK$", 0)}</div>
      <div class="sub ${dirCls(hk.total_return_pct)}">${fmtPct(hk.total_return_pct)} · 实付税费 HK$${fmtNum(hk.total_fees_hkd, 0)}</div>
    </div>
    <div class="mini-kpi">
      <div class="label">7500.HK 对冲护盘贡献</div>
      <div class="value ${dirCls(hk.hedge_pnl_hkd)}">${fmtSigned(hk.hedge_pnl_hkd, "HK$", 0)}</div>
      <div class="sub">8股多头 ${fmtSigned(hk.long_pnl_hkd, "HK$", 0)} · 净Beta ~5%</div>
    </div>
    <div class="mini-kpi">
      <div class="label">vs 恒指 / 恒科 超额</div>
      <div class="value ${dirCls(hk.alpha_vs_hsi_pct)}">${fmtPct(hk.alpha_vs_hsi_pct)}</div>
      <div class="sub">恒指 ${fmtPct(hk.hsi_2800_chg_pct)} · 恒科 ${fmtPct(hk.hstech_3033_chg_pct)}</div>
    </div>
  `;

  document.getElementById("hkHoldingsBody").innerHTML = hk.positions
    .map((p) => {
      const isHedge = p.role === "INVERSE_HEDGE_ETF";
      return `
        <tr>
          <td><span class="sym-code">${esc(p.ticker)}</span><span class="sym-name">${esc(p.name)}</span></td>
          <td><span class="role-tag ${isHedge ? "hedge" : ""}">${isHedge ? "免税反指对冲 -2x" : "Core65 龙头"}</span></td>
          <td class="num"><strong>${fmtNum(p.weight_pct ?? (hk.nav_hkd > 0 ? (p.market_value_hkd / hk.nav_hkd) * 100 : 0), 2)}%</strong></td>
          <td class="num">${fmtNum(p.shares, 0)}</td>
          <td class="num">${fmtNum(p.entry_px, 3)}</td>
          <td class="num ${tickCls(p.ticker)}"><strong>${fmtNum(p.last_px, 3)}</strong></td>
          <td class="num ${dirCls(p.today_chg_pct)} ${tickCls(p.ticker)}">${fmtPct(p.today_chg_pct)}</td>
          <td class="num">${fmtNum(p.market_value_hkd, 0)}</td>
          <td class="num ${dirCls(p.unrealized_pnl_hkd)}">${fmtSigned(p.unrealized_pnl_hkd, "", 0)} (${fmtPct(p.unrealized_pct)})</td>
        </tr>`;
    })
    .join("");
}

function renderUSTab(data) {
  const us = data.us;
  document.getElementById("usMiniKpis").innerHTML = `
    <div class="mini-kpi">
      <div class="label">美股连续模拟盘净值</div>
      <div class="value">$${fmtNum(us.nav_usd)}</div>
      <div class="sub">现金 $${fmtNum(us.cash_usd, 0)} · 市场态 ${esc(us.regime)}</div>
    </div>
    <div class="mini-kpi">
      <div class="label">新引擎 C6_BlendV2 实时盈亏</div>
      <div class="value ${dirCls(us.v2_live_pnl_usd)}">${fmtSigned(us.v2_live_pnl_usd, "$", 2)}</div>
      <div class="sub">连续净盈亏 ${fmtSigned(us.total_pnl_usd, "$", 2)} (含旧ORB -$277)</div>
    </div>
    <div class="mini-kpi">
      <div class="label">QQQ -30 空头对冲腿</div>
      <div class="value ${dirCls(us.hedge_pnl_usd)}">${fmtSigned(us.hedge_pnl_usd, "$", 2)}</div>
      <div class="sub">6只多头 ${fmtSigned(us.long_pnl_usd, "$", 2)} · 净敞口 0%</div>
    </div>
    <div class="mini-kpi">
      <div class="label">基准实时涨跌</div>
      <div class="value ${dirCls(us.qqq_chg_pct)}">QQQ ${fmtPct(us.qqq_chg_pct)}</div>
      <div class="sub">SPY ${fmtPct(us.spy_chg_pct)} · GLD ${fmtPct(us.gld_chg_pct)}</div>
    </div>
  `;

  document.getElementById("usHoldingsBody").innerHTML = us.positions
    .map((p) => {
      const isShort = p.side === "SHORT_HEDGE" || p.shares < 0;
      return `
        <tr>
          <td><span class="sym-code">${esc(p.ticker)}</span></td>
          <td><span class="role-tag ${isShort ? "hedge" : ""}">${isShort ? "做空对冲" : "低波龙头"}</span></td>
          <td class="num"><strong>${fmtNum(p.weight_pct ?? (us.nav_usd > 0 ? (p.market_value_usd / us.nav_usd) * 100 : 0), 2)}%</strong></td>
          <td class="num">${fmtNum(p.shares, 0)}</td>
          <td class="num">${fmtNum(p.entry_px, 2)}</td>
          <td class="num ${tickCls(p.ticker)}"><strong>${fmtNum(p.last_px, 2)}</strong></td>
          <td class="num ${dirCls(p.today_chg_pct)} ${tickCls(p.ticker)}">${fmtPct(p.today_chg_pct)}</td>
          <td class="num">${fmtNum(p.market_value_usd, 0)}</td>
          <td class="num ${dirCls(p.unrealized_pnl_usd)}">${fmtSigned(p.unrealized_pnl_usd, "$", 2)} (${fmtPct(p.unrealized_pct)})</td>
        </tr>`;
    })
    .join("");

  const audit = data.us_7d_1m_audit;
  const rows = [
    {
      label: "现役 1m_vwap_antigap (#1)",
      ret: audit.core_1m_execution["1m_vwap_antigap"].cum_ret_pct,
      type: "win",
    },
    {
      label: "同策略 0930 裸开盘",
      ret: audit.core_1m_execution["0930_open"].cum_ret_pct,
      type: "win",
    },
    {
      label: "HFT3 8组配对统计套利",
      ret: audit.hft_at_2bp.find((x) => x.name.includes("HFT3"))?.cum_ret_pct ?? -1.52,
      type: "lose",
    },
    {
      label: "HFT2 1m 放量突破",
      ret: audit.hft_at_2bp.find((x) => x.name.includes("HFT2"))?.cum_ret_pct ?? -2.02,
      type: "lose",
    },
    {
      label: "QQQ 纳指基准 7日",
      ret: audit.qqq_7d_ret_pct,
      type: "bench",
    },
    {
      label: "HFT1 1m VWAP均值回归",
      ret: audit.hft_at_2bp.find((x) => x.name.includes("HFT1"))?.cum_ret_pct ?? -4.66,
      type: "lose",
    },
    {
      label: "HFT4 5m ORB突破",
      ret: audit.hft_at_2bp.find((x) => x.name.includes("HFT4"))?.cum_ret_pct ?? -7.86,
      type: "lose",
    },
  ];
  const maxAbs = Math.max(...rows.map((r) => Math.abs(r.ret)), 8);

  document.getElementById("usHftBars").innerHTML = rows
    .map((r) => {
      const pctW = Math.max(4, (Math.abs(r.ret) / maxAbs) * 100);
      return `
        <div class="bar-item">
          <div class="bar-label" title="${esc(r.label)}">${esc(r.label)}</div>
          <div class="bar-track"><div class="bar-fill ${r.type}" style="width:${pctW.toFixed(1)}%"></div></div>
          <div class="bar-val ${r.type === "win" ? "is-up" : r.type === "lose" ? "is-down" : ""}">${fmtPct(r.ret, 2)}</div>
        </div>`;
    })
    .join("");
}

function renderOOSTab(data) {
  document.getElementById("oosBenchBody").innerHTML = (data.benchmarks_oos || [])
    .map(
      (b) => `
      <tr>
        <td><strong>${esc(b.market)}</strong></td>
        <td><span class="sym-code">${esc(b.strategy)}</span></td>
        <td style="color:var(--muted)">${esc(b.window)}</td>
        <td class="num is-up"><strong>+${b.oos_return_pct.toFixed(2)}%</strong></td>
        <td class="num">+${b.ann_return_pct.toFixed(2)}%</td>
        <td class="num"><strong>${b.max_dd_pct.toFixed(2)}%</strong></td>
        <td class="num" style="color:#38bdf8"><strong>${b.calmar.toFixed(2)}</strong></td>
        <td class="num">${b.sharpe.toFixed(2)}</td>
        <td style="color:var(--muted)">${esc(b.bench_name)} (${fmtPct(b.bench_return_pct)}) · ${esc(b.friction)}</td>
      </tr>`,
    )
    .join("");

  document.getElementById("scheduleGrid").innerHTML = (data.cloud_schedule || [])
    .map(
      (s) => `
      <div class="sched-item">
        <div><span class="sched-time">${esc(s.bjt)} BJT</span><span class="sched-mkt">${esc(s.market)}</span></div>
        <div class="sched-desc">${esc(s.action)}</div>
      </div>`,
    )
    .join("");
}

function verdictMeta(verdict) {
  switch (verdict) {
    case "RISK_HALT":
      return { cls: "v-halt", short: "触发熔断 / 停机核查" };
    case "PARAM_REVIEW":
      return { cls: "v-warn", short: "触发调参复审" };
    case "UPGRADE_CANDIDATE_READY":
      return { cls: "v-info", short: "现役健康 · 候选待审批" };
    default:
      return { cls: "v-hold", short: "维持现役 · 不改参" };
  }
}

function renderReviewTab(data) {
  const rev = data.daily_review;
  const banner = document.getElementById("reviewOverviewBanner");
  if (!rev || !rev.markets) {
    if (banner) banner.classList.add("hidden");
    return;
  }

  const gMeta = verdictMeta(rev.global_verdict);
  if (banner) {
    banner.className = `review-banner ${gMeta.cls}`;
    banner.innerHTML = `
      <div class="rb-left">
        <span class="verdict-badge ${gMeta.cls}">${esc(rev.global_verdict)}</span>
        <div>
          <div class="rb-title">每日复盘结论（${esc(rev.review_date)} · ${esc(rev.session_label)}）：${esc(rev.global_verdict_label_zh)}</div>
          <div class="rb-sub">
            是否需立即改参：<strong>${rev.parameter_update_required ? "是（已触发门控预警）" : "否（现役策略全线健康，严禁因单日噪音过拟合改参）"}</strong>
            ${(rev.challenger_ready_markets || []).length ? ` · 待审批盲测升级：${esc(rev.challenger_ready_markets.join(", ").toUpperCase())}` : ""}
          </div>
        </div>
      </div>
      <button type="button" class="btn-ghost rb-btn" id="jumpReviewTabBtn">查看六维复盘明细 →</button>
    `;
    const jumpBtn = document.getElementById("jumpReviewTabBtn");
    if (jumpBtn) {
      jumpBtn.addEventListener("click", () => {
        const tabBtn = document.querySelector('.tab[data-tab="review"]');
        if (tabBtn) tabBtn.click();
      });
    }
  }

  const badge = document.getElementById("reviewGlobalBadge");
  if (badge) {
    badge.className = `verdict-badge ${gMeta.cls}`;
    badge.textContent = `${rev.global_verdict} · ${gMeta.short}`;
  }
  const sub = document.getElementById("reviewMetaSub");
  if (sub) {
    sub.textContent = `最新复盘 ${rev.review_date} (${rev.session_label}) · 生成于 ${String(rev.generated_at_shanghai || "").slice(0, 19).replace("T", " ")} BJT · 防过拟合最低样本窗 ${rev.governance_policy?.anti_overfitting_min_sessions ?? 10} 交易日`;
  }

  const kpiEl = document.getElementById("reviewGlobalKpis");
  if (kpiEl) {
    const markets = rev.markets || {};
    const passCount = ["ashare", "hk", "us"].reduce(
      (acc, k) => acc + ((markets[k]?.gates || []).filter((g) => g.status === "PASS").length || 0),
      0,
    );
    const totalGates = ["ashare", "hk", "us"].reduce(
      (acc, k) => acc + ((markets[k]?.gates || []).length || 0),
      0,
    );
    kpiEl.innerHTML = `
      <div class="mini-kpi">
        <div class="label">全局调参决策</div>
        <div class="value">${esc(gMeta.short)}</div>
        <div class="sub">${esc(rev.global_verdict)}</div>
      </div>
      <div class="mini-kpi">
        <div class="label">是否需要修改现役参数</div>
        <div class="value ${rev.parameter_update_required ? "is-down" : "is-up"}">${rev.parameter_update_required ? "需要复审" : "保持不变"}</div>
        <div class="sub">自动盲改参：已禁用（安全锁）</div>
      </div>
      <div class="mini-kpi">
        <div class="label">六维门控通过数</div>
        <div class="value">${passCount} / ${totalGates}</div>
        <div class="sub">覆盖对账 / 回撤 / 超额 / 滑点 / 对冲 / 候选</div>
      </div>
      <div class="mini-kpi">
        <div class="label">待审批 OOS 候选策略</div>
        <div class="value">${(rev.challenger_ready_markets || []).length} 项</div>
        <div class="sub">${(rev.challenger_ready_markets || []).length ? "U100 v2 已过盲测待审批" : "当前均为已验最优"}</div>
      </div>
    `;
  }

  const curSym = { CNY: "¥", HKD: "HK$", USD: "$" };
  const gridEl = document.getElementById("reviewMarketsGrid");
  if (gridEl) {
    gridEl.innerHTML = ["ashare", "hk", "us"]
      .map((k) => {
        const m = rev.markets[k];
        if (!m || m.status === "NO_DATA") return "";
        const vm = verdictMeta(m.verdict);
        const cur = curSym[m.currency] || "";
        const ddRatio = m.oos_max_dd_budget_pct > 0 ? Math.min(100, (m.current_drawdown_pct / m.oos_max_dd_budget_pct) * 100) : 0;
        const gatesHtml = (m.gates || [])
          .map(
            (g) => `
          <div class="gate-row">
            <span class="gate-pill g-${esc(String(g.status || "PASS").toLowerCase())}">${esc(g.status)}</span>
            <div class="gate-text"><strong>${esc(g.label)}：</strong>${esc(g.detail)}</div>
          </div>`,
          )
          .join("");
        const extraUs =
          k === "us"
            ? `<div class="review-us-split">新旧口径拆分：账本总计 ${fmtSigned(m.total_pnl, "$", 2)}（含已下线 ORB ${fmtSigned(m.retired_orb_legacy_pnl_usd, "$", 2)}）· <strong>现役策略净贡献 ${fmtSigned(m.active_strategy_pnl_usd, "$", 2)}</strong></div>`
            : "";
        return `
        <article class="card review-market-card">
          <div class="hero-top">
            <div>
              <div class="rm-title">${esc(m.market_name_zh)} <span class="rm-date">结算日 ${esc(m.session_date)}</span></div>
              <div class="rm-strat">${esc(m.strategy)}</div>
            </div>
            <span class="verdict-badge ${vm.cls}">${esc(m.verdict)}</span>
          </div>
          <div class="rm-stats">
            <div><span class="hm-label">最新净值</span><span class="hm-val">${cur}${fmtNum(m.nav, 2)}</span></div>
            <div><span class="hm-label">当日收益</span><span class="hm-val ${dirCls(m.daily_return_pct)}">${fmtPct(m.daily_return_pct)} (${fmtSigned(m.daily_pnl, cur, 0)})</span></div>
            <div><span class="hm-label">${esc(m.benchmark_name)} 基准</span><span class="hm-val ${dirCls(m.benchmark_daily_return_pct)}">${fmtPct(m.benchmark_daily_return_pct)}</span></div>
            <div><span class="hm-label">实盘样本天数</span><span class="hm-val">${esc(m.completed_sessions)} 天</span></div>
          </div>
          ${extraUs}
          <div class="dd-budget-wrap">
            <div class="dd-budget-head">
              <span>当前回撤 <strong>${fmtNum(m.current_drawdown_pct, 2)}%</strong>（峰值 ${fmtNum(m.max_drawdown_pct, 2)}%）</span>
              <span>OOS 回撤预算 ${fmtNum(m.oos_max_dd_budget_pct, 1)}%</span>
            </div>
            <div class="dd-bar"><div class="dd-fill ${ddRatio >= 75 ? "is-warn" : ""}" style="width:${ddRatio.toFixed(1)}%"></div></div>
          </div>
          <div class="gate-list">${gatesHtml}</div>
          <div class="rm-action"><strong>复盘行动建议：</strong>${esc((m.recommended_actions || []).join("；"))}</div>
        </article>`;
      })
      .join("");
  }

  const chList = document.getElementById("reviewChallengersList");
  if (chList) {
    const allChallengers = ["ashare", "hk", "us"].flatMap((k) =>
      (rev.markets[k]?.challengers || []).map((c) => ({ market: rev.markets[k].market_name_zh, ...c })),
    );
    if (!allChallengers.length) {
      chList.innerHTML = `<div class="audit-note">当前三市场均运行在最新盲测占优引擎上，暂无待审批替换候选。</div>`;
    } else {
      chList.innerHTML = allChallengers
        .map(
          (c) => `
        <div class="challenger-item">
          <div class="ch-head">
            <div>
              <span class="flag-chip">${esc(c.market)}</span>
              <strong>${esc(c.title)}</strong>
            </div>
            <span class="verdict-badge v-info">${esc(c.status)}</span>
          </div>
          <p class="ch-desc">${esc(c.validation_summary)}</p>
          <div class="ch-foot"><strong>建议推进方式：</strong>${esc(c.recommended_rollout)}</div>
        </div>`,
        )
        .join("");
    }
  }
}

function renderAll() {
  if (!state.data) return;
  renderSessions(state.data);
  renderHeroCards(state.data);
  renderPositionsBoard(state.data);
  renderEquityChart(state.data);
  renderT0AndEvents(state.data);
  renderHedgeSummary(state.data);
  renderAShareTab(state.data);
  renderHKTab(state.data);
  renderUSTab(state.data);
  renderReviewTab(state.data);
  renderOOSTab(state.data);
}

function showLoginGate(msg = "") {
  state.authenticated = false;
  if (state.timerId) {
    clearInterval(state.timerId);
    state.timerId = null;
  }
  document.getElementById("dashboardShell").classList.add("hidden");
  document.getElementById("loginGate").classList.remove("hidden");
  const errEl = document.getElementById("loginError");
  if (msg) {
    errEl.textContent = msg;
    errEl.classList.remove("hidden");
  } else {
    errEl.classList.add("hidden");
  }
}

function showDashboardShell() {
  state.authenticated = true;
  document.getElementById("loginGate").classList.add("hidden");
  document.getElementById("dashboardShell").classList.remove("hidden");
}

function computeTickDeltas(json) {
  const nextPrices = {};
  const delta = {};
  let changed = 0;
  const record = (sym, px) => {
    const val = Number(px);
    if (!sym || !Number.isFinite(val)) return;
    nextPrices[sym] = val;
    if (sym in state.prevPrices) {
      const diff = val - state.prevPrices[sym];
      if (Math.abs(diff) > 1e-6) {
        delta[sym] = diff;
        changed += 1;
      }
    }
  };
  for (const acc of Object.values(json.ashare?.accounts || {})) {
    for (const h of acc.holdings || []) record(h.symbol, h.last_px);
  }
  for (const p of json.hk?.positions || []) record(p.ticker, p.last_px);
  for (const p of json.us?.positions || []) record(p.ticker, p.last_px);
  state.prevPrices = nextPrices;
  state.tickDelta = delta;
  state.lastChangedCount = changed;
}

async function fetchLive({ force = false } = {}) {
  if (!state.authenticated) return;
  if (state.inFlight) return;
  if (!force && document.visibilityState === "hidden") return;
  state.inFlight = true;
  const btn = document.getElementById("refreshBtn");
  const errEl = document.getElementById("errorBanner");
  if (btn && force) btn.disabled = true;
  try {
    const qs = `?_t=${Date.now()}${force ? "&force=1" : ""}`;
    const res = await fetch(`/api/live${qs}`, { cache: "no-store", credentials: "same-origin" });
    if (res.status === 401) {
      showLoginGate("会话已过期，请重新登录");
      return;
    }
    const json = await res.json();
    if (!res.ok || !json.ok) {
      throw new Error(json.error || `HTTP ${res.status}`);
    }
    computeTickDeltas(json);
    state.data = json;
    errEl.classList.add("hidden");
    renderAll();
  } catch (err) {
    errEl.textContent = `实时行情拉取暂时波动：${err instanceof Error ? err.message : String(err)}（将在下一周期自动重试）`;
    errEl.classList.remove("hidden");
  } finally {
    state.inFlight = false;
    if (btn) btn.disabled = false;
  }
}

function applyRefreshUI() {
  const validRates = [0, 1000, 2000, 3000, 5000];
  if (!validRates.includes(state.refreshIntervalMs)) state.refreshIntervalMs = 2000;
  document.querySelectorAll("#refreshGroup .rate-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.ms) === state.refreshIntervalMs);
  });
  const dot = document.getElementById("pulseDot");
  if (dot) dot.classList.toggle("paused", state.refreshIntervalMs === 0);
}

function restartTimer() {
  if (state.timerId) {
    clearInterval(state.timerId);
    state.timerId = null;
  }
  applyRefreshUI();
  if (state.refreshIntervalMs > 0 && state.authenticated) {
    state.timerId = setInterval(() => fetchLive(), state.refreshIntervalMs);
  }
}

async function checkInitialAuth() {
  try {
    const res = await fetch("/api/auth", { cache: "no-store", credentials: "same-origin" });
    const json = await res.json();
    if (res.ok && json.authenticated) {
      showDashboardShell();
      await fetchLive();
      restartTimer();
      return;
    }
  } catch {
    // Fall through to login gate
  }
  showLoginGate();
}

function initInteractions() {
  document.getElementById("loginForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const submitBtn = document.getElementById("loginSubmit");
    const errEl = document.getElementById("loginError");
    const username = document.getElementById("loginUser").value.trim();
    const password = document.getElementById("loginPass").value;
    submitBtn.disabled = true;
    errEl.classList.add("hidden");
    try {
      const res = await fetch("/api/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({ username, password }),
      });
      const json = await res.json();
      if (!res.ok || !json.ok) {
        errEl.textContent = json.error || "登录失败，请检查账号密码";
        errEl.classList.remove("hidden");
        return;
      }
      document.getElementById("loginPass").value = "";
      showDashboardShell();
      await fetchLive();
      restartTimer();
    } catch (err) {
      errEl.textContent = `网络错误：${err instanceof Error ? err.message : String(err)}`;
      errEl.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
    }
  });

  document.getElementById("logoutBtn").addEventListener("click", async () => {
    try {
      await fetch("/api/auth", { method: "DELETE", credentials: "same-origin" });
    } catch {
      // Ignore network errors on logout
    }
    showLoginGate();
  });

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      state.activeTab = tab;
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.toggle("active", b.dataset.tab === tab);
        b.setAttribute("aria-selected", String(b.dataset.tab === tab));
      });
      document.querySelectorAll(".panel").forEach((p) => {
        p.classList.toggle("active", p.id === `panel-${tab}`);
      });
    });
  });

  document.getElementById("ashareAccountPills").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-acc]");
    if (!btn) return;
    state.activeAShareAccount = btn.dataset.acc;
    if (state.data) renderAShareTab(state.data);
  });

  document.getElementById("ashareSortBtns").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-sort]");
    if (!btn) return;
    state.ashareSortKey = btn.dataset.sort;
    document.querySelectorAll("#ashareSortBtns .chip").forEach((c) => {
      c.classList.toggle("active", c.dataset.sort === state.ashareSortKey);
    });
    if (state.data) renderAShareTab(state.data);
  });

  document.getElementById("paletteToggle").addEventListener("click", () => {
    state.palette = state.palette === "cn" ? "intl" : "cn";
    localStorage.setItem("qtrade_palette", state.palette);
    applyPalette();
  });

  document.getElementById("refreshGroup").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-ms]");
    if (!btn) return;
    state.refreshIntervalMs = Number(btn.dataset.ms);
    localStorage.setItem("qtrade_refresh_ms_v2", String(state.refreshIntervalMs));
    restartTimer();
    if (state.refreshIntervalMs > 0) fetchLive({ force: true });
  });

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && state.authenticated && state.refreshIntervalMs > 0) {
      fetchLive({ force: true });
    }
  });

  const jumpPos = document.getElementById("jumpPositionsTabBtn");
  if (jumpPos) {
    jumpPos.addEventListener("click", () => {
      const tabBtn = document.querySelector('.tab[data-tab="positions"]');
      if (tabBtn) tabBtn.click();
    });
  }

  document.getElementById("positionsFilterPills").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-pfilter]");
    if (!btn) return;
    state.positionsFilter = btn.dataset.pfilter;
    if (state.data) renderPositionsBoard(state.data);
  });

  document.getElementById("positionsSortBtns").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-psort]");
    if (!btn) return;
    state.positionsSortKey = btn.dataset.psort;
    document.querySelectorAll("#positionsSortBtns .chip").forEach((c) => {
      c.classList.toggle("active", c.dataset.psort === state.positionsSortKey);
    });
    if (state.data) renderPositionsBoard(state.data);
  });

  document.getElementById("refreshBtn").addEventListener("click", () => fetchLive({ force: true }));
}

applyPalette();
applyRefreshUI();
initInteractions();
checkInitialAuth();
