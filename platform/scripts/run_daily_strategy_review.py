"""CLI Runner for Daily Post-Close Review, Parameter Governance, and Vercel Snapshot Sync.

Usage:
  LIVE_TRADING_ENABLED=false PYTHONPATH=platform/src:platform \
    .venv/bin/python platform/scripts/run_daily_strategy_review.py \
    --session-label us_close --sync-vercel-snapshot
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from qtrade.research.daily_strategy_review import SHANGHAI_TZ, run_daily_strategy_review
from qtrade.research.strategy_optimization import assert_simulation_safety


def sync_vercel_snapshot(repo_root: Path, review_report: dict[str, Any]) -> Path:
    """Refresh `deploy/vercel_dashboard/api/_snapshot.mjs` with latest ledgers & daily review."""
    snap_path = repo_root / "deploy/vercel_dashboard/api/_snapshot.mjs"
    if not snap_path.is_file():
        return snap_path

    raw = snap_path.read_text(encoding="utf-8").strip()
    prefix = "export const BASE_SNAPSHOT = "
    if not raw.startswith(prefix):
        raise ValueError(f"Unexpected snapshot format in {snap_path}")
    json_body = raw[len(prefix) :].rstrip(";").strip()
    snap: dict[str, Any] = json.loads(json_body)

    def _read_json(rel: str) -> dict[str, Any]:
        p = repo_root / rel
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    hk_ledger = _read_json("platform/runtime/hk_live/hk_paper_ledger.json")
    us_ledger = _read_json("platform/runtime/us_live/us_paper_ledger.json")
    if hk_ledger:
        snap["hk"] = hk_ledger
    if us_ledger:
        snap["us"] = us_ledger

    # Refresh A-share continuous accounts from state.json if present
    if isinstance(snap.get("ashare"), dict) and isinstance(snap["ashare"].get("accounts"), dict):
        for aid, existing_acc in snap["ashare"]["accounts"].items():
            st = _read_json(f"platform/runtime/opt_backtest/paper_accounts/{aid}/state.json")
            if not st:
                continue
            existing_names = {
                h.get("symbol"): h.get("name")
                for h in (existing_acc.get("holdings") or [])
                if h.get("symbol") and h.get("name")
            }
            holdings = []
            for h in st.get("current_holdings") or []:
                sym = h.get("symbol")
                row = {
                    "symbol": sym,
                    "quantity": int(h.get("quantity", 0)),
                    "avg_cost": round(float(h.get("average_cost", 0.0)), 4),
                    "prev_close": round(float(h.get("close_price", 0.0)), 4),
                    "held_sessions": int(h.get("held_sessions", 0)),
                }
                if sym in existing_names:
                    row["name"] = existing_names[sym]
                holdings.append(row)
            curve_pts = st.get("recent_equity_curve") or st.get("equity_curve") or []
            eq_tail = [
                {
                    "date": pt.get("date") or pt.get("session"),
                    "nav": round(float(pt.get("nav_cny", 0.0)), 2),
                    "bench": round(float(pt.get("benchmark_nav_cny", 0.0)), 2),
                }
                for pt in curve_pts[-15:]
                if pt.get("date") or pt.get("session")
            ]
            existing_acc["prev_nav_cny"] = round(
                float(st.get("nav_cny", existing_acc.get("prev_nav_cny", 0))), 2
            )
            existing_acc["cash_cny"] = round(
                float(st.get("cash_cny", existing_acc.get("cash_cny", 0))), 2
            )
            existing_acc["max_drawdown_pct"] = round(float(st.get("max_drawdown_pct", 0.0)), 2)
            existing_acc["completed_sessions"] = int(st.get("completed_sessions", 0))
            existing_acc["daily_pnl_cny"] = round(float(st.get("daily_pnl_cny", 0.0)), 2)
            existing_acc["daily_return_pct"] = round(float(st.get("daily_return_pct", 0.0)), 2)
            if holdings:
                existing_acc["holdings"] = holdings
            if eq_tail:
                existing_acc["equity_curve"] = eq_tail
            if st.get("last_settled_session"):
                snap["ashare"]["last_settled_session"] = st["last_settled_session"]

    snap["generated_at_shanghai"] = datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%dT%H:%M:%S+08:00")
    snap["daily_review"] = review_report
    snap_json = json.dumps(snap, ensure_ascii=False, separators=(",", ":"))
    snap_path.write_text(
        f"export const BASE_SNAPSHOT = {snap_json};\n",
        encoding="utf-8",
    )
    return snap_path


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(description="QTrade Daily Post-Close Review & Governance CLI")
    parser.add_argument(
        "--session-label",
        default="full_day",
        choices=("asia_close", "us_close", "full_day", "intraday_check"),
        help="Which close checkpoint triggered this review.",
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--sync-vercel-snapshot",
        action="store_true",
        help="Also refresh deploy/vercel_dashboard/api/_snapshot.mjs with the latest daily review.",
    )
    parser.add_argument(
        "--print-markdown", action="store_true", help="Print the full Markdown report."
    )
    args = parser.parse_args()

    root = args.repo_root.resolve()
    out = run_daily_strategy_review(root, session_label=args.session_label, persist=True)
    report = out["report"]

    if args.sync_vercel_snapshot:
        snap_path = sync_vercel_snapshot(root, report)
        print(f"Synced Vercel snapshot: {snap_path}")

    print(
        f"Daily Review [{report['review_date']} {report['session_label']}] "
        f"global_verdict={report['global_verdict']} "
        f"param_update_required={report['parameter_update_required']}"
    )
    for k in ("ashare", "hk", "us"):
        m = report["markets"].get(k) or {}
        if m.get("status") == "NO_DATA":
            continue
        print(
            f"  - {k.upper():6s}: nav={m.get('nav')} day={m.get('daily_return_pct'):+.2f}% "
            f"dd={m.get('current_drawdown_pct'):.2f}%/{m.get('max_drawdown_pct'):.2f}% "
            f"sessions={m.get('completed_sessions')} verdict={m.get('verdict')}"
        )

    if args.print_markdown:
        print("\n" + out["markdown"])


if __name__ == "__main__":
    main()
