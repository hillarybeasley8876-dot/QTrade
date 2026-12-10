"""Replay the seven settled Top20 days with isolated PAPER ledgers."""
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from operator import itemgetter
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch
from zoneinfo import ZoneInfo

from score import load, pin, runtime

D = Decimal
DAYS = ("2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26",
        "2026-11-27", "2026-11-30", "2026-12-01")
SHANGHAI = ZoneInfo("Asia/Shanghai")
ARMS = ((5, 2), (5, 3), (1, 3), (2, 3))
MIN_HOLD = 5
MAX_HOLD = 20


def digest(body):
    return sha256(body.encode()).hexdigest()


def read_active(account, config):
    db = Path(config["runtime_root"]) / "forward.sqlite"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=10) as conn:
        conn.execute("BEGIN")
        book = json.loads(conn.execute("SELECT payload FROM config WHERE id=1").fetchone()[0])
        records = conn.execute(
            "SELECT day,target_id,input_hash,status,result,input_payload FROM sessions ORDER BY day"
        ).fetchall()
        targets = conn.execute("SELECT id,frozen_at,payload FROM targets ORDER BY execution_at").fetchall()
    signature = {
        "profile_file_sha256": pin(account / "config.json"),
        "sessions_and_targets_sha256": digest(json.dumps([book, records, targets], separators=(",", ":"))),
    }
    assert tuple(rec[0] for rec in records) == DAYS
    bound = {i: (frozen, payload) for i, frozen, payload in targets}
    history = {}
    for day, target_id, market_pin, status, result_body, market_body in records:
        frozen, target_body = bound[target_id]
        assert status == "COMPLETE" and digest(target_body) == target_id and digest(market_body) == market_pin
        result, market, target = map(json.loads, (result_body, market_body, target_body))
        assert result == load(account / "sessions" / (day + ".json"))
        assert target == load(account / "targets" / (day + ".json"))
        assert target["strategy_id"] == config["account_id"] and target["execution_at"] == market["open_at"]
        assert datetime.fromisoformat(frozen) < datetime.fromisoformat(target["execution_at"])
        history[day] = {"result": result, "market": market, "target": target,
                        "frozen_at": frozen, "target_id": target_id, "market_payload_sha256": market_pin}
    return signature, book, history


def observed_session(payload, paper_book):
    numbers = {"raw_open", "raw_close", "price_tick", "lower_limit", "upper_limit"}
    stocks = {
        key: paper_book.ObservedSecurity(**{
            name: D(value) if name in numbers and value is not None else value
            for name, value in row.items()
        })
        for key, row in payload["securities"].items()
    }
    dates = {name: date.fromisoformat(payload[name])
             for name in ("trading_day", "previous_session", "next_session")}
    clocks = {name: datetime.fromisoformat(payload[name])
              for name in ("open_at", "close_at", "observed_at")}
    return paper_book.ObservedSession(
        **dates, **clocks, securities=stocks, calendar_evidence=payload["calendar_evidence"],
        market_evidence=payload["market_evidence"],
    )


def capped_decision(native):
    """Allow replacement buys for empty or projected-to-be-vacated seats."""
    def decide(**kwargs):
        intents, audit = native(**kwargs)
        positive_sells = {row["symbol"] for row in audit["projected_sells"]
                          if not row["capacity_blocked"]}
        slots = MAX_HOLD - len(kwargs["holdings"]) + len(positive_sells)
        assert slots >= 0
        allowed, deferred = [], []
        for intent in intents:
            if intent.side.value == "SELL":
                allowed.append(intent)
            elif slots:
                assert intent.symbol not in kwargs["holdings"]
                allowed.append(intent)
                slots -= 1
            else:
                deferred.append(intent.symbol)
        return allowed, {**audit, "top20_slot_deferred_buys": deferred}

    return decide


def fill_packet(result):
    return [{
        "symbol": fill["symbol"], "side": fill["side"], "quantity": fill["quantity"],
        "price": str(D(fill["price"]).quantize(D("0.01"))),
        "fee": str(D(fill["fee"]).quantize(D("0.01"))),
    } for fill in result["fills"]]


def accounting_check(result, market, book, previous_cash, previous_holdings, ages):
    from qtrade.domain import Side

    cash, holdings, gross, fees = previous_cash, Counter(previous_holdings), D(0), D(0)
    for fill in result["fills"]:
        symbol, shares = fill["symbol"], fill["quantity"]
        sign = 1 if fill["side"] == "BUY" else -1
        price, fee = D(fill["price"]), D(fill["fee"])
        assert price == market.securities[symbol].raw_open and shares % 100 == 0
        assert fee == book.fees.calculate(Side(fill["side"]), price, shares)
        if sign < 0:
            assert ages[symbol] >= MIN_HOLD and holdings[symbol] == shares
        holdings[symbol] += sign * shares
        cash -= sign * price * shares + fee
        gross += price * shares
        fees += fee
    assert {symbol: qty for symbol, qty in holdings.items() if qty} == result["holdings"]
    equity = cash + sum(market.securities[symbol].raw_close * qty
                        for symbol, qty in result["holdings"].items())
    assert D(result["cash"]) == cash and D(result["net_asset_value"]) == equity
    return equity, cash, gross, fees


def replay_arm(work, config, active_book, history, scores, cadence, n_drop):
    from qtrade.domain import RuntimeMode
    from qtrade.execution import FeeSchedule
    from qtrade.research import daily_top20_paper as paper
    from qtrade.research import forward_paper as ledger
    from qtrade.research.topk_forward import TopkPolicy, native_runtime

    key = f"every-{cadence}-drop-{n_drop}"
    baseline = (cadence, n_drop) == (5, 2)
    root = work / "simulations" / key
    root.mkdir(parents=True, exist_ok=False)
    strategy = f"offline-cadence-{cadence}-drop-{n_drop}-20261201"
    fee_config = active_book["fees"]
    fees = FeeSchedule(
        fee_config["version"], D(fee_config["commission_rate"]), D(fee_config["sell_tax_rate"]),
        D(fee_config["minimum_commission"]),
    )
    assert all(D(fee_config[key]) == 0 for key in ("regulatory_rate", "transfer_rate", "exchange_handling_rate"))
    opening_cash = D(active_book["cash"])
    book = ledger.ForwardPaperBook(
        root, strategy_id=strategy, mode=RuntimeMode.PAPER, opening_cash=opening_cash, fees=fees)
    book.recover(actor="authorized-offline-cadence-replay")
    runtime = native_runtime()
    policy = TopkPolicy(MAX_HOLD, n_drop, MIN_HOLD, D(config["policy"]["risk_degree"]))

    rows = []
    cash, nav, peak, drawdown = opening_cash, opening_cash, opening_cash, D(0)
    holdings = {}
    for i, day in enumerate(DAYS):
        original = history[day]
        market = observed_session(original["market"], ledger)
        target = paper.parse_target(original["target"])
        ages = book.holding_counts()
        planned = i % cadence == 0
        young_full_book = len(holdings) == MAX_HOLD and all(age < MIN_HOLD for age in ages.values())
        late_market = market.observed_at.astimezone(SHANGHAI).date() != market.trading_day
        reason = None
        if not planned:
            reason = "OUTSIDE_REBALANCE_SCHEDULE"
        elif young_full_book:
            reason = "FULL_AND_ALL_HOLDINGS_TOO_YOUNG"
        elif late_market:
            reason = "LATE_MARKET_ONLY_MARK"
        if reason:
            scenario_target = ledger.ForwardMarkOnlyTarget(
                strategy_id=strategy, signal_id=digest(key + ":" + day),
                data_version=target.data_version, source_revision=target.source_revision,
                generated_at=target.generated_at, execution_at=target.execution_at,
                weights={}, limitations=target.limitations,
            )
        elif isinstance(target, ledger.ForwardTopkTarget):
            scenario_target = replace(target, strategy_id=strategy, policy=policy)
        else:
            assert day == "2026-12-01" and scores["signal_session"] == market.previous_session.isoformat()
            assert scores["execution_at"] == original["target"]["execution_at"]
            hypothetical = market.open_at - timedelta(minutes=5)
            assert datetime.fromisoformat(scores["source_observed_at"]) < hypothetical
            scenario_target = ledger.ForwardTopkTarget(
                strategy_id=strategy, signal_id=digest(key + ":" + day),
                data_version=scores["source_manifest_sha256"], source_revision=target.source_revision,
                generated_at=hypothetical, execution_at=market.open_at, weights={},
                limitations=target.limitations, scores=tuple((s, D(v)) for s, v in scores["scores"]),
                score_session=market.previous_session, policy=policy, native_runtime=runtime,
            )
        book.freeze(scenario_target, now=scenario_target.generated_at)
        cap = patch.object(ledger, "topk_decision", capped_decision(ledger.topk_decision)) if not baseline else nullcontext()
        with cap:
            result = book.observe(scenario_target, market, now=market.observed_at)
        assert result["status"] in {"PAPER_MARK_ONLY", "PAPER_OBSERVED"}
        close, cash, gross, charged = accounting_check(result, market, book, cash, holdings, ages)
        fills = fill_packet(result)
        holdings = result["holdings"]
        buys = sum(row["side"] == "BUY" for row in fills)
        sells = sum(row["side"] == "SELL" for row in fills)
        assert len(holdings) <= MAX_HOLD and sells <= n_drop
        if reason:
            assert not result["orders"] and not fills
        if i == 0 or baseline:
            by_security = itemgetter("side", "symbol")
            assert sorted(fills, key=by_security) == sorted(fill_packet(original["result"]), key=by_security)
            assert close == D(original["result"]["net_asset_value"])
            assert cash == D(original["result"]["cash"]) and holdings == original["result"]["holdings"]
        peak = max(peak, close)
        drawdown = min(drawdown, close / peak - 1)
        row = {
            "day": day, "original_market_payload_sha256": original["market_payload_sha256"],
            "observed_at": market.observed_at.isoformat(), "open_at": market.open_at.isoformat(),
            "eligible_ages_before_open": sorted(set(ages.values())),
            "holdings_eligible_to_sell": sum(age >= MIN_HOLD for age in ages.values()),
            "rebalance_check": planned, "mark_reason": reason, "market_observed_late": late_market,
            "buy_fills": buys, "sell_fills": sells,
            "rejections": sum(order["status"] == "REJECTED" for order in result["orders"]),
            "fees_cny": str(charged), "net_asset_value_cny": str(close), "day_pnl_cny": str(close - nav),
            "cash_cny": str(cash), "gross_turnover_cny": str(gross), "holdings": holdings, "fills": fills,
            "slot_deferred_buys": result.get("topk_decision", {}).get("top20_slot_deferred_buys", []),
        }
        rows.append(row)
        nav = close
    book.db.close()
    return {
        "id": key, "interval_sessions": cadence, "n_drop": n_drop,
        "first_order_day_after_build": next((row["day"] for row in rows[1:] if row["buy_fills"] or row["sell_fills"]), None),
        "rebalances_after_initial": sum(bool(row["buy_fills"] or row["sell_fills"]) for row in rows[1:]),
        "end_nav_cny": str(nav), "pnl_cny": str(nav - opening_cash), "net_return_pct": str((nav / opening_cash - 1) * 100),
        "max_drawdown_pct": str(drawdown * 100),
        "fees_cny": str(sum(D(row["fees_cny"]) for row in rows)),
        "gross_turnover_cny": str(sum(D(row["gross_turnover_cny"]) for row in rows)),
        "buy_fills": sum(row["buy_fills"] for row in rows),
        "sell_fills": sum(row["sell_fills"] for row in rows),
        "rejections": sum(row["rejections"] for row in rows), "daily": rows,
    }


def run(account, work):
    config = runtime(account)
    assert not work.is_relative_to(account) and work.parent == account.parent.parent
    assert work.name.startswith("p08-top20-cadence-replay-")
    assert config["policy"] == {"topk": 20, "n_drop": 2, "hold_thresh": 5, "risk_degree": "0.8"}
    before, book, history = read_active(account, config)
    assert book["mode"] == "PAPER" and book["cash"] == "1000000"
    ranking_file = work / "rank-20261201.json"
    ranking = load(ranking_file)
    assert ranking["frozen_model_id"] == config["model"]["model_id"]
    assert ranking["source_manifest_sha256"] == history["2026-11-30"]["market"]["market_evidence"]
    assert ranking["active_account_config_sha256"] == before["profile_file_sha256"]
    assert ranking["live_trading_enabled"] is False
    assert pin(work / "features-20261130/scores.parquet") == ranking["score_artifact_sha256"]
    arms = []
    for cadence, n_drop in ARMS:
        arm = replay_arm(work, config, book, history, ranking, cadence, n_drop)
        for row in arm["daily"][:5]:
            base = history[row["day"]]["result"]
            assert D(row["net_asset_value_cny"]) == D(base["net_asset_value"])
            assert row["holdings"] == base["holdings"]
        arms.append(arm)
    source_base = arms[0]
    for arm in arms:
        arm["nav_difference_to_original_cny"] = str(D(arm["end_nav_cny"]) - D(source_base["end_nav_cny"]))
    assert read_active(account, config)[0] == before
    return {
        "schema_version": "qtrade.top20-cadence-replay.v1",
        "completed_at": datetime.now(UTC).isoformat(),
        "state": "OFFLINE_REPLAY_VERIFIED",
        "sessions": list(DAYS), "base_nav_cny": book["cash"], "min_holding_sessions": MIN_HOLD,
        "topk_slots": MAX_HOLD, "risk_degree": config["policy"]["risk_degree"],
        "review_changes_apply_to_isolated_replay_only": True, "live_trading_enabled": False,
        "broker_orders_enabled": False, "frozen_model_id": config["model"]["model_id"],
        "fees": book["fees"], "active_ledger_signature": before,
        "ranking_sha256": pin(ranking_file), "ranking_count": len(ranking["scores"]), "arms": arms,
    }


if __name__ == "__main__":
    active, output = (Path(arg).resolve() for arg in sys.argv[1:])
    outcome = run(active, output)
    with (output / "summary.json").open("x", encoding="utf-8") as report:
        json.dump(outcome, report, indent=2)
        report.write("\n")
    print(json.dumps({
        "state": outcome["state"], "arms": [{k: v for k, v in arm.items() if k != "daily"}
                                            for arm in outcome["arms"]],
    }))
