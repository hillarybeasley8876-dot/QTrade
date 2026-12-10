"""Source-pinned cash distributions for the isolated P1 historical replay."""

from dataclasses import replace
from decimal import Decimal as D, ROUND_HALF_UP
from hashlib import sha256
import json

import four_seat
import run_replay


TERMS = {
    ("2026-06-03", "SH603089"): ("2026-06-02", D("0.10"), "SH603089"),
    ("2026-06-15", "SH603288"): ("2026-06-12", D("0.80"), "SH603288"),
    ("2026-07-17", "SH600026"): ("2026-07-16", D("0.38"), "SH600026-2026-07-17-sina"),
    ("2026-08-11", "SH601117"): ("2026-08-10", D("0.111"), "SH601117"),
    ("2026-08-21", "SH601928"): ("2026-08-20", D("0.40"), "SH601928-2026-08-21"),
    ("2026-09-16", "SH600113"): ("2026-09-15", D("0.03"), "SH600113-2026-09-16"),
    ("2026-10-16", "SH601101"): ("2026-10-15", D("0.11"), "SH601101-2026-10-16"),
    ("2026-10-22", "SH600026"): ("2026-10-21", D("0.28"), "SH600026-2026-10-22"),
    ("2026-10-23", "SH601928"): ("2026-10-22", D("0.10"), "SH601928-2026-10-23"),
}
TAX_RESERVE = D(".20")


def replay_with_dividends(archive):
    evidence = {}
    for (ex, symbol), (_, _, file_name) in TERMS.items():
        body = (archive / f"{file_name}.pdf").read_bytes()
        receipt = json.loads((archive / f"{file_name}.pdf.json").read_bytes())
        if not body.startswith(b"%PDF") or sha256(body).hexdigest() != receipt["sha256"]:
            raise ValueError(f"Issuer notice bytes do not match for {symbol}")
        evidence[ex, symbol] = receipt

    class DividendQuotes(run_replay.HistoricQuotes):
        def security(self, day, previous, symbol, pin):
            quote = super().security(day, previous, symbol, pin)
            terms = TERMS.get((day, symbol))
            if not terms:
                return quote
            record, dividend, _ = terms
            if quote is None or quote.suspended or record != previous:
                raise ValueError(f"Cash distribution lacks valid market data for {symbol}/{day}")
            reference = (D(str(self.row(previous, symbol)["close"])) - dividend).quantize(
                quote.price_tick, rounding=ROUND_HALF_UP)
            if reference != D(str(self.row(day, symbol)["preclose"])):
                raise ValueError(f"Cash distribution disagrees with the raw mark for {symbol}/{day}")
            return replace(quote, corporate_action_clear=True)

    class DividendBook(four_seat.FourSeatBook):
        def _execute(self, target, session, previous):
            broker = four_seat.NativeOrders(self)
            holdings = broker.holdings()
            prior = json.loads(previous[1]) if previous else None
            day = session.trading_day.isoformat()
            credits = []
            for (ex, symbol), (record, dividend, _) in TERMS.items():
                units = holdings.get(symbol, 0)
                if ex == day and units:
                    if prior is None or prior["session"] != record or prior["holdings"].get(symbol) != units:
                        raise ValueError(f"Record-close entitlement is missing for {symbol}/{day}")
                    gross = units * dividend
                    reserve = gross * TAX_RESERVE
                    credits.append({"symbol": symbol, "record": record, "pay": day, "shares": units,
                                    "gross_cny": gross, "tax_reserve_cny": reserve,
                                    "credited_cny": gross - reserve, "notice_sha256": evidence[ex, symbol]["sha256"]})

            result = four_seat.outcome(target, session, broker, prior)
            if not credits or result["net_asset_value"] is None:
                return result

            # The study can verify the payment day, but not the time of the intraday credit.
            # Use the net dividend only after open orders, reserve the maximum tax scenario.
            credit = sum((entry["credited_cny"] for entry in credits), D(0))
            self.bundle.ledger.account.cash += credit
            original_nav = result["net_asset_value"]
            nav = original_nav + credit
            peak = max(D(prior["peak_nav"]), nav)
            drawdown = 1 - nav / peak
            return dict(result, cash=broker.cash(), net_asset_value=nav, peak_nav=peak, drawdown=drawdown,
                        stock_exposure_fraction=result["stock_exposure_fraction"] * original_nav / nav,
                        max_close_weight=result["max_close_weight"] * original_nav / nav,
                        stops_new_risk=target.stops_new_risk or drawdown >= four_seat.STOP_DRAWDOWN,
                        dividend_credits=credits)

    return DividendQuotes, DividendBook
