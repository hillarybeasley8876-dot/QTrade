"""Read the original PAPER books after settlement and independently reconcile both."""

import argparse
import base64
from datetime import datetime, timezone
from decimal import Decimal as D, ROUND_HALF_UP
import json
from pathlib import Path
import shlex
import subprocess
from urllib.request import urlopen

from collect_tencent_quotes import sha256, write_json
from verify_frozen_inputs import check, market_inputs


DAY = "2026-11-30"
PREVIOUS = "2026-11-27"
CENT = D(".01")
TOLERANCE = D(".000001")


READ_NATIVE = r'''
from contextlib import closing
import hashlib, json, sqlite3, sys
from pathlib import Path

top_root, p4_root, previous, day, shared_manifest_pin = json.load(sys.stdin)
def sha(data): return hashlib.sha256(data).hexdigest()
def read_db(path, immutable=False):
 db = sqlite3.connect(path.as_uri()+'?mode=ro'+('&immutable=1' if immutable else ''),uri=True,timeout=8)
 db.execute('PRAGMA query_only=ON'); db.execute('BEGIN')
 return db
def sql_session(db, session):
 target, input_hash, state, raw, result = db.execute(
  'SELECT target_id,input_hash,status,input_payload,result FROM sessions WHERE day=?',(session,)).fetchone()
 assert state == 'COMPLETE' and sha(raw.encode()) == input_hash
 return {'target':target,'input_sha256':input_hash,'market':json.loads(raw),'result':json.loads(result)}
def p4_doc(db, kind, key):
 row=db.execute('SELECT body,sha256 FROM documents WHERE kind=? AND key=?',(kind,key)).fetchone()
 if row is None: return None
 body,pin=row; value=json.loads(body)
 assert sha(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()) == pin
 return value
def p4_native(root, settlement):
 path = (root / settlement['native_output_relative']).resolve(strict=True)
 assert path.is_relative_to(root / 'native')
 result={}
 for name,pin in settlement['native_file_pins'].items():
  assert Path(name).name == name
  raw=(path/name).read_bytes()
  assert sha(raw)==pin
  result[name]=json.loads(raw)
 return result

top_root,p4_root=Path(top_root),Path(p4_root)
top_snapshot=top_root/'ledger-snapshots'/day/'forward.sqlite'
report={'top20':None,'p4':None}
if top_snapshot.is_file():
 with closing(read_db(top_snapshot,True)) as db:
  today, old = sql_session(db,day), sql_session(db,previous)
  payload, frozen = db.execute('SELECT payload,frozen_at FROM targets WHERE id=?',(today['target'],)).fetchone()
  assert sha(payload.encode()) == today['target'] and db.total_changes == 0
  assert json.loads(payload)==json.loads((top_root/'targets'/f'{day}.json').read_bytes())
  report['top20']={'today':today,'previous':old,'frozen_at':frozen}
with closing(read_db(p4_root/'account.sqlite3')) as db:
 today=p4_doc(db,'settlement',day)
 if today is not None:
  old=p4_doc(db,'settlement',previous)
  intent=p4_doc(db,'intent',day)
  (raw_state,) = db.execute("SELECT body FROM state WHERE key='account'").fetchone()
  state=json.loads(raw_state)
  assert not state.get('active_intent_revisions',{}).get(day)
  config=p4_doc(db,'config',state.get('active_config_key','account'))
  report['p4']={'today':today,'previous':old,'intent_id':intent['intent_id'],'frozen_at':intent['frozen_at'],
   'fee_bands':config['execution_contract']['fees']['bands'],'policy_slippage':intent['policy']['slippage_bps_per_side']}
 assert db.total_changes == 0
if report['p4'] is not None:
 report['p4']['current_native']=p4_native(p4_root,today)
 report['p4']['prior_native']=p4_native(p4_root,old)
 candidates=[]
 for path in (p4_root.parent/'daily'/'snapshots'/day).glob('*/manifest.json'):
  raw=path.read_bytes(); manifest=json.loads(raw)
  if manifest['parent_source_manifest_sha256']==shared_manifest_pin and manifest['observed_at']==today['market_observed_at']:
   assert manifest['sessions'][-1]==day and manifest['live_trading_enabled'] is False
   candidates.append(sha(raw))
 assert len(set(candidates))==1
 report['p4']['derived_manifest_sha256']=candidates[0]
 report['p4']['source_manifest_sha256']=shared_manifest_pin
print(json.dumps(report,allow_nan=False))
'''


def currency(value):
    return D(str(value))


def rounded(value):
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def near(left, right, label):
    check(abs(currency(left) - currency(right)) <= TOLERANCE, label)


def remote_read(args):
    encoded = base64.b64encode(READ_NATIVE.encode()).decode()
    python = f"import base64; exec(base64.b64decode('{encoded}'))"
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=7",
               "-p", str(args.port), args.host, shlex.join(["python3", "-B", "-c", python])]
    params = json.dumps([args.top_root, args.p4_root, PREVIOUS, DAY, args.manifest]).encode()
    response = subprocess.run(command, input=params, capture_output=True, timeout=40)
    check(response.returncode == 0,
          f"Native readback exited {response.returncode}: " + response.stderr.decode("utf-8", errors="replace"))
    return response.stdout, json.loads(response.stdout)


def update_position(holdings, symbol, quantity, buying):
    after = holdings.get(symbol, 0) + (quantity if buying else -quantity)
    check(after >= 0, "negative reconstructed holding: " + symbol)
    if after:
        holdings[symbol] = after
    else:
        holdings.pop(symbol, None)


def top20_fee(value, selling):
    return rounded(max(value * D(".0008"), D(5))) + (rounded(value * D(".0005")) if selling else D(0))


def verify_top20(book, quotes, frozen, profitability, etf):
    today, previous = book["today"], book["previous"]
    day, old = today["result"], previous["result"]
    market = today["market"]
    check(day["mode"] == "PAPER" and day["LIVE_TRADING_ENABLED"] is False and
          profitability["live_trading_enabled"] is False and profitability["broker_orders_enabled"] is False,
          "Top20 safety mode mismatch")
    check(DAY == day["session"] == market["trading_day"] == profitability["last_session"], "Top20 settlement day mismatch")
    check(today["target"] == day["target_id"] == frozen["top20_target_id"], "Top20 frozen identity changed")
    check(market["market_evidence"] == day["market_evidence"], "Top20 market pin mismatch")
    check(day["order_intents"] == frozen["expected_native_intents"], "Top20 original selection and book intents differ")
    check(datetime.fromisoformat(book["frozen_at"]) < datetime.fromisoformat(DAY + "T09:30:00+08:00") <=
          datetime.fromisoformat(day["observed_at"]), "Top20 freeze/observation clock mismatch")
    holdings = dict(old["holdings"])
    cash, total_fee = currency(old["cash"]), D(0)
    sections = []
    order_by_id = {order["order_id"]: order for order in day["orders"]}
    for fill in day["fills"]:
        symbol, quantity, direction = fill["symbol"], fill["quantity"], fill["side"]
        quote = quotes[symbol]
        order = order_by_id[fill["internal_order_id"]]
        price = currency(fill["price"])
        check(direction in ("SELL", "BUY") and order["symbol"] == symbol and order["side"] == direction and
              0 < quantity <= order["quantity"] and quantity % 100 == 0, "Top20 fill/order mismatch")
        check(price == currency(quote["open"]) == currency(market["securities"][symbol]["raw_open"]), "Top20 fill price mismatch")
        buying, gross = direction == "BUY", price * quantity
        fee = top20_fee(gross, not buying)
        check(fee == currency(fill["fee"]), "Top20 fill fee mismatch")
        cash += (-gross if buying else gross) - fee
        total_fee += fee
        update_position(holdings, symbol, quantity, buying)
        sections.append({"symbol": symbol, "side": direction, "quantity": quantity, "price_cny": str(price), "fee_cny": str(fee)})
    check(holdings == day["holdings"] and cash == currency(day["cash"]), "Top20 cash or shares mismatch")
    for symbol in holdings:
        check(currency(market["securities"][symbol]["raw_close"]) == currency(quotes[symbol]["close"]), "Top20 raw mark mismatch")
    nav = cash + sum(currency(quotes[symbol]["close"]) * amount for symbol, amount in holdings.items())
    pnl = nav - currency(old["net_asset_value"])
    last = next(row for row in profitability["daily"] if row["session"] == DAY)
    rejected = sum(order["status"] == "REJECTED" for order in day["orders"])
    check(last["state"] == "RECONCILED" and last["execution"]["rejected_order_count"] == rejected and
          last["execution"]["fill_count"] == len(sections), "Top20 website fill reconciliation mismatch")
    check(nav == currency(day["net_asset_value"]) == currency(last["closing_nav_cny"]) and
          pnl == currency(last["net_pnl_cny"]) and total_fee == currency(last["fees_cny"]), "Top20 website PnL reconciliation mismatch")
    series = profitability["net_etf_benchmark"]["series"]
    opening = next(row for row in series if row["session"] == PREVIOUS)
    closing = next(row for row in series if row["session"] == DAY)
    check(closing["state"] == "OBSERVED_NET_BENCHMARK" and opening["quantity"] == closing["quantity"] and
          currency(closing["fees_cny"]) == 0 and currency(closing["raw_close_cny"]) == currency(etf["close"]), "ETF cur/prev benchmark mismatch")
    etf_pnl = closing["quantity"] * (currency(etf["close"]) - currency(etf["preclose"]))
    etf_nav = currency(opening["nav_cny"]) + etf_pnl
    check(etf_pnl == currency(closing["net_pnl_cny"]) and etf_nav == currency(closing["nav_cny"]), "Fee-adjusted ETF NAV mismatch")
    return {"observed_at": day["observed_at"], "fills": sections, "orders": len(day["orders"]), "rejected_orders": rejected,
            "cash_cny": str(cash), "nav_cny": str(nav), "day_pnl_cny": str(pnl), "fees_cny": str(total_fee),
            "cumulative_net_pnl_cny": str(nav - currency(profitability["initial_cash_cny"])), "holdings": holdings,
            "source_manifest_sha256": day["market_evidence"], "market_input_sha256": today["input_sha256"],
            "etf_day_pnl_cny": str(etf_pnl), "etf_nav_cny": str(etf_nav), "etf_excess_cny": str(nav - etf_nav)}


def p4_fees(value, band, buying):
    result = {
        "commission": rounded(max(value * currency(band["commission_rate"]), currency(band["minimum_commission_cny"]))),
        "regulatory": rounded(value * currency(band["additional_regulatory_rate"])),
        "transfer": rounded(value * currency(band["transfer_rate"])),
        "stamp": D(0) if buying else rounded(value * currency(band["sell_stamp_rate"])),
    }
    result["total"] = sum(result.values(), D(0))
    return result


def verify_p4(book, quotes, frozen, public):
    check(book["intent_id"] == frozen["p4_intent_id"], "Personal P4 frozen intent changed")
    today, old = book["current_native"], book["prior_native"]
    current = today["accounting.json"]["daily"][-1]
    previous = old["accounting.json"]["daily"][-1]
    closing = today["positions.json"]["positions"][-1]
    prior = old["positions.json"]["positions"][-1]
    status, profitability = public["status"], public["profitability"]
    check(DAY == current["session"] == closing["session"] == status["last_session"] and
          PREVIOUS == previous["session"] == prior["session"], "P4 settlement day mismatch")
    check(status["live_trading_enabled"] is False and status["broker_orders_enabled"] is False and
          today["summary.json"]["live_trading_enabled"] is False and today["summary.json"]["account_or_live_authority"] is False,
          "P4 safety mode mismatch")
    baked = datetime.fromisoformat(book["today"]["market_observed_at"])
    check(datetime.fromisoformat(book["frozen_at"]) < datetime.fromisoformat(DAY + "T09:30:00+08:00") < baked <=
          datetime.fromisoformat(book["today"]["ledger_calculated_at"]), "P4 freeze/observation clock mismatch")
    band, = [band for band in book["fee_bands"] if band["effective_from"] <= DAY <= band["effective_until"]]
    slippage = currency(book["policy_slippage"]) / 10000
    cash, total_fee = currency(previous["cash"]), D(0)
    holdings = dict(prior["holdings"])
    check(holdings == frozen["p4_previous_holdings"], "P4 prior shares changed")
    sections = []
    orders = [order for order in today["execution-orders.json"]["orders"] if order["session"] == DAY]
    for order in orders:
        if not currency(order.get("deal_amount") or 0):
            continue
        symbol, buying, quantity = order["instrument"], order["direction"] == 1, order["raw_shares"]
        opening = currency(quotes[symbol]["open"])
        price = opening * (1 + slippage if buying else 1 - slippage)
        near(opening, order["raw_reference_open"], "P4 raw open mismatch")
        near(price, order["price"], "P4 simulated opening price mismatch")
        check(quantity > 0 and quantity % 100 == 0, "P4 order round-lot mismatch")
        gross = quantity * price
        fees = p4_fees(gross, band, buying)
        check(fees == {key: currency(value) for key, value in order["fee_components"].items()} and
              fees["total"] == currency(order["fee"]), "P4 fee components mismatch")
        cash += (-gross if buying else gross) - fees["total"]
        total_fee += fees["total"]
        near(cash, order["cash_after"], "P4 order cash mismatch")
        update_position(holdings, symbol, quantity, buying)
        sections.append({"symbol": symbol, "side": "BUY" if buying else "SELL", "quantity": quantity,
                         "price_cny": str(price), "fee_cny": str(fees["total"])})
    check(not current["bonus_share_credits"] and currency(current["cash_credit_cny"]) == 0 and
          currency(current["settlement_cash_credit_cny"]) == 0, "P4 unexpected same-session corporate credit")
    check(holdings == closing["holdings"], "P4 closing shares mismatch")
    stock_value = sum(currency(quotes[symbol]["close"]) * quantity for symbol, quantity in holdings.items())
    for symbol in holdings:
        near(quotes[symbol]["close"], closing["close_prices"][symbol], "P4 closing raw mark mismatch")
    nav = cash + stock_value + sum(currency(current[key]) for key in (
        "dividend_receivable_cny", "settlement_receivable_cny", "bonus_receivable_value_cny"))
    pnl = nav - currency(previous["nav"])
    near(cash, current["cash"], "P4 closing cash mismatch")
    near(stock_value, current["stock_value"], "P4 closing stock value mismatch")
    near(nav, current["nav"], "P4 native NAV mismatch")
    near(nav, profitability["latest_nav_cny"], "P4 website NAV mismatch")
    cumulative_pnl = nav - currency(today["summary.json"]["initial_cash"])
    near(cumulative_pnl, profitability["net_pnl_cny"], "P4 website cumulative PnL mismatch")
    public_day_pnl = profitability["today_pnl_cny"]
    if public_day_pnl is not None:
        near(pnl, public_day_pnl, "P4 website daily PnL mismatch")
    near(total_fee, current["fees"], "P4 daily costs mismatch")
    return {"observed_at": baked.isoformat(), "fills": sections, "orders": len(orders),
            "non_filling_orders": len(orders) - len(sections), "cash_cny": str(cash), "nav_cny": str(nav),
            "day_pnl_cny": str(pnl), "fees_cny": str(total_fee), "holdings": holdings,
            "cumulative_net_pnl_cny": str(cumulative_pnl), "public_day_pnl_present": public_day_pnl is not None,
            "source_manifest_sha256": book["source_manifest_sha256"], "derived_manifest_sha256": book["derived_manifest_sha256"],
            "checkpoint_id": book["today"]["checkpoint_id"], "native_file_pins": book["today"]["native_file_pins"]}


def read_http(base, route):
    with urlopen(base + route, timeout=20) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--top-root", required=True)
    parser.add_argument("--p4-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--account", choices=("both", "top20", "p4"), default="both")
    args = parser.parse_args()
    body, records = remote_read(args)
    selected = ("top20", "p4") if args.account == "both" else (args.account,)
    missing = [key for key in selected if records[key] is None]
    if missing:
        print(json.dumps({"state": "WAITING_FOR_NATIVE_PAPER_SETTLEMENT", "accounts": missing}))
        return
    frozen, quotes = market_inputs(args.evidence)
    native_selection = json.loads((args.evidence / "frozen/market-coverage-verification.json").read_bytes())
    check(native_selection["top20_target_id"] == frozen["top20_target_id"], "Top20 replay target mismatch")
    frozen["expected_native_intents"] = native_selection["top20_read_only_native"]["intents"]
    dashboard = {}
    if "top20" in selected:
        dashboard["top20"] = read_http("http://localhost:18141", "/dashboards/top20/api/profitability")
    if "p4" in selected:
        dashboard["p4"] = read_http("http://localhost:18141", "/dashboards/api/personal")["accounts"]["p4"]
    stale = [key for key, value in dashboard.items() if value.get("status", value)["last_session"] != DAY]
    if stale:
        print(json.dumps({"state": "WAITING_FOR_WEBSITE_SETTLEMENT_READBACK", "accounts": stale}))
        return
    verified = {}
    if "top20" in selected:
        etf = json.loads((args.evidence / "etf/etf-candidate.json").read_bytes())
        top20 = verify_top20(records["top20"], quotes, frozen, dashboard["top20"], etf)
        check(top20["source_manifest_sha256"] == args.manifest, "Top20 used another shared close manifest")
        verified["top20"] = top20
    if "p4" in selected:
        verified["p4"] = verify_p4(records["p4"], quotes, frozen, dashboard["p4"])
    if len(verified) == 2:
        check(datetime.fromisoformat(verified["top20"]["observed_at"]) == datetime.fromisoformat(verified["p4"]["observed_at"]),
              "The two books have different source observation times")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "native-settlement-readback.json").open("xb") as stream:
        stream.write(body)
    for key, value in dashboard.items():
        write_json(args.output / f"{key}-dashboard-account.json", value)
    report = {"state": "PAPER_BOOKS_INDEPENDENTLY_RECONCILED", "session": DAY,
              "verified_at": datetime.now(timezone.utc).isoformat(), "native_readback_sha256": sha256(body),
              **verified}
    write_json(args.output / "summary.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
