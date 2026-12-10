"""Independently recalculate the archived actual Top20 PAPER account first session."""

from argparse import ArgumentParser
from decimal import Decimal as D, ROUND_DOWN, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
import sqlite3


def check(folder):
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    for name, receipt in manifest['files'].items():
        data = (folder / name).read_bytes()
        assert len(data) == receipt['bytes'] and sha256(data).hexdigest() == receipt['sha256'], name
    with sqlite3.connect((folder / 'forward.sqlite').resolve().as_uri() + '?mode=ro&immutable=1',
                         uri=True) as connection:
        assert connection.execute('PRAGMA integrity_check').fetchone() == ('ok',)
        target_id, input_hash, raw_result, raw_market = connection.execute(
            'SELECT target_id,input_hash,result,input_payload FROM sessions').fetchone()
        raw_target, frozen_at = connection.execute('SELECT payload,frozen_at FROM targets WHERE id=?',
                                                   (target_id,)).fetchone()
    assert sha256(raw_market.encode()).hexdigest() == input_hash
    assert sha256(raw_target.encode()).hexdigest() == target_id
    result, market, target = [json.loads(value) for value in (raw_result, raw_market, raw_target)]
    assert result == json.loads((folder / 'settled-session.json').read_bytes())
    assert target == json.loads((folder / 'frozen-target.json').read_bytes())
    config = json.loads((folder / 'account-config.json').read_bytes())
    starting = D(config['opening_cash'])
    holdings = {}
    total_fees, gross_traded, gross_pnl = D(0), D(0), D(0)
    for fill in result['fills']:
        symbol, quantity = fill['symbol'], fill['quantity']
        quote = market['securities'][symbol]
        assert fill['side'] == 'BUY' and quantity % 100 == 0 and quantity > 0
        assert D(fill['price']) == D(quote['raw_open']) and symbol not in holdings
        assert quantity <= quote['previous_session_volume'] // 100
        gross = D(fill['price']) * quantity
        fee = max(D(5), gross * D('.0008')).quantize(D('.01'), rounding=ROUND_HALF_UP)
        assert fee == D(fill['fee'])
        holdings[symbol] = quantity
        gross_traded += gross
        total_fees += fee
        gross_pnl += (D(quote['raw_close']) - D(fill['price'])) * quantity
    cash = starting - gross_traded - total_fees
    nav = starting + gross_pnl - total_fees
    assert holdings == result['holdings'] and D(result['cash']) == cash and D(result['net_asset_value']) == nav
    observation = json.loads((folder / 'benchmark-observation.json').read_bytes())
    etf = next(row for row in observation['observations']['raw']['rows'] if row['date'] == result['session'])
    opening, closing = D(str(etf['open'])), D(str(etf['close']))
    # Frozen original comparison bought whole ETF lots with the account's initial 80% sleeve.
    lots = (starting * D('.8') / ((1 + D('.0008')) * opening * 100)).to_integral_value(rounding=ROUND_DOWN)
    etf_qty = lots * 100
    etf_fee = max(D(5), opening * etf_qty * D('.0008')).quantize(D('.01'), rounding=ROUND_HALF_UP)
    etf_nav = starting + (closing - opening) * etf_qty - etf_fee
    expected = manifest['verification']
    assert D(expected['etf_fees_cny']) == etf_fee and D(expected['etf_nav_cny']) == etf_nav
    assert D(expected['excess_cny']) == nav - etf_nav
    return {
        'session': result['session'], 'fills': len(holdings), 'cash_cny': cash,
        'net_pnl_cny': nav - starting, 'nav_cny': nav, 'fees_cny': total_fees, 'etf_fees_cny': etf_fee,
        'etf_nav_cny': etf_nav, 'fee_net_excess_cny': nav - etf_nav, 'frozen_at': frozen_at,
        'input_sha256': input_hash, 'target_sha256': target_id, 'root': str(folder),
    }


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(check(args.evidence), handle, indent=2, default=str)
        handle.write('\n')
