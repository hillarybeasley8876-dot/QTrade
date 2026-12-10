"""Capture issuer distribution notices and their corresponding CNINFO query records."""

from argparse import ArgumentParser
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen


INDEX = 'https://www.cninfo.com.cn/new/hisAnnouncement/query'
STATIC = 'https://static.cninfo.com.cn/'
NOTICES = {
    'SH601139': ('深圳燃气', '2025-06-11', '2024年年度权益分派实施公告'),
    'SH601065': ('江盐集团', '2025-06-17', '2024年年度权益分派实施公告'),
    'SZ000552': ('甘肃能化', '2025-07-04', '2024年年度权益分派实施公告'),
    'SH601398': ('工商银行', '2025-07-08', 'A股2024年年度分红派息实施公告'),
    'SH601288': ('农业银行', '2025-07-09', '2024年年度A股分红派息实施公告'),
    'SH600820': ('隧道股份', '2025-08-08', '2024年年度权益分派实施公告'),
    'SZ000651': ('格力电器', '2025-08-22', '2024年年度权益分派实施公告'),
}


def fetch(url, form=None):
    headers = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.cninfo.com.cn/'}
    if form:
        headers['Content-Type'] = 'application/x-www-form-urlencoded; charset=UTF-8'
    request = Request(url, data=urlencode(form).encode() if form else None, headers=headers)
    started = datetime.now(timezone.utc)
    with urlopen(request, timeout=25) as response:
        payload = response.read()
        if response.status != 200 or response.geturl() != url:
            raise ValueError(f'Unexpected HTTP provenance for {url}')
    receipt = {
        'request_url': url, 'query_started_at': started.isoformat(),
        'system_observed_at': datetime.now(timezone.utc).isoformat(),
        'transport': 'Python urllib HTTPS with certificate verification',
        'exit_code': 0, 'tls_verification_disabled': False,
        'transport_receipt': ['200', '0', url, str(len(payload))],
        'historical_system_availability_proved': False, 'personal_economic_admission': False,
        'sha256': sha256(payload).hexdigest(), 'bytes': len(payload),
    }
    if form:
        receipt.update(request_method='POST', request_form=form)
    return payload, receipt


def store(root, name, payload, receipt):
    (root / name).write_bytes(payload)
    (root / f'{name}.capture.json').write_text(
        json.dumps({**receipt, 'path': name}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def capture(instrument, output):
    company, published, title = NOTICES[instrument]
    day = date.fromisoformat(published)
    since, until = day - timedelta(days=1), day + timedelta(days=1)
    form = {
        'pageNum': '1', 'pageSize': '30', 'column': 'sse' if instrument.startswith('SH') else 'szse',
        'tabName': 'fulltext', 'searchkey': company, 'seDate': f'{since}~{until}',
    }
    query, query_receipt = fetch(INDEX, form)
    matches = [x for x in json.loads(query).get('announcements', []) or []
               if x['secCode'] == instrument[2:] and title in x['announcementTitle'].replace(' ', '')]
    if len(matches) != 1:
        raise ValueError(f'{instrument} expected one notice, found {[x["announcementTitle"] for x in matches]}')
    match, = matches
    adjunct = match['adjunctUrl']
    identifier = match['announcementId']
    if not re.fullmatch(rf'finalpage/{published}/{identifier}\.PDF', adjunct, flags=re.I):
        raise ValueError(f'{instrument} unexpected adjunct {adjunct}')
    pdf, notice_receipt = fetch(STATIC + adjunct)
    if not (pdf.startswith(b'%PDF-') and b'%%EOF' in pdf[-1024:]):
        raise ValueError(f'{instrument} official notice is not a PDF')
    root = output / instrument
    root.mkdir(parents=True, exist_ok=False)
    store(root, f'{instrument}-query-v1.json', query, query_receipt)
    store(root, f'{instrument}-{identifier}-notice-v1.pdf', pdf, notice_receipt)
    return identifier, STATIC + adjunct


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('instruments', nargs='*', choices=tuple(NOTICES))
    args = parser.parse_args()
    for code in args.instruments or NOTICES:
        print(code, *capture(code, args.output), flush=True)
