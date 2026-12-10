"""Capture two original implementation notices and their CNINFO index responses."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
INDEX = 'https://www.cninfo.com.cn/new/hisAnnouncement/query'
STATIC = 'https://static.cninfo.com.cn/'
SOURCES = (
    ('601018', '宁波港', '1225314167', '2026-05-19', '2026-05-18~2026-05-20'),
    ('600488', '津药药业', '1225413379', '2026-07-08', '2026-07-07~2026-07-09'),
)


def download(url, form=None):
    headers = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.cninfo.com.cn/'}
    if form:
        headers['Content-Type'] = 'application/x-www-form-urlencoded; charset=UTF-8'
    request = Request(url, data=urlencode(form).encode() if form else None, headers=headers)
    started = datetime.now(timezone.utc)
    with urlopen(request, timeout=25) as response:
        payload = response.read()
        status, final_url = response.status, response.geturl()
    ended = datetime.now(timezone.utc)
    if status != 200 or final_url != url:
        raise ValueError(f'Unexpected HTTPS provenance for {url}')
    receipt = {
        'request_url': url, 'request_method': 'POST' if form else 'GET',
        'query_started_at': started.isoformat(), 'system_observed_at': ended.isoformat(),
        'transport': 'Python urllib HTTPS with certificate verification', 'exit_code': 0,
        'tls_verification_disabled': False, 'transport_receipt': [str(status), '0', final_url, str(len(payload))],
        'historical_system_availability_proved': False, 'personal_economic_admission': False,
        'sha256': sha256(payload).hexdigest(), 'bytes': len(payload),
    }
    if form:
        receipt['request_form'] = form
    return payload, receipt


def capture(source):
    code, name, announcement, publication, period = source
    stock = 'SH' + code
    form = {'pageNum': '1', 'pageSize': '30', 'column': 'sse', 'tabName': 'fulltext',
            'searchkey': name, 'seDate': period}
    adjunct = f'finalpage/{publication}/{announcement}.PDF'
    index_bytes, index_receipt = download(INDEX, form)
    matching = [r for r in json.loads(index_bytes).get('announcements', []) or []
                if r['secCode'] == code and r['announcementId'] == announcement]
    if len(matching) != 1 or matching[0]['adjunctUrl'] != adjunct:
        raise ValueError(f'Expected issuer implementation record missing for {stock}')
    pdf_bytes, pdf_receipt = download(STATIC + adjunct)
    if not pdf_bytes.startswith(b'%PDF-'):
        raise ValueError(f'Unexpected notice content for {stock}')
    directory = ROOT / f'{stock}-captures'
    directory.mkdir()
    for file, body, metadata in ((f'{stock}-query-v1.json', index_bytes, index_receipt),
                                 (f'{stock}-{announcement}-notice-v1.pdf', pdf_bytes, pdf_receipt)):
        with (directory / file).open('xb') as stream:
            stream.write(body)
        with (directory / (file + '.capture.json')).open('x', encoding='utf-8') as stream:
            json.dump({**metadata, 'path': file}, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        print(stock, file, metadata['sha256'], metadata['bytes'])


if __name__ == '__main__':
    for item in SOURCES:
        capture(item)
