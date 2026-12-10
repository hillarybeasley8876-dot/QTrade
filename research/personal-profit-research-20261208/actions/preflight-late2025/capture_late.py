"""Capture original CNINFO index bodies and exact implementation PDFs."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'preflight-2026'))
from capture_official import INDEX, STATIC, download


SOURCES = (
    ('SH601952', '苏垦农发', '2025-10-11', '2025年半年度权益分派实施公告'),
    ('SH601018', '宁波港', '2025-10-17', '2025年半年度权益分派实施公告'),
    ('SH600519', '贵州茅台', '2025-12-11', '2025年中期权益分派实施公告'),
    ('SZ000900', '现代投资', '2026-05-21', '2025年年度权益分派实施公告'),
    ('SH603927', '中科软', '2026-05-29', '2025年年度权益分派实施公告'),
)


def capture(spec):
    from datetime import date, timedelta

    symbol, name, published, title = spec
    market = 'sse' if symbol.startswith('SH') else 'szse'
    nominal = date.fromisoformat(published)
    day_range = f'{nominal - timedelta(days=1)}~{nominal + timedelta(days=2)}'
    form = {'pageNum': '1', 'pageSize': '30', 'column': market, 'tabName': 'fulltext',
            'searchkey': name, 'seDate': day_range}
    query, query_receipt = download(INDEX, form)
    rows = [entry for entry in json.loads(query)['announcements'] if entry['secCode'] == symbol[2:]
            and title in entry['announcementTitle'].replace(' ', '')]
    row, = rows
    identity = row['announcementId']
    pdf_path = row['adjunctUrl']
    if not pdf_path.endswith(f'/{identity}.PDF'):
        raise ValueError((symbol, pdf_path))
    pdf, pdf_receipt = download(STATIC + pdf_path)
    if not pdf.startswith(b'%PDF-'):
        raise ValueError((symbol, 'NOT_ORIGINAL_PDF'))
    root = ROOT / f'{symbol}-captures'
    root.mkdir()
    for name, body, receipt in (
        (f'{symbol}-{identity}-query-v1.json', query, query_receipt),
        (f'{symbol}-{identity}-notice-v1.pdf', pdf, pdf_receipt),
    ):
        with (root / name).open('xb') as stream:
            stream.write(body)
        with (root / (name + '.capture.json')).open('x', encoding='utf-8', newline='\n') as stream:
            json.dump({**receipt, 'path': name}, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
    return symbol, identity, pdf_path, row['announcementTitle']


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {spec[0]: executor.submit(capture, spec) for spec in SOURCES}
        failures = []
        for symbol, future in futures.items():
            try:
                print(future.result())
            except Exception as exc:
                exc.add_note(symbol)
                failures.append(exc)
        if failures:
            raise ExceptionGroup('CNINFO capture failed', failures)
