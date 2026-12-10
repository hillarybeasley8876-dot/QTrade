"""Stage and validate one verified publication and its action terms without a merge."""

from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path

from qtrade.research.personal.observed_sources import MODE, ObservedPublicationEvidence
from scripts.build_personal_p3_actions import copy_exact, pin, read, require, write


ROOT = Path(__file__).resolve().parent
MANIFEST_PIN = 'c4767e47cca3ac98b472f6e675cedda069377244ad68822bfcf6d13e8471732a'
INDEX = 'https://www.cninfo.com.cn/new/hisAnnouncement/query'
ADJUNCT = 'finalpage/2025-01-16/1222342911.PDF'
NOTICE_URL = 'https://static.cninfo.com.cn/'+ADJUNCT
EXCHANGE_URL = 'https://big5.sse.com.cn/site/cht/www.sse.com.cn/disclosure/listedinfo/announcement/c/new/2025-01-16/600900_20250116_BYSS.pdf'
CODE, INSTRUMENT, ANNOUNCEMENT = '600900', 'SH600900', '1222342911'
QUERY, NOTICE = 'SH600900-query-v1.json', 'SH600900-1222342911-notice-v1.pdf'
EXCHANGE = 'SH600900-sse-2025-004.pdf'
CAPTURES = 'SH600900-1222342911-captures-v1.json'
PUBLICATION_ID = 'cninfo-SH600900-1222342911'
EVENT_ID = 'SH600900-2024interim-cash-2025-01-24'


def stage():
    public = ROOT/'addition'
    require(not public.exists(), 'SH600900_NEW_STAGE_REQUIRED')
    pins = read(ROOT/'source-pins.json', MANIFEST_PIN)
    originals = ROOT/'source'/INSTRUMENT
    index = read(originals/QUERY, pins[QUERY]['sha256'])
    matched = [row for row in index['announcements'] if row['secCode'] == CODE and row['announcementId'] == ANNOUNCEMENT]
    require(len(matched) == 1 and matched[0]['adjunctUrl'] == ADJUNCT, 'SH600900_CNINFO_BINDING')
    require(pins[NOTICE] == pins[EXCHANGE] and pin(originals/EXCHANGE) == pins[EXCHANGE],
            'SH600900_SSE_CNINFO_BYTE_MATCH')
    require(pin(originals/f'{EXCHANGE}.capture.json') == pins[f'{EXCHANGE}.capture.json'],
            'SH600900_SSE_CAPTURE_PIN')
    raw = read(ROOT/'source/raw-reference.json', pins['raw-reference.json']['sha256'])
    previous, ex = raw['bars']
    gross = Decimal('0.21')
    shares = 24_468_217_716
    require(previous['date'] == '2025-01-23' and ex['date'] == '2025-01-24'
            and Decimal(str(previous['close'])) - gross == Decimal(str(ex['preclose'])) == Decimal('28.29'),
            'SH600900_RAW_EX_REFERENCE')
    require(shares*gross == Decimal('5138325720.36'), 'SH600900_ISSUER_TOTAL')

    for name in (QUERY, NOTICE):
        copy_exact(originals/name, public/name, pins[name])
    write(public/CAPTURES, [read(originals/f'{name}.capture.json', pins[f'{name}.capture.json']['sha256'])
                           for name in (QUERY, NOTICE)])
    write(public/'publication-evidence.json', {
        'schema_version': 'qtrade.personal-observed-publication.v2', 'purpose': MODE,
        'files': {name: pin(public/name) for name in (QUERY, NOTICE, CAPTURES)},
        'entries': [{'publication_id': PUBLICATION_ID, 'method': 'CNINFO_OFFICIAL_QUERY_RETROSPECTIVE_ATTRIBUTION',
                     'stock_code': CODE, 'announcement_id': ANNOUNCEMENT, 'index_source': QUERY,
                     'notice_source': NOTICE, 'capture_receipt': CAPTURES, 'index_url': INDEX,
                     'notice_url': NOTICE_URL}],
    })
    publication_sha = pin(public/'publication-evidence.json')['sha256']
    evidence = ObservedPublicationEvidence(public, publication_sha).entries[PUBLICATION_ID]
    require(evidence.publication_by_date == '2025-01-16', 'SH600900_PUBLICATION_DATE')
    tax_rate = Decimal('0.20')
    tax = gross*tax_rate
    event = {
        'event_id': EVENT_ID, 'instrument': INSTRUMENT, 'action_type': 'CASH_DIVIDEND',
        'record_session': '2025-01-23', 'ex_session': '2025-01-24', 'credit_session': '2025-01-24',
        'tradable_session': None, 'share_multiplier_numerator': None, 'share_multiplier_denominator': None,
        'gross_cash_per_raw_share': str(gross), 'tax_per_raw_share_scenario': str(tax),
        'first_public_at': None, 'vendor_published_at': None, 'system_observed_at': evidence.notice_observed_at,
        'source': NOTICE, 'publication_id': PUBLICATION_ID,
    }
    reference = {
        'reference_id': EVENT_ID+'-reference', 'event_ids': [EVENT_ID], 'source': NOTICE,
        'basis': 'SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE',
        'participating_raw_shares': shares, 'total_issued_raw_shares': shares,
        'cash_per_total_issued_share': str(gross), 'share_multiplier': '1.000',
        'coefficient_rounding': 'HALF_UP_DECIMAL_PLACES', 'coefficient_decimal_places': 5,
        'reference_price_rounding': 'HALF_UP_FEN',
    }
    write(public/'terms.json', {'events': [event], 'references': [reference], 'distributions': []})
    write(public/'source-terms.json', {
        'schema_version': 'qtrade.personal-p3-corporate-action-extraction.v1', 'purpose': MODE,
        'publication_evidence_sha256': publication_sha,
        'sources': [{'title': matched[0]['announcementTitle'], 'announcement_number': '2025-004',
                     'signed_date': '2025-01-15', 'instrument': INSTRUMENT, 'publication': asdict(evidence),
                     'exchange_notice_url': EXCHANGE_URL, 'downloaded_exchange_pdf_pin': pins[EXCHANGE],
                     'exchange_bytes_match_cninfo': True, 'total_cash_cny_as_issuer': str(shares*gross),
                     'raw_reference_receipt_pin': pins['raw-reference.json'],
                     'numeric_reference_matches_vendor_preclose': '28.29',
                     'original_vendor_file_sha256': raw['pin']['sha256'], 'pages_reviewed': [1, 2, 3, 4],
                     'ordinary_personal_shareholder_initial_tax_withholding': 'NONE',
                     'research_tax_rate_at_credit': str(tax_rate), 'historical_pit_certified': False}],
    })
    receipt = {'publication_sha256': publication_sha, 'terms_sha256': pin(public/'terms.json')['sha256'],
               'source_terms_sha256': pin(public/'source-terms.json')['sha256'], 'native_merge_performed': False}
    write(ROOT/'stage-receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    stage()
