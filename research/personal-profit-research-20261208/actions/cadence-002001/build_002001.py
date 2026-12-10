"""Extend the actual frozen 59-event research archive with the verified SZ002001 event."""

from argparse import ArgumentParser
from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path

from qtrade.research.personal.corporate_actions import ActionEvidence
from qtrade.research.personal.observed_sources import MODE, ObservedPublicationEvidence
from scripts.build_personal_p3_actions import build, copy_exact, pin, read, require, write


ROOT = Path(__file__).resolve().parent
INDEX = 'https://www.cninfo.com.cn/new/hisAnnouncement/query'
ADJUNCT = 'finalpage/2025-01-15/1222332765.PDF'
NOTICE_URL = 'https://static.cninfo.com.cn/' + ADJUNCT
EXCHANGE_URL = 'https://disc.static.szse.cn/disc/disk03/finalpage/2025-01-15/cb04d989-134c-41a2-9972-37be1fdc4a85.PDF'
CODE, NAME = '002001', 'SZ002001'
ANNOUNCEMENT = '1222332765'
QUERY, NOTICE = 'SZ002001-query-v1.json', 'SZ002001-1222332765-notice-v1.pdf'
EXCHANGE = 'SZ002001-szse-2025-002.pdf'
CAPTURES = 'SZ002001-1222332765-captures-v1.json'
PUB_ID = f'cninfo-{NAME}-{ANNOUNCEMENT}'
EVENT_ID = 'SZ002001-special-cash-2025-01-22'
PARENT_SHA = '2f809c4a6aa6c2584f0f133eef67263defd5e97c164d917b8cad3c118264791e'
CALENDAR_SHA = 'b1f5a2e91626657a6e88589c577b3dfbe28402140ccadb8dc6df088a3d0fa2fe'
SOURCE_SHA = '5a1ab96122e51d1834532c149b73baf027f2202fd70041a63b4b984e93528afc'


def stage(public, source):
    pins = read(ROOT/'source-pins.json', SOURCE_SHA)
    issuer_files = source/NAME
    query = read(issuer_files/QUERY, pins[QUERY]['sha256'])
    match = [row for row in query['announcements'] if row['secCode'] == CODE and row['announcementId'] == ANNOUNCEMENT]
    require(len(match) == 1 and match[0]['adjunctUrl'] == ADJUNCT, 'SZ002001_CNINFO_QUERY_BINDING')
    for filename in (QUERY, NOTICE, EXCHANGE):
        copy_exact(issuer_files/filename, public/filename, pins[filename])
    require(pins[NOTICE] == pins[EXCHANGE], 'SZ002001_EXCHANGE_PDF_IDENTICAL')
    receipts = [read(issuer_files/f'{name}.capture.json', pins[f'{name}.capture.json']['sha256'])
                for name in (QUERY, NOTICE, EXCHANGE)]
    write(public/CAPTURES, receipts[:2])
    copy_exact(issuer_files/f'{EXCHANGE}.capture.json', public/f'{EXCHANGE}.capture.json',
               pins[f'{EXCHANGE}.capture.json'])
    copy_exact(source/'raw-reference.json', public/'raw-reference.json', pins['raw-reference.json'])
    raw = read(public/'raw-reference.json', pins['raw-reference.json']['sha256'])
    require(raw['matches_frozen_vendor_preclose'] and raw['computed_ex_reference_cny'] == '21.86',
            'SZ002001_ORIGINAL_VENDOR_EX_REFERENCE')
    write(public/'publication-evidence.json', {
        'schema_version': 'qtrade.personal-observed-publication.v2', 'purpose': MODE,
        'files': {name: pin(public/name) for name in (QUERY, NOTICE, CAPTURES)},
        'entries': [{'publication_id': PUB_ID, 'method': 'CNINFO_OFFICIAL_QUERY_RETROSPECTIVE_ATTRIBUTION',
                     'stock_code': CODE, 'announcement_id': ANNOUNCEMENT, 'index_source': QUERY,
                     'notice_source': NOTICE, 'capture_receipt': CAPTURES, 'index_url': INDEX,
                     'notice_url': NOTICE_URL}],
    })
    publication_sha = pin(public/'publication-evidence.json')['sha256']
    reading = ObservedPublicationEvidence(public, publication_sha).entries[PUB_ID]
    require(reading.publication_by_date == '2025-01-15', 'SZ002001_OFFICIAL_PUBLICATION_DATE')
    per_share, shares, research_tax_rate = Decimal('0.20'), 3_073_421_680, Decimal('0.20')
    tax = per_share * research_tax_rate
    event = {
        'event_id': EVENT_ID, 'instrument': NAME, 'action_type': 'CASH_DIVIDEND',
        'record_session': '2025-01-21', 'ex_session': '2025-01-22', 'credit_session': '2025-01-22',
        'tradable_session': None, 'share_multiplier_numerator': None, 'share_multiplier_denominator': None,
        'gross_cash_per_raw_share': str(per_share), 'tax_per_raw_share_scenario': str(tax),
        'first_public_at': None, 'vendor_published_at': None, 'system_observed_at': reading.notice_observed_at,
        'source': NOTICE, 'publication_id': PUB_ID,
    }
    reference = {
        'reference_id': EVENT_ID+'-reference', 'event_ids': [EVENT_ID], 'source': NOTICE,
        'basis': 'SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE',
        'participating_raw_shares': shares, 'total_issued_raw_shares': shares,
        'cash_per_total_issued_share': str(per_share), 'share_multiplier': '1.000',
        'coefficient_rounding': 'HALF_UP_DECIMAL_PLACES', 'coefficient_decimal_places': 5,
        'reference_price_rounding': 'HALF_UP_FEN',
    }
    write(public/'terms.json', {'events': [event], 'references': [reference], 'distributions': []})
    write(public/'source-terms.json', {
        'schema_version': 'qtrade.personal-p3-corporate-action-extraction.v1', 'purpose': MODE,
        'publication_evidence_sha256': publication_sha,
        'sources': [{'title': match[0]['announcementTitle'], 'announcement_number': '2025-002',
                     'signed_date': '2025-01-15', 'instrument': NAME, 'publication': asdict(reading),
                     'exchange_notice_url': EXCHANGE_URL, 'exchange_bytes_match_cninfo': True,
                     'exchange_pdf_pin': pins[EXCHANGE], 'raw_reference_pin': pins['raw-reference.json'],
                     'total_cash_cny_computed_from_terms': str(shares*per_share),
                     'numeric_reference_matches_vendor_preclose': '21.86',
                     'original_vendor_file_sha256': raw['pin']['sha256'], 'pages_reviewed': [1, 2, 3],
                     'ordinary_personal_shareholder_initial_tax_withholding': 'NONE',
                     'research_tax_rate_at_credit': str(research_tax_rate), 'historical_pit_certified': False}],
    })
    return {'publication': {'root': str(public), 'sha256': publication_sha},
            'terms': {'path': str(public/'terms.json'), 'sha256': pin(public/'terms.json')['sha256']},
            'source_terms': {'path': str(public/'source-terms.json'), 'sha256': pin(public/'source-terms.json')['sha256']}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--old-actions-root', type=Path, required=True)
    parser.add_argument('--calendar', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output, old_root, calendar = (p.resolve() for p in (args.output, args.old_actions_root, args.calendar))
    public = output.with_name(output.name+'-addition')
    request_path = output.with_name(output.name+'-request.json')
    descriptor = output.with_name(output.name+'-descriptor.json')
    for target in (output, public, request_path, descriptor):
        require(target.is_relative_to(ROOT) and not target.exists(), 'SZ002001_ISOLATED_NEW_OUTPUT_REQUIRED')
        require(not target.is_relative_to(old_root) and not old_root.is_relative_to(target), 'SZ002001_OUTPUT_OVERLAP')
    sessions = read(calendar, CALENDAR_SHA)
    old = ActionEvidence(old_root, PARENT_SHA, sessions)
    require(len(old.events) == 59 and not any(e.instrument == NAME and e.ex_session == '2025-01-22' for e in old.events),
            'SZ002001_CURRENT_PARENT_ACTIONS')
    request = {'schema_version': 'qtrade.personal-p3-action-bundle-build.v1',
               'old_actions': {'root': str(old_root), 'sha256': PARENT_SHA},
               'calendar': {'path': str(calendar), 'sha256': CALENDAR_SHA},
               'additions': [stage(public, ROOT/'source')]}
    write(request_path, request)
    receipt = build(request, output)
    require(receipt['event_count'] == 60 and receipt['reference_count'] == len(old.references)+1,
            'SZ002001_EXACTLY_ONE_ACTION_ADDED')
    require(receipt['parent_terms_and_system_clocks_preserved'], 'SZ002001_PARENT_TERMS_CHANGED')
    write(descriptor, {'root': str(output), 'sha256': receipt['action_sha256']})
    print(json.dumps({'descriptor': str(descriptor), 'sha256': receipt['action_sha256'], 'events': 60}))


if __name__ == '__main__':
    main()
