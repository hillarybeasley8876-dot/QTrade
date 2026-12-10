"""Prepare independent, selectively mergeable official corporate action evidence."""

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path

from qtrade.research.personal.observed_sources import MODE, ObservedPublicationEvidence
from scripts.build_personal_p3_actions import copy_exact, pin, read, require, write

ROOT = Path(__file__).resolve().parent
INDEX = 'https://www.cninfo.com.cn/new/hisAnnouncement/query'
STATIC = 'https://static.cninfo.com.cn/'


@dataclass(frozen=True)
class OfficialTerms:
    code: str
    short_name: str
    company: str
    number: str
    announcement: str
    signed: str
    publication: str
    record: str
    ex: str
    gross: str
    shares: int
    total: str
    pages: int
    pins: tuple[str, str, str, str]


TERMS = (
    OfficialTerms('600075', '新疆天业', '新疆天业股份有限公司', '2025-041', '1223859530',
                  '2025-06-13', '2025-06-13', '2025-06-18', '2025-06-19',
                  '0.02', 1_707_362_663, '34147253.26', 3, (
                      'ac561736bbe390248367b6168b5c5727eb9d3343e2e1851ee75ebc254d2c140b',
                      '3ec8040591642d0ebfc5a5a8ce7ce22b30cacfe7535b3eed9af8bb7e8db91f01',
                      '5c82f526df171fb2df8c51cc051d984ec481b622479274f2defd2c311ce3999c',
                      'e932efb0de9490c8c476d9e0ac65b799a0874fa3ae14281385b53b89b249edf4',
                  )),
)

FEN = Decimal('0.01')
RAW_PROOF_PIN = '81b488d0e1e9aaffae6ef468a2466adc7b480d0ba39c359d2dd3c07a40fc0bc9'


def ref_file(path):
    return {'path': str(path), 'sha256': pin(path)['sha256']}


def prepare(terms, market_proof):
    stock = 'SH' + terms.code
    sources = ROOT / f'{stock}-captures'
    dst = ROOT / f'{stock}-addition'
    dst.mkdir()
    query = f'{stock}-query-v1.json'
    notice = f'{stock}-{terms.announcement}-notice-v1.pdf'
    captures = f'{stock}-{terms.announcement}-captures-v1.json'
    adjunct = f'finalpage/{terms.publication}/{terms.announcement}.PDF'
    notice_url = STATIC + adjunct
    publication_id = f'cninfo-{stock}-{terms.announcement}'
    documents = (query, notice, query + '.capture.json', notice + '.capture.json')
    expected_pins = dict(zip(documents, terms.pins, strict=True))
    for name, expected in expected_pins.items():
        require(pin(sources / name)['sha256'] == expected, f'{stock}_OFFICIAL_SOURCE_PIN_{name}')
    index = read(sources / query, expected_pins[query])
    matched = [row for row in index['announcements'] if row['secCode'] == terms.code and
               row['announcementId'] == terms.announcement]
    require(len(matched) == 1 and matched[0]['adjunctUrl'] == adjunct and
            '权益分派实施公告' in matched[0]['announcementTitle'], f'{stock}_IMPLEMENTATION_INDEX')
    for filename in (query, notice):
        copy_exact(sources / filename, dst / filename, pin(sources / filename))
    index_receipt = read(sources / documents[2], expected_pins[documents[2]])
    notice_receipt = read(sources / documents[3], expected_pins[documents[3]])
    require(notice_receipt.pop('request_method') == 'GET', f'{stock}_NOTICE_GET')
    write(dst / captures, [index_receipt, notice_receipt])
    publication_path = dst / 'publication-evidence.json'
    write(publication_path, {
        'schema_version': 'qtrade.personal-observed-publication.v2', 'purpose': MODE,
        'files': {name: pin(dst / name) for name in (query, notice, captures)},
        'entries': [{'publication_id': publication_id,
                     'method': 'CNINFO_OFFICIAL_QUERY_RETROSPECTIVE_ATTRIBUTION',
                     'index_source': query, 'notice_source': notice, 'capture_receipt': captures,
                     'index_url': INDEX, 'notice_url': notice_url, 'stock_code': terms.code,
                     'announcement_id': terms.announcement}],
    })
    publication_pin = pin(publication_path)['sha256']
    publication = ObservedPublicationEvidence(dst, publication_pin)
    observed = publication.entries[publication_id]
    require(observed.publication_by_date == terms.publication, f'{stock}_PUBLISHED_DATE')
    gross = Decimal(terms.gross)
    tax_rate = Decimal('0.20')
    require((gross * terms.shares).quantize(FEN, rounding=ROUND_HALF_UP) == Decimal(terms.total),
            f'{stock}_OFFICIAL_AGGREGATE_CASH')
    raw = market_proof['symbols'][stock]
    prior = Decimal(str(raw['record']['close']))
    reference_price = (prior - gross).quantize(FEN, rounding=ROUND_HALF_UP)
    require(raw['record']['date'] == terms.record and raw['ex']['date'] == terms.ex and
            reference_price == Decimal(raw['numeric_reference_price']) == Decimal(str(raw['ex']['preclose'])),
            f'{stock}_FROZEN_RAW_EX_REFERENCE')

    event_id = f'{stock}-2024annual-cash-{terms.ex}'
    event = {'event_id': event_id, 'instrument': stock, 'action_type': 'CASH_DIVIDEND',
             'record_session': terms.record, 'ex_session': terms.ex, 'credit_session': terms.ex,
             'tradable_session': None, 'share_multiplier_numerator': None, 'share_multiplier_denominator': None,
             'gross_cash_per_raw_share': str(gross), 'tax_per_raw_share_scenario': str(gross * tax_rate),
             'first_public_at': None, 'vendor_published_at': None, 'system_observed_at': observed.notice_observed_at,
             'source': notice, 'publication_id': publication_id}
    reference = {'reference_id': event_id + '-reference', 'event_ids': [event_id],
                 'basis': 'SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE',
                 'participating_raw_shares': terms.shares, 'total_issued_raw_shares': terms.shares,
                 'cash_per_total_issued_share': str(gross), 'share_multiplier': '1.000',
                 'coefficient_rounding': 'HALF_UP_DECIMAL_PLACES',
                 'coefficient_decimal_places': len(terms.gross.partition('.')[2]),
                 'reference_price_rounding': 'HALF_UP_FEN', 'source': notice}
    terms_path = dst / 'terms.json'
    write(terms_path, {'events': [event], 'references': [reference], 'distributions': []})
    source_terms = dst / 'source-terms.json'
    write(source_terms, {
        'schema_version': 'qtrade.personal-p3-corporate-action-extraction.v1', 'purpose': MODE,
        'publication_evidence_sha256': publication_pin,
        'sources': [{
            'instrument': stock, 'company': terms.company, 'security_short_name_as_notice': terms.short_name,
            'title': matched[0]['announcementTitle'], 'announcement_id': terms.announcement,
            'announcement_number': terms.number, 'notice_url': notice_url, 'notice_pin': pin(dst / notice),
            'query_pin': pin(dst / query), 'signed_date': terms.signed, 'query_publication_date': terms.publication,
            'publication': asdict(observed), 'record_session': terms.record, 'ex_session': terms.ex,
            'credit_session': terms.ex, 'gross_cash_per_raw_share': str(gross),
            'participating_raw_shares': terms.shares, 'total_issued_raw_shares': terms.shares,
            'cash_total_cny_as_notice': terms.total, 'differential_distribution': False,
            'share_count_basis': 'ALL_ISSUED_A_SHARES_AS_SPECIFIED_IN_NOTICE', 'share_multiplier': '1.000',
            'bonus_or_capital_transfer_events': [], 'reference_policy': 'RECORD_RAW_CLOSE_LESS_GROSS_HALF_UP_FEN',
            'prior_raw_close': str(prior), 'numeric_reference_price': str(reference_price),
            'frozen_raw_reference_proof': raw, 'frozen_raw_reference_proof_sha256': RAW_PROOF_PIN,
            'frozen_market_preparation_sha256': market_proof['market_preparation_sha256'],
            'ordinary_personal_tax_as_notice': {'initial_withholding': 'NONE', 'collection': 'AFTER_TRANSFER_BY_HOLDING_PERIOD'},
            'research_tax_assumption': {'rate': str(tax_rate), 'timing': 'IMMEDIATE_AT_CREDIT_SESSION',
                                        'tax_per_raw_share_scenario': str(gross * tax_rate),
                                        'net_cash_per_raw_share': str(gross * (1 - tax_rate)),
                                        'status': 'RETAINED_EXPLICIT_P3_RESEARCH_SCENARIO'},
            'pdf_pages': terms.pages, 'numeric_extraction_checked_against_notice_pages': [1, 2],
            'historical_system_availability_proved': False, 'historical_pit_certified': False,
            'personal_economic_admission': False, 'live_trading_enabled': False,
        }],
    })
    publication.verify_unchanged()
    return {'publication': {'root': str(dst), 'sha256': publication_pin},
            'terms': ref_file(terms_path), 'source_terms': ref_file(source_terms)}


if __name__ == '__main__':
    require(os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'LIVE_FALSE')
    proof = read(ROOT / 'frozen-market-and-exposure.json', RAW_PROOF_PIN)
    result = {'SH' + terms.code: prepare(terms, proof) for terms in TERMS}
    write(ROOT / 'additions-local.json', result)
