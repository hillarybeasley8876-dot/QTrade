"""Prepare independent, selectively mergeable official corporate action evidence."""

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path

from qtrade.research.personal.observed_sources import MODE, ObservedPublicationEvidence
from scripts.build_personal_p3_actions import copy_exact, pin, read, require, write

from capture_official import INDEX, ROOT, STATIC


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
    OfficialTerms('601018', '宁波港', '宁波舟山港股份有限公司', '临2026-019', '1225314167',
                  '2026-05-19', '2026-05-19', '2026-05-22', '2026-05-25',
                  '0.09', 19_454_388_399, '1750894955.91', 4, (
                      '40d8f9da842345499a0d73de16d656c80984e8b12fd82b798dd344e9541db0f8',
                      '9d0ff1497139d769f8576cca19d5444481eff620025aa8d93a0601aaf176edf2',
                      'd42cc320855ae92e2c34a5652a4093620abac2928c968952e5fd175e8488a39f',
                      'af27bb517b7dd18f69883f446987273ab5b935a2d36f1a14d0304135810de9b7',
                  )),
    OfficialTerms('600488', '津药药业', '津药药业股份有限公司', '2026-041', '1225413379',
                  '2026-07-07', '2026-07-08', '2026-07-13', '2026-07-14',
                  '0.052', 1_091_886_680, '56778107.36', 3, (
                      'e960fe1bea2edc57edf62737cedd15bac42c006c2539c6841d843c7cad39184c',
                      '96bf11e90a5268b9f1508b24eb14a90837764b410ea8e5c7097402f7f245b7c5',
                      '1f128cfd95f19f617c72f5afa04b1506eb3af785fa0e0935bec65a2fdf9a1bf4',
                      'a320df4f0d9917087c23d3e29386968c22a842f0451b866e78193202068fb56f',
                  )),
)

FEN = Decimal('0.01')
RAW_PROOF_PIN = '6d9d91adf36d3de557076f6a6c0c5378953e640e181740b55bc52b0c1b4a2a55'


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

    event_id = f'{stock}-2025annual-cash-{terms.ex}'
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
            'frozen_market_preparation_sha256': market_proof['frozen_market_preparation_sha256'],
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
    proof = read(ROOT / 'frozen-raw-reference-proof.json', RAW_PROOF_PIN)
    result = {'SH' + terms.code: prepare(terms, proof) for terms in TERMS}
    write(ROOT / 'additions-local.json', result)
