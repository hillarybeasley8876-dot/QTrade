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
    distribution: str
    pins: tuple[str, str, str, str]


TERMS = (
    OfficialTerms('601952', '苏垦农发', '江苏省农垦农业发展股份有限公司', '2025-058', '1224706132',
                  '2025-10-11', '2025-10-11', '2025-10-16', '2025-10-17',
                  '0.06', 1_378_000_000, '82680000.00', 3, '2025interim', (
                      'fb818b4802196cf50b746c30ad317c1e670e802df694ab92ca21759191a341ba',
                      '7ce6687fead769e031ff3787498a15e92bed33bfabdc5fd2f3b34063d20f76ee',
                      'bb2ca7d75b30cb9058e7eba685fbf137b8135257637e6e0ede6bd0cd4741869d',
                      '879f9ed4b9250a2e8f00d1ed6e00b4bbab9a57e9c6b5c59d90dbb49331041307',
                  )),
    OfficialTerms('601018', '宁波港', '宁波舟山港股份有限公司', '临2025-049', '1224716819',
                  '2025-10-17', '2025-10-17', '2025-10-23', '2025-10-24',
                  '0.030', 19_454_388_399, '583631651.97', 4, '2025interim', (
                      'af854e54eec4a5728f38e4a705429202cdded7922817f844dc54a8b9ddf471e7',
                      '0b015aa6abb33300277d60f831c7b3ab9a39cf5b4641575869ebc665f3820ed4',
                      'ad46e4d94f775c230dda1499e626315e11452914b04ee358aa50de3f581acee7',
                      '2245710b892e6a71326eca9a90bdc52783abfc57d3bf152f4488df1f762b0667',
                  )),
    OfficialTerms('600519', '贵州茅台', '贵州茅台酒股份有限公司', '临2025-053', '1224867074',
                  '2025-12-11', '2025-12-11', '2025-12-18', '2025-12-19',
                  '23.957', 1_252_270_215, '30000637540.76', 4, '2025interim', (
                      'e4a4e933a98f84a94bafd5d5b19597f41e52c152e4bda1023828929c0d32232c',
                      'ad2f4548490a203bbcada1181341d9dc90b19a64a0ecf14ff1c8e6b9d4b71673',
                      'bfd3b7b7db8ae10fcf85403ad27573063b64efd972d3c42db903b90dbcef2053',
                      '23775a91227950ef2682ad2953e8e885b226ce957f4d5d52648afd5a6fcf0c9e',
                  )),
    OfficialTerms('000900', '现代投资', '现代投资股份有限公司', '2026-024', '1225320306',
                  '2026-05-21', '2026-05-21', '2026-05-27', '2026-05-28',
                  '0.16', 1_517_828_334, '242852533.44', 3, '2025annual', (
                      'e0b7818526fe964890aa7fdc45bb6114f7c71bb45c13dc541b56cc3089066025',
                      'af99c54689f957218e958a4e6a092707f559f37a62b9ae2db160e806734d99d1',
                      'f62c05f2a0d3c7167dec0bd37f4aeeb4e6863c073b0f7e568668548c4a61bf53',
                      '4f58d5cd3ecb374111374059230ca142e495cf1ab4eeef4d171ce35a3600a8f0',
                  )),
    OfficialTerms('603927', '中科软', '中科软科技股份有限公司', '2026-015', '1225340046',
                  '2026-05-29', '2026-05-30', '2026-06-04', '2026-06-05',
                  '0.25', 831_040_000, '207760000.00', 4, '2025annual', (
                      '158c3b7b399f883e0e006c415c9a952d6947e58f9c6f9d4c1ae1ae9afeedf700',
                      '15a22d1a54ad5d5072c02b5ca0370bf29fd55494fc6f3c3e4ee3373c69f3dc75',
                      'a88989eea310d58950deaea7501aa5bf05b98756953f2abb56d86e2797595b81',
                      '8752536a5d12f835db5600ee28308718fe73d40273c32910f4d8d77d53b64405',
                  )),
)

FEN = Decimal('0.01')
RAW_PROOF_PIN = 'f9746942380b801c64efee4ac2e1b341ed2502e9357471d8eaf07156aa215ad3'


def ref_file(path):
    return {'path': str(path), 'sha256': pin(path)['sha256']}


def prepare(terms, market_proof):
    stock = ('SZ' if terms.code.startswith('0') else 'SH') + terms.code
    sources = ROOT / f'{stock}-captures'
    dst = ROOT / f'{stock}-addition'
    dst.mkdir()
    query = f'{stock}-{terms.announcement}-query-v1.json'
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

    event_id = f'{stock}-{terms.distribution}-cash-{terms.ex}'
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
    proof = read(ROOT / 'frozen-market.json', RAW_PROOF_PIN)
    result = {('SZ' if terms.code.startswith('0') else 'SH') + terms.code: prepare(terms, proof) for terms in TERMS}
    write(ROOT / 'additions-local.json', result)
