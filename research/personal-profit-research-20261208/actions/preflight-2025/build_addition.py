"""Build an isolated retrospective action extension for explicitly selected notices."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP, localcontext
import json
from pathlib import Path

from qtrade.research.personal.corporate_actions import ActionEvidence
from qtrade.research.personal.observed_sources import MODE, ObservedPublicationEvidence
from scripts.build_personal_p3_actions import build, copy_exact, pin, read, require, write

from capture import INDEX, STATIC


ROOT = Path(__file__).resolve().parent
SOURCE_MANIFEST_SHA = 'a90e10059d36420c8848edc3a3b6ff28c6118b81f7013ea154b0f681fc45a6e6'
CALENDAR_SHA = 'b1f5a2e91626657a6e88589c577b3dfbe28402140ccadb8dc6df088a3d0fa2fe'


@dataclass(frozen=True)
class Terms:
    announcement_id: str
    announcement_number: str
    published: str
    signed: str
    record: str
    ex: str
    cash: str
    a_shares: int
    total_cny: str
    total_displayed_in_hundred_million_cny: bool = False
    total_a_shares: int | None = None
    announced_ex_coefficient: str | None = None


TERMS = {
    'SH601139': Terms('1223835433', '2025-026', '2025-06-11', '2025-06-11', '2025-06-18', '2025-06-19',
                      '0.16', 2_876_740_672, '460278507.52'),
    'SH601065': Terms('1223887057', '2025-026', '2025-06-17', '2025-06-17', '2025-06-20', '2025-06-23',
                      '0.22', 642_776_079, '141410737.38'),
    'SZ000552': Terms('1224071381', '2025-56', '2025-07-04', '2025-07-04', '2025-07-09', '2025-07-10',
                      '0.068', 5_351_807_601, '363922916.87'),
    'SH601398': Terms('1224090760', '临2025-020', '2025-07-08', '2025-07-07', '2025-07-11', '2025-07-14',
                      '0.1646', 269_612_212_539, '443.78', total_displayed_in_hundred_million_cny=True),
    'SH601288': Terms('1224103357', '临2025-031', '2025-07-09', '2025-07-08', '2025-07-16', '2025-07-17',
                      '0.1255', 319_244_210_777, '400.65', total_displayed_in_hundred_million_cny=True),
    'SH600820': Terms('1224425010', '2025-033', '2025-08-08', '2025-08-08', '2025-08-14', '2025-08-15',
                      '0.22', 3_144_096_094, '691701140.68'),
    'SZ000651': Terms('1224534765', '2025-035', '2025-08-22', '2025-08-22', '2025-08-28', '2025-08-29',
                      '2.00', 5_585_138_741, '11170277482.00', total_a_shares=5_601_405_741,
                      announced_ex_coefficient='1.9941918'),
}


def cash_reference(terms):
    gross = Decimal(terms.cash)
    total_a_shares = terms.total_a_shares or terms.a_shares
    rounded = gross * terms.a_shares
    if terms.total_displayed_in_hundred_million_cny:
        rounded /= Decimal(100_000_000)
    require(rounded.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP) == Decimal(terms.total_cny),
            'PREFLIGHT_NOTICE_DISTRIBUTION_TOTAL_MISMATCH')
    truncate = terms.announced_ex_coefficient is not None
    places = 7 if truncate else 5
    rounding = ROUND_DOWN if truncate else ROUND_HALF_UP
    with localcontext() as context:
        context.prec = 60
        coefficient = (gross * terms.a_shares / total_a_shares).quantize(Decimal(1).scaleb(-places),
                                                                        rounding=rounding)
    expected = Decimal(terms.announced_ex_coefficient) if truncate else gross
    require(coefficient == expected, 'PREFLIGHT_NOTICE_EX_COEFFICIENT_MISMATCH')
    return {
        'basis': 'SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE',
        'participating_raw_shares': terms.a_shares, 'total_issued_raw_shares': total_a_shares,
        'cash_per_total_issued_share': str(coefficient), 'share_multiplier': '1.000',
        'coefficient_rounding': 'TRUNCATE_DECIMAL_PLACES' if truncate else 'HALF_UP_DECIMAL_PLACES',
        'coefficient_decimal_places': places, 'reference_price_rounding': 'HALF_UP_FEN',
    }


def stage_notice(code, terms, public, pins):
    input_root = ROOT/'source'/code
    notice = f'{code}-{terms.announcement_id}-notice-v1.pdf'
    query = f'{code}-query-v1.json'
    captures = f'{code}-{terms.announcement_id}-captures-v1.json'
    adjunct = f'finalpage/{terms.published}/{terms.announcement_id}.PDF'
    publication_id = f'cninfo-{code}-{terms.announcement_id}'
    receipts = []
    for name in (query, notice):
        copy_exact(input_root/name, public/name, pins[name])
        receipt_path = input_root/f'{name}.capture.json'
        receipts.append(read(receipt_path, pins[receipt_path.name]['sha256']))
    write(public/captures, receipts)
    query_data = read(public/query, pins[query]['sha256'])
    match = [item for item in query_data['announcements'] if item['secCode'] == code[2:]
             and item['announcementId'] == terms.announcement_id]
    require(len(match) == 1 and match[0]['adjunctUrl'] == adjunct, 'PREFLIGHT_CNINFO_QUERY_BINDING')
    return {
        'publication_id': publication_id, 'method': 'CNINFO_OFFICIAL_QUERY_RETROSPECTIVE_ATTRIBUTION',
        'stock_code': code[2:], 'announcement_id': terms.announcement_id, 'index_source': query,
        'notice_source': notice, 'capture_receipt': captures, 'index_url': INDEX, 'notice_url': STATIC + adjunct,
    }, match[0]['announcementTitle']


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--old-actions-root', type=Path, required=True)
    parser.add_argument('--old-actions-sha256', required=True)
    parser.add_argument('--calendar', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('instruments', choices=tuple(TERMS), nargs='+')
    args = parser.parse_args()
    names = sorted(set(args.instruments), key=lambda name: TERMS[name].ex)
    require(len(names) == len(args.instruments), 'PREFLIGHT_DUPLICATE_OPTION')
    output = args.output.resolve()
    public = output.with_name(output.name+'-addition')
    descriptor = output.with_name(output.name+'-descriptor.json')
    request_path = output.with_name(output.name+'-request.json')
    root = args.old_actions_root.resolve()
    calendar = args.calendar.resolve()
    for target in (output, public, descriptor, request_path):
        require(not target.exists(), 'PREFLIGHT_NEW_OUTPUT_REQUIRED')
        for source in (root, ROOT/'source', calendar):
            require(not target.is_relative_to(source) and not source.is_relative_to(target), 'PREFLIGHT_OUTPUT_OVERLAP')
    sessions = read(calendar, CALENDAR_SHA)
    old = ActionEvidence(root, args.old_actions_sha256, sessions)
    prior = {(event.instrument, event.ex_session) for event in old.events}
    for name in names:
        require((name, TERMS[name].ex) not in prior, 'PREFLIGHT_SELECTED_ACTION_ALREADY_PRESENT')
        cash_reference(TERMS[name])
    source_pins = read(ROOT/'source-pins.json', SOURCE_MANIFEST_SHA)
    entries, titles = {}, {}
    for name in names:
        entries[name], titles[name] = stage_notice(name, TERMS[name], public, source_pins[name])
    publication = public/'publication-evidence.json'
    write(publication, {'schema_version': 'qtrade.personal-observed-publication.v2', 'purpose': MODE,
                        'files': {file.name: pin(file) for file in sorted(public.iterdir())},
                        'entries': list(entries.values())})
    publication_sha = pin(publication)['sha256']
    observed = ObservedPublicationEvidence(public, publication_sha)
    events, references, sources = [], [], []
    for name in names:
        terms = TERMS[name]
        identity = entries[name]['publication_id']
        notice = entries[name]['notice_source']
        issuer = observed.entries[identity]
        require(issuer.publication_by_date == terms.published, 'PREFLIGHT_PUBLICATION_DATE')
        event_id = f'{name}-2024annual-cash-{terms.ex}'
        gross, rate = Decimal(terms.cash), Decimal('0.20')
        tax = gross * rate
        events.append({
            'event_id': event_id, 'instrument': name, 'action_type': 'CASH_DIVIDEND',
            'record_session': terms.record, 'ex_session': terms.ex, 'credit_session': terms.ex,
            'tradable_session': None, 'share_multiplier_numerator': None, 'share_multiplier_denominator': None,
            'gross_cash_per_raw_share': str(gross), 'tax_per_raw_share_scenario': str(tax),
            'first_public_at': None, 'vendor_published_at': None, 'system_observed_at': issuer.notice_observed_at,
            'source': notice, 'publication_id': identity,
        })
        ref = cash_reference(terms)
        references.append({'reference_id': event_id+'-reference', 'event_ids': [event_id], 'source': notice, **ref})
        sources.append({'instrument': name, 'title': titles[name], **asdict(terms), 'publication': asdict(issuer),
                        'credit_session': terms.ex, 'reference': ref, 'notice_pin': pin(public/notice),
                        'distribution_total_display_unit': 'CNY_100_MILLION' if terms.total_displayed_in_hundred_million_cny else 'CNY',
                        'ordinary_personal_shareholder_initial_tax_withholding': 'NONE',
                        'research_tax_rate_at_credit': str(rate), 'net_cash_per_raw_share_scenario': str(gross-tax),
                        'first_public_at': None, 'vendor_published_at': None, 'historical_pit_certified': False})
    terms_path, notes_path = public/'terms.json', public/'source-terms.json'
    write(terms_path, {'events': events, 'references': references, 'distributions': []})
    write(notes_path, {'schema_version': 'qtrade.personal-p3-corporate-action-extraction.v1', 'purpose': MODE,
                       'publication_evidence_sha256': publication_sha, 'sources': sources})
    request = {'schema_version': 'qtrade.personal-p3-action-bundle-build.v1',
               'old_actions': {'root': str(root), 'sha256': args.old_actions_sha256},
               'calendar': {'path': str(calendar), 'sha256': CALENDAR_SHA},
               'additions': [{'publication': {'root': str(public), 'sha256': publication_sha},
                              'terms': {'path': str(terms_path), 'sha256': pin(terms_path)['sha256']},
                              'source_terms': {'path': str(notes_path), 'sha256': pin(notes_path)['sha256']}}]}
    write(request_path, request)
    receipt = build(request, output)
    require(receipt['event_count'] == len(old.events)+len(names), 'PREFLIGHT_ACTION_COUNT')
    require(receipt['reference_count'] == len(old.references)+len(names), 'PREFLIGHT_REFERENCE_COUNT')
    require(receipt['parent_terms_and_system_clocks_preserved'], 'PREFLIGHT_PARENT_TERMS_CHANGED')
    write(descriptor, {'root': str(output), 'sha256': receipt['action_sha256']})
    print(json.dumps({'descriptor': str(descriptor), 'sha256': receipt['action_sha256'],
                      'added_codes': names, 'old_events': len(old.events), 'new_events': receipt['event_count']},
                     indent=2))


if __name__ == '__main__':
    main()
