"""Stage individually validated 2026 corporate-action additions without merging."""

from dataclasses import asdict
from decimal import Decimal, ROUND_HALF_UP, localcontext
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'preflight-2025'))
import build_addition as native


MANIFEST_SHA = '38242f38e89e911389f51b92a5f5dfc5f6ce1aaa1eb20fc311465ea5bc2b8417'
TERMS = {
    'SH601686': native.Terms('1224931924', '2026-007', '2026-01-14', '2026-01-13', '2026-01-20', '2026-01-21',
                            '0.30', 1_428_055_799, '428416739.70', total_a_shares=1_471_109_747,
                            announced_ex_coefficient='0.2912'),
    'SH601869': native.Terms('1225473606', '临2026-036', '2026-08-15', '2026-08-15', '2026-08-20', '2026-08-21',
                            '0.295', 406_338_314, '119869803'),
}


def reference_for(name, terms, observed_raw):
    gross = Decimal(terms.cash)
    issued = terms.total_a_shares or terms.a_shares
    places = 4 if terms.announced_ex_coefficient else 5
    with localcontext() as context:
        context.prec = 60
        amount = (gross*terms.a_shares/issued).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    native.require(amount == Decimal(terms.announced_ex_coefficient or terms.cash), 'FURTHER_2026_ISSUER_REFERENCE')
    cash = gross*terms.a_shares
    step = Decimal('1') if name == 'SH601869' else Decimal('0.01')
    native.require(cash.quantize(step, rounding=ROUND_HALF_UP) == Decimal(terms.total_cny),
                   'FURTHER_2026_ISSUER_DISTRIBUTION_TOTAL')
    if name == 'SH601869':
        native.require((gross*827_905_108).quantize(Decimal('1'), rounding=ROUND_HALF_UP) == Decimal('244232007'),
                       'FURTHER_2026_ALL_SHARE_CLASSES_DISPLAY_TOTAL')
    record, ex = observed_raw['record'], observed_raw['ex']
    expected = (Decimal(str(record['close']))-amount).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
    native.require(record['date'] == terms.record and ex['date'] == terms.ex and
                   expected == Decimal(str(ex['preclose'])), 'FURTHER_2026_FROZEN_EX_REFERENCE')
    return {'basis': 'SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE',
            'participating_raw_shares': terms.a_shares, 'total_issued_raw_shares': issued,
            'cash_per_total_issued_share': str(amount), 'share_multiplier': '1.000',
            'coefficient_rounding': 'HALF_UP_DECIMAL_PLACES', 'coefficient_decimal_places': places,
            'reference_price_rounding': 'HALF_UP_FEN'}, expected, cash


def stage_one(name, terms, pins, observed_raw):
    public = ROOT/'additions'/name
    reference, raw_reference, exact_cash = reference_for(name, terms, observed_raw)
    entry, title = native.stage_notice(name, terms, public, pins)
    publication = public/'publication-evidence.json'
    native.write(publication, {'schema_version': 'qtrade.personal-observed-publication.v2', 'purpose': native.MODE,
                               'files': {f.name: native.pin(f) for f in sorted(public.iterdir())}, 'entries': [entry]})
    publication_sha = native.pin(publication)['sha256']
    identity = entry['publication_id']
    evidence = native.ObservedPublicationEvidence(public, publication_sha).entries[identity]
    native.require(evidence.publication_by_date == terms.published, 'FURTHER_2026_PUBLICATION_DATE')
    notice, rate, gross = entry['notice_source'], Decimal('0.20'), Decimal(terms.cash)
    period = '2025q3' if name == 'SH601686' else '2025annual'
    event_id = f'{name}-{period}-cash-{terms.ex}'
    terms_path, notes_path = public/'terms.json', public/'source-terms.json'
    native.write(terms_path, {'events': [{
        'event_id': event_id, 'instrument': name, 'action_type': 'CASH_DIVIDEND',
        'record_session': terms.record, 'ex_session': terms.ex, 'credit_session': terms.ex,
        'tradable_session': None, 'share_multiplier_numerator': None, 'share_multiplier_denominator': None,
        'gross_cash_per_raw_share': str(gross), 'tax_per_raw_share_scenario': str(gross*rate),
        'first_public_at': None, 'vendor_published_at': None, 'system_observed_at': evidence.notice_observed_at,
        'source': notice, 'publication_id': identity,
    }], 'references': [{'reference_id': event_id+'-reference', 'event_ids': [event_id], 'source': notice, **reference}],
        'distributions': []})
    native.write(notes_path, {'schema_version': 'qtrade.personal-p3-corporate-action-extraction.v1',
                              'purpose': native.MODE, 'publication_evidence_sha256': publication_sha,
                              'sources': [{'instrument': name, 'title': title, **asdict(terms),
                                           'publication': asdict(evidence), 'frozen_raw': observed_raw,
                                           'issuer_reference_cny': str(raw_reference), 'reference': reference,
                                           'a_share_cash_cny_unrounded': str(exact_cash), 'credit_session': terms.ex,
                                           'research_tax_rate_at_credit': str(rate),
                                           'ordinary_personal_shareholder_initial_tax_withholding': 'NONE',
                                           'first_public_at': None, 'vendor_published_at': None,
                                           'historical_pit_certified': False}]})
    return {'publication_sha256': publication_sha, 'terms_sha256': native.pin(terms_path)['sha256'],
            'source_terms_sha256': native.pin(notes_path)['sha256'], 'raw_ex_reference_cny': str(raw_reference)}


def main():
    native.require(not (ROOT/'additions').exists(), 'FURTHER_2026_NEW_ADDITIONS_ONLY')
    native.ROOT = ROOT
    manifest = native.read(ROOT/'source-pins.json', MANIFEST_SHA)
    raw = native.read(ROOT/'source/raw-reference.json', manifest['raw-reference.json']['sha256'])
    result = {name: stage_one(name, terms, manifest[name], raw[name]) for name, terms in TERMS.items()}
    receipt = {'additions': result, 'native_merge_performed': False}
    native.write(ROOT/'stage-receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
