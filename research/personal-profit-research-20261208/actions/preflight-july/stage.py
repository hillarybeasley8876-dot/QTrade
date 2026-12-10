"""Stage separate July 7 action additions without merging an account archive."""

from dataclasses import asdict
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'preflight-2025'))
import build_addition as native


MANIFEST_SHA = 'd32879dca6e94cc08bc66a156fe8dec7fcd26095886d19c8dc579a35dbd0e4c0'
TERMS = {
    'SH601568': native.Terms('1224038390', '2025-042', '2025-07-01', '2025-07-01', '2025-07-04', '2025-07-07',
                            '0.10', 3_972_222_224, '397222222.40'),
    'SZ000407': native.Terms('1224016385', '2025-014', '2025-06-30', '2025-06-27', '2025-07-04', '2025-07-07',
                            '0.042', 880_084_656, '36963555.55'),
}


def stage_one(name, terms, pins, observed_raw):
    public = ROOT/'additions'/name
    reference = native.cash_reference(terms)
    expected = Decimal(str(observed_raw['record']['close']))-Decimal(reference['cash_per_total_issued_share'])
    expected = expected.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
    native.require(observed_raw['record']['date'] == terms.record and observed_raw['ex']['date'] == terms.ex
                   and expected == Decimal(str(observed_raw['ex']['preclose'])), 'JULY_FROZEN_RAW_EX_REFERENCE')
    entry, title = native.stage_notice(name, terms, public, pins)
    publication = public/'publication-evidence.json'
    native.write(publication, {'schema_version': 'qtrade.personal-observed-publication.v2', 'purpose': native.MODE,
                               'files': {f.name: native.pin(f) for f in sorted(public.iterdir())}, 'entries': [entry]})
    publication_sha = native.pin(publication)['sha256']
    identity = entry['publication_id']
    evidence = native.ObservedPublicationEvidence(public, publication_sha).entries[identity]
    native.require(evidence.publication_by_date == terms.published, 'JULY_OFFICIAL_PUBLICATION_DATE')
    notice, rate, gross = entry['notice_source'], Decimal('0.20'), Decimal(terms.cash)
    event_id = f'{name}-2024annual-cash-{terms.ex}'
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
                                           'publication': asdict(evidence), 'verified_ex_reference': observed_raw,
                                           'reference': reference, 'credit_session': terms.ex,
                                           'research_tax_rate_at_credit': str(rate),
                                           'ordinary_personal_shareholder_initial_tax_withholding': 'NONE',
                                           'first_public_at': None, 'vendor_published_at': None,
                                           'historical_pit_certified': False}]})
    return {'publication_sha256': publication_sha, 'terms_sha256': native.pin(terms_path)['sha256'],
            'source_terms_sha256': native.pin(notes_path)['sha256'], 'raw_ex_reference_cny': str(expected)}


def main():
    native.require(not (ROOT/'additions').exists(), 'JULY_SEPARATE_NEW_ADDITIONS')
    native.ROOT = ROOT
    manifest = native.read(ROOT/'source-pins.json', MANIFEST_SHA)
    raw = native.read(ROOT/'source/raw-reference.json', manifest['raw-reference.json']['sha256'])
    result = {name: stage_one(name, terms, manifest[name], raw[name]) for name, terms in TERMS.items()}
    receipt = {'additions': result, 'native_merge_performed': False}
    native.write(ROOT/'stage-receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
