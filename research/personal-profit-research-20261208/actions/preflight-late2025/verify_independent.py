"""Verify isolated publications and native entitlement event contracts without merging."""

from decimal import Decimal
from pathlib import Path
import sys

from qtrade.research.personal.corporate_actions import ObservedHistoryAction
from qtrade.research.personal.observed_sources import ObservedPublicationEvidence
from scripts.build_personal_p3_actions import read, require, write


ADDITIONS_PIN = '4b9e205c7ef3346c37486e2b0015c4ff09204960fb78b0ad3d90ad2d5c657a90'
CALENDAR_PIN = 'b1f5a2e91626657a6e88589c577b3dfbe28402140ccadb8dc6df088a3d0fa2fe'


def audit(root, calendar):
    original = read(root / 'additions-local.json', ADDITIONS_PIN)
    sessions = read(calendar, CALENDAR_PIN)
    descriptors, accepted = {}, {}
    for symbol, expected in original.items():
        source = root / f'{symbol}-addition'
        publication_pin = expected['publication']['sha256']
        pub = ObservedPublicationEvidence(source, publication_pin)
        terms = read(source / 'terms.json', expected['terms']['sha256'])
        evidence = read(source / 'source-terms.json', expected['source_terms']['sha256'])
        action, = terms['events']
        ref, = terms['references']
        proof, = evidence['sources']
        publication = pub.entries[action['publication_id']]
        event = ObservedHistoryAction(**action, publication=publication)
        event.validate(sessions)
        require(event.instrument == symbol and proof['instrument'] == symbol and
                proof['publication']['publication_id'] == event.publication_id and
                ref['event_ids'] == [event.event_id] and ref['source'] == event.source and
                ref['participating_raw_shares'] == ref['total_issued_raw_shares'] and
                Decimal(ref['cash_per_total_issued_share']) == Decimal(event.gross_cash_per_raw_share) and
                Decimal(ref['share_multiplier']) == 1 and terms['distributions'] == [], 'EXACT_CASH_TERM_BINDING')
        pub.verify_unchanged()
        descriptors[symbol] = {'publication': {'root': str(source), 'sha256': publication_pin},
                               'terms': {'path': str(source / 'terms.json'), 'sha256': expected['terms']['sha256']},
                               'source_terms': {'path': str(source / 'source-terms.json'), 'sha256': expected['source_terms']['sha256']}}
        accepted[symbol] = {'event_id': event.event_id, 'record': event.record_session, 'ex': event.ex_session,
                            'credit': event.credit_session, 'gross_cny_per_share': event.gross_cash_per_raw_share,
                            'frozen_ex_reference_cny': proof['numeric_reference_price']}
    write(root / 'independent-readback.json', {'native_entitlement_contract': 'PASS', 'merge_performed': False,
                                              'calendar_sha256': CALENDAR_PIN, 'accepted': accepted,
                                              'descriptors': descriptors})


if __name__ == '__main__':
    audit(*(Path(path) for path in sys.argv[1:]))
