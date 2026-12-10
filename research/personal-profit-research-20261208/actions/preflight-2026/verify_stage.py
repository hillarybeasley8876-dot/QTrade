"""Run the native action-bundle builder in temporary isolated storage."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from qtrade.research.personal.corporate_actions import ActionEvidence
from scripts.build_personal_p3_actions import build, pin, read, require, write


ROOT = Path(__file__).resolve().parent
CALENDAR = (Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data")) / 'personal-p3-20261115-v1/actions/accepted-calendar.json')
CALENDAR_PIN = 'b1f5a2e91626657a6e88589c577b3dfbe28402140ccadb8dc6df088a3d0fa2fe'
PARENT = (Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data")) / 'personal-p3-20261116-recovery-v1/actions/combined-v14')
PARENT_PIN = '3461b948695e67d6c2d3af0a8262da716ed3d0bac8ec0712cb419ab9d0671d15'


def audit():
    additions_path = ROOT / 'additions-local.json'
    additions = read(additions_path)
    request = {'schema_version': 'qtrade.personal-p3-action-bundle-build.v1',
               'old_actions': {'root': str(PARENT), 'sha256': PARENT_PIN},
               'calendar': {'path': str(CALENDAR), 'sha256': CALENDAR_PIN}}
    sessions = read(CALENDAR, CALENDAR_PIN)
    original = ActionEvidence(PARENT, PARENT_PIN, sessions)
    result = {'validation': 'TEMPORARY_NATIVE_SCHEMA_CHECK_ONLY', 'additions_local_sha256': pin(additions_path)['sha256'],
              'native_parent_action_count': len(original.events), 'calendar_sha256': CALENDAR_PIN, 'cases': []}
    with TemporaryDirectory(dir=ROOT) as work:
        for symbols in (('SH601018',), ('SH600488',), ('SH601018', 'SH600488')):
            destination = Path(work) / '-'.join(symbols)
            receipt = build({**request, 'additions': [additions[symbol] for symbol in symbols]}, destination)
            combined = ActionEvidence(destination, receipt['action_sha256'], sessions)
            appended = combined.events[-len(symbols):]
            require(receipt['parent_terms_and_system_clocks_preserved'] and
                    len(combined.events) == len(original.events) + len(symbols) and
                    len(combined.references) == len(original.references) + len(symbols) and
                    [event.instrument for event in appended] == list(symbols), 'PREPARED_ADDITIONS_NATIVE_READBACK')
            combined.verify_unchanged()
            result['cases'].append({'symbols': symbols, 'event_ids': [event.event_id for event in appended],
                                    'temporary_action_sha256': receipt['action_sha256'],
                                    'temporary_action_count': len(combined.events), 'native_source_readback': 'PASS'})
    original.verify_unchanged()
    write(ROOT / 'native-preflight-qa.json', result)


if __name__ == '__main__':
    audit()
