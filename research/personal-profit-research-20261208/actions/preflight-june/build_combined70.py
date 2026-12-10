"""Append two independently verified official additions to the frozen 68-event pack."""

import json
import os
from pathlib import Path

from qtrade.research.personal.corporate_actions import ActionEvidence
from scripts.build_personal_p3_actions import build, read, require, write


MOUNT = (Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data")))
ACTIONS = MOUNT / 'personal-profit-research-20261208-v1/actions'
STAGE = ACTIONS / 'preflight-june'
PARENT = ACTIONS / 'preflight-2025/combined-68'
PARENT_PIN = '810dec3952333e1c8060605878897cc010899854ff9e6ee294a1075c6d6c3008'
CALENDAR = MOUNT / 'personal-30k-profit-program-20261119-v1/factor/action-600925/accepted-calendar.json'
CALENDAR_PIN = 'b1f5a2e91626657a6e88589c577b3dfbe28402140ccadb8dc6df088a3d0fa2fe'
COMPONENT_PINS = {
    'SH600075': ('dc85a89a785672e3954c67953e5ee1540d75e2b74989244d3a305dcacb861a68',
                 '7c99d9ada3a85d885c4039db8b521c0c2335bba21bbf1c2931201f0aa6f2e975',
                 '1a8eae6f21e78bbe64b0b1fadf8eb969954fa28591db820155ea38ebe67e677c'),
    'SH600925': ('7b47efe64c863708263f6365389951c71676e5b57af04d590ece5d708a190d73',
                 '41bb7d51ed6a3e146bcef3768f09dfc877a77c4b1c40f26ee188c4391cb55a90',
                 '13aae4c9ed9a9f7ae8cf833fc3f21c56a54a31de7ed4a69c07b8ff6654b924c0'),
}


def action_addition(symbol, pins):
    root = STAGE / f'{symbol}-addition'
    publication, terms, source = pins
    return {'publication': {'root': str(root), 'sha256': publication},
            'terms': {'path': str(root / 'terms.json'), 'sha256': terms},
            'source_terms': {'path': str(root / 'source-terms.json'), 'sha256': source}}


if __name__ == '__main__':
    request = {'schema_version': 'qtrade.personal-p3-action-bundle-build.v1',
               'old_actions': {'root': str(PARENT), 'sha256': PARENT_PIN},
               'calendar': {'path': str(CALENDAR), 'sha256': CALENDAR_PIN},
               'additions': [action_addition(symbol, pins) for symbol, pins in COMPONENT_PINS.items()]}
    sessions = read(CALENDAR, CALENDAR_PIN)
    parent = ActionEvidence(PARENT, PARENT_PIN, sessions)
    expected = [('SH600075', '2025-06-19'), ('SH600925', '2025-07-01')]
    frozen_slots = {(item.instrument, item.ex_session) for item in parent.events}
    require(len(parent.events) == 68 and not frozen_slots.intersection(expected), 'FROZEN_68_INPUT_WINDOW')
    output = STAGE / 'combined-70'
    write(STAGE / 'combined-70-request.json', request)
    result = build(request, output)
    rebound = ActionEvidence(output, result['action_sha256'], sessions)
    require(len(rebound.events) == result['event_count'] == 70 and
            len(rebound.references) == len(parent.references) + 2 and
            [(e.instrument, e.ex_session) for e in rebound.events[-2:]] == expected and
            result['parent_terms_and_system_clocks_preserved'], 'EXACT_TWO_JUNE_EVENTS')
    parent.verify_unchanged()
    rebound.verify_unchanged()
    descriptor = {'root': str(output), 'sha256': result['action_sha256']}
    write(STAGE / 'combined-70-descriptor.json', descriptor)
    print(json.dumps({**descriptor, 'event_count': result['event_count'], 'publication_sha256': result['publication_sha256'],
                      'parent_sha256': PARENT_PIN, 'added': result['additions'], 'live_trading_enabled': False}, indent=2))
