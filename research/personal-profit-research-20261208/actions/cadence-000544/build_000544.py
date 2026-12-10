"""Append the confirmed SZ000544 cash distribution using the pinned 60-event archive."""

from decimal import Decimal
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'preflight-2025'))
import build_addition as native_addition


PARENT_SHA = '59f8091181a6e70106e42f7e3bcc6088b05dd8932b10d99b89b1dcabb26b93ce'
SOURCE_MANIFEST_SHA = '1e740ace2004a95dfddb8be8e557c222a0c1f8670c35118379a090d2b5092c82'
RAW_PIN = '10699a838369e7d4960a6175b27123b81e2193e09970a47c35092893d43e3d55'


def main():
    raw = native_addition.read(ROOT/'source/raw-reference.json', RAW_PIN)
    record, ex = raw['bars']
    native_addition.require(record['date'] == '2025-06-04' and ex['date'] == '2025-06-05'
                            and Decimal(str(record['close']))-Decimal('0.26')
                            == Decimal(str(ex['preclose'])) == Decimal('8.10'), 'SZ000544_EX_REFERENCE')
    native_addition.require('--old-actions-sha256' in sys.argv and
                            sys.argv[sys.argv.index('--old-actions-sha256')+1] == PARENT_SHA,
                            'SZ000544_FROZEN_60_PARENT')
    native_addition.ROOT = ROOT
    native_addition.SOURCE_MANIFEST_SHA = SOURCE_MANIFEST_SHA
    native_addition.TERMS = {'SZ000544': native_addition.Terms(
        '1223694379', '2025-31', '2025-05-28', '2025-05-27', '2025-06-04', '2025-06-05',
        '0.26', 974_684_488, '253417966.88')}
    native_addition.main()


if __name__ == '__main__':
    main()
