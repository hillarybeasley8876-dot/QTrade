from decimal import Decimal, ROUND_HALF_UP
from hashlib import file_digest
import json
import os
from pathlib import Path
import pyarrow.parquet as pq
N=(Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data")))
prep=N/'personal-30k-regulatory-diagnostic-actual-20261110-v1/runtime/market-prep/market-preparation.json'
def sha(path):
 with path.open('rb') as stream: return file_digest(stream,'sha256').hexdigest()
assert sha(prep)=='2756ed6970571c14271ca4821c63a24b7fb68ae05bfabf16f1f0788e74b6225e'
metadata=json.loads(prep.read_bytes()); audit={}
for instrument,amount in [('SH601568','0.10'),('SZ000407','0.042')]:
 name=f'daily/{instrument[:2].lower()}.{instrument[2:]}.parquet'; source=Path(metadata['source_root'])/name; pin=metadata['source_original_pins'][name]
 assert sha(source)==pin['sha256'] and source.stat().st_size==pin['bytes']
 frame=pq.read_table(source,columns=['date','close','preclose','raw_valid','adjustment_valid','factor'])
 record,ex=[r for r in frame.to_pylist() if r['date'] in ('2025-07-04','2025-07-07')]; assert record['date']=='2025-07-04' and ex['date']=='2025-07-07'
 assert all(r['raw_valid'] and r['adjustment_valid'] for r in (record,ex))
 ref=(Decimal(str(record['close']))-Decimal(amount)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP); assert ref==Decimal(str(ex['preclose'])),(instrument,ref,ex)
 audit[instrument]={'historical_vendor_pin':pin,'official_cash_per_total_raw_share':amount,'record':record,'ex':ex,'reference_after_rounding':str(ref)}
print(json.dumps(audit,indent=2))
