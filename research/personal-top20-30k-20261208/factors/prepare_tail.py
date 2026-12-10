"""Build the November/December factor tail using the verified formal/share bridge."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_tail import FORMAL, FORMAL_MANIFEST, HFQ_FIELDS, full_valid, read_frame, read_pinned
from export_controls import COLUMNS, controls
from prepare_panel import FEATURES, build_clock, build_features, digest


def prepare(receipt_path, output, etf_csv):
    receipt = json.loads(receipt_path.read_bytes())
    root = Path(receipt["shared_manifest_path"]).parent
    shared = json.loads(read_pinned(root / "manifest.json", receipt["shared_manifest_sha256"]))
    formal = json.loads(read_pinned(FORMAL / "manifest.json", FORMAL_MANIFEST))
    contract = json.loads(read_pinned(FORMAL / "contract.json", formal["contract_sha256"]))
    tail = receipt["combined_sessions"]
    formal_days = [day for day in contract["sessions"] if "2026-09-25" <= day <= "2026-11-20"]
    overlap = [day for day in shared["sessions"] if day in formal_days]
    extension = [day for day in tail if day > formal_days[-1]]
    columns = list(dict.fromkeys([*COLUMNS, *HFQ_FIELDS, "score_eligible"]))
    merged, control_frames, quarantine = [], [], []
    for symbol, relative in sorted(shared["daily_files"].items()):
        code = symbol[:2].lower() + "." + symbol[2:]
        a = read_frame(FORMAL, f"daily/{code}.parquet", formal["files"], formal_days, columns)
        b = read_frame(root, relative, shared["files"], [*overlap, *extension], columns)
        before, after = a.loc[overlap], b.loc[overlap]
        shared_usable = full_valid(before, "adjustment_valid", HFQ_FIELDS) & full_valid(
            after, "adjustment_valid", HFQ_FIELDS)
        differs = ~np.isclose(before[HFQ_FIELDS], after[HFQ_FIELDS], rtol=.0002, atol=.001).all(axis=1)
        tail_rows = b.loc[extension].copy()
        if (differs & shared_usable).any():
            tail_rows.loc[:, "adjustment_valid"] = False
            tail_rows.loc[:, "score_eligible"] = False
            quarantine.append(symbol)
        frame = pd.concat([a, tail_rows]).reset_index().assign(instrument=symbol)
        merged.append(frame)
        control_frames.append(controls(frame).loc[lambda rows: rows["date"].isin(tail)])
    calendar = [*formal_days, *extension]
    features = build_features(pd.concat(merged, ignore_index=True), calendar)
    features = features.loc[features["signal_session"].isin(tail),
                            ["signal_session", "instrument", "score_eligible", "signal_raw_close", *FEATURES]]
    clock = build_clock(calendar, tail[0], tail[-1], tail[-1])
    etf = pd.read_csv(etf_csv, dtype={"date": str}).set_index("date")
    if not set(tail).issubset(etf.index):
        raise ValueError("No pinned ETF for each tail session")
    output.mkdir(exist_ok=False, parents=True)
    features.to_parquet(output / "features.parquet", index=False, compression="zstd")
    pd.concat(control_frames, ignore_index=True).to_parquet(
        output / "controls.parquet", index=False, compression="zstd")
    clock.to_parquet(output / "clock.parquet", index=False)
    etf[["hfq_open"]].rename(columns={"hfq_open": "open"}).to_parquet(output / "etf-open.parquet")
    output_files = {path.name: digest(path) for path in sorted(output.glob("*.parquet"))}
    result = {"first": tail[0], "last": tail[-1], "sessions": len(tail), "quarantined_hfq_symbols": quarantine,
              "bridge_receipt_sha256": digest(receipt_path), "etf_csv_sha256": digest(etf_csv),
              "output_sha256": output_files, "live_trading_enabled": False}
    (output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("etf", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.receipt, args.output, args.etf)
