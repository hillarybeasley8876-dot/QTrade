"""Read frozen 440-session research inputs and archived M4 accounting metadata."""

import gzip
from hashlib import sha256
import json
import os
from pathlib import Path


N = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data"))
STUDY = N / "personal-30k-long-term-profit-20261121-v1/h10-full-v1/resume-20261122-20360-v1"
RUN = STUDY / "rank-ablation/extension58"
SOURCE = N / "personal-30k-p4-20261116-v1/research-source-v2"


def pin(path, expected, *, decompressed=False):
    contents = path.read_bytes()
    observed = sha256(gzip.decompress(contents) if decompressed else contents).hexdigest()
    if observed != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return {"path": str(path), "sha256": observed, "bytes_on_disk": len(contents), "gzip_decompressed": decompressed}


def main():
    request_path = RUN / "request-m4.json"
    request_pin = pin(request_path, "db687b2f611cb683908a216e9c99473e7a1892fb716ab94a81704558b664c127")
    request = json.loads(request_path.read_bytes())
    preparation = Path(request["preparation_root"])
    manifest = preparation / "market-preparation.json"
    action_path = Path(request["corporate_actions"]["root"]) / "corporate-actions.json"
    quote_prefixes = (
        "raw-quotes/", "raw-provider/calendars/", "raw-provider/instruments/", "raw-provider/features/",
    )

    files = json.loads(manifest.read_bytes())["files"]
    inventory = {}
    for prefix in quote_prefixes:
        records = [(name, leaf) for name, leaf in files.items() if name.startswith(prefix)]
        lengths_match = sum((preparation / name).stat().st_size == leaf["bytes"] for name, leaf in records)
        if not records or lengths_match != len(records):
            raise ValueError(f"Preparation byte-length inventory mismatch: {prefix}")
        inventory[prefix] = {"expected": len(records), "byte_lengths_match": lengths_match}
    native_root = RUN / "native-m4"
    native_request = json.loads((native_root / "request.json").read_bytes())
    if request != native_request:
        raise ValueError("Assembly and archived native requests diverge")
    acceptance = json.loads((native_root / "acceptance.json").read_bytes())
    summary = acceptance["policies"]["S1"]["summary"]
    if acceptance["state"] != "COMPLETED" or not acceptance["continuous_account"]:
        raise ValueError("Archived native result is not a complete continuous account")
    execution = request["execution_sessions"]
    output = {
        "classification": "READ_ONLY_ARCHIVE_AND_INPUT_INVENTORY",
        "new_portfolio_paths": 0,
        "new_model_fits": 0,
        "native_root": str(native_root),
        "archived_native_result_id": acceptance["result_id"],
        "archived_native_summary": summary,
        "execution_sessions": len(execution), "first": execution[0], "last": execution[-1],
        "inventory": inventory,
        "input_pins": {
            "request": request_pin,
            "preparation": pin(manifest, request["preparation_sha256"]),
            "prediction": pin(Path(request["prediction_path"]), request["prediction_sha256"]),
            "raw_etf_close": pin(Path(request["market_closes_path"]), request["market_closes_sha256"]),
            "gzip_readiness_basis": pin(Path(request["readiness_path"]), request["readiness_sha256"], decompressed=True),
            "action_document": pin(action_path, request["corporate_actions"]["sha256"]),
            "etf_hfq_open": pin(STUDY / "hu-shen-300-hfq-open.parquet", "96452fc881faf592af9d47b94f6afe0694b3242b9de1fd54f11bd234255a3db3"),
            "native_strategy": pin(SOURCE / "src/qtrade/research/personal_p3_strategy.py", "13d51bfc13ed441189f45470dc27c18aef5014fac2b2e188504f77e326f84cff"),
            "native_execution": pin(SOURCE / "src/qtrade/research/personal_p3_execution.py", "ae8a572d1619a4de687548af7fceed3ba9f3de8451fc3e79b540c2150a4c9bb8"),
        },
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
