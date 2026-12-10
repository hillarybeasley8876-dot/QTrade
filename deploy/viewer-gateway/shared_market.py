"""Render the display-only quotes in an independently verified shared close bundle."""

import argparse
import json
import re
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

SNAPSHOT_SCHEMA = "qtrade.shared-close-quotes.v1"
MARKER = '<script type="application/json" id="shared-market-data">null</script>'
STOCK_CODE = re.compile(r"(?:sh|sz)\.\d{6}")


def pinned_json(path: str, expected: str) -> dict:
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Verified snapshot file has changed: {Path(path).name}")
    return json.loads(raw)


def snapshot(evidence: dict) -> dict:
    bundle = pinned_json(evidence["bundle_path"], evidence["bundle_sha256"])
    manifest = pinned_json(evidence["manifest_path"], evidence["manifest_sha256"])
    session = date.fromisoformat(evidence["session"]).isoformat()
    observed = datetime.fromisoformat(bundle["observed_at"])
    if (
        manifest["schema_version"] != "qtrade.personal-p3-forward-raw-inputs.v1"
        or manifest["live_trading_enabled"] is not False
        or bundle["manifest_pin"] != evidence["manifest_sha256"]
        or bundle["execution_sessions"][-1] != session
        or manifest["sessions"][-1] != session
        or bundle["observed_at"] != manifest["observed_at"]
        or observed.utcoffset() is None
        or observed.date() < date.fromisoformat(session)
        or len(bundle["last_rows"]) != len(manifest["daily_files"])
        or set(bundle["last_rows"]) != {key[:2].lower() + "." + key[2:] for key in manifest["daily_files"]}
    ):
        raise ValueError("Shared close version differs from the verified snapshot")

    rows = []
    for code, row in sorted(bundle["last_rows"].items()):
        if not STOCK_CODE.fullmatch(code) or row["date"] != session or row["instrument"] != code:
            raise ValueError(f"Shared close row identity mismatch: {code}")
        if row["raw_valid"] is not True or row["tradestatus"] != "1":
            continue
        op, high, low, close = (row[key] for key in ("open", "high", "low", "close"))
        preclose, volume = row.get("preclose"), row.get("volume")
        if (
            not all(type(number) in (int, float) and isfinite(number) and number > 0
                    for number in (op, high, low, close))
            or not low <= min(op, close) <= max(op, close) <= high
            or (volume is not None and (type(volume) not in (int, float)
                    or not isfinite(volume) or volume < 0 or int(volume) != volume))
        ):
            raise ValueError(f"Invalid raw quote in verified snapshot: {code}")
        if type(preclose) not in (int, float) or not isfinite(preclose) or preclose <= 0:
            preclose = None
        name = manifest["master"][code.replace(".", "").upper()]["code_name"]
        rows.append([code, name if isinstance(name, str) else "", op, high, low, close, preclose,
                     int(volume) if volume is not None else None])
    return {
        "schema_version": SNAPSHOT_SCHEMA,
        "market_day": session,
        "source_label": ("外部交叉核验日线" if (manifest.get("alternate_source") or {}).get("schema_version")
                         == "qtrade.personal-external-close-observed.v1" else "共享日线"),
        "observed_at": observed.isoformat(),
        "rows": rows,
    }


def render(template: Path, output: Path, data: dict) -> None:
    if template.resolve() == output.resolve():
        raise ValueError("Write the deployed copy outside the source template")
    if data["schema_version"] != SNAPSHOT_SCHEMA:
        raise ValueError("Unrecognized quote snapshot")
    html = template.read_text(encoding="utf-8")
    if html.count(MARKER) != 1:
        raise ValueError("Expected exactly one dashboard quote placeholder")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c")
    temp = None
    try:
        with NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8", newline="\n", delete=False) as file:
            temp = Path(file.name)
            file.write(html.replace(MARKER, MARKER.replace(">null<", f">{payload}<")))
        temp.replace(output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    reader = actions.add_parser("snapshot")
    reader.add_argument("evidence", type=Path)
    writer = actions.add_parser("render")
    writer.add_argument("snapshot", type=Path)
    writer.add_argument("template", type=Path)
    writer.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "snapshot":
        evidence = json.loads(args.evidence.read_text(encoding="utf-8-sig"))
        print(json.dumps(snapshot(evidence), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    else:
        data = json.loads(args.snapshot.read_text(encoding="utf-8"))
        render(args.template, args.output, data)


if __name__ == "__main__":
    main()
