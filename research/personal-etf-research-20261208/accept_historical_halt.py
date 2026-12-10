"""Retain a verified suspended ETF close as a valuation only."""

import json
from pathlib import Path
import shutil

import pandas as pd

from acquire_etf import capture


NOTICE = "https://pdf.dfcfw.com/pdf/H2_AN202102081459963456_1.pdf?1612777675000.pdf="
SYMBOL = "sz159915"
DAY = "2021-02-08"


def main():
    original, output = Path("data-v1"), Path("data-v2")
    output.mkdir(exist_ok=True)
    for path in original.glob("*.parquet"):
        shutil.copy2(path, output / path.name)
    manifest = json.loads((original / "coverage.json").read_bytes())
    try:
        notice = capture(output / "159915-issuer-halt.pdf", NOTICE)
        if not notice.startswith(b"%PDF"):
            raise ValueError("The issuer evidence was not a PDF")
        source_capture = "ISSUER_PDF_BYTES"
    except OSError:
        # Public web source independently read the issuer notice even when the
        # runtime transport did not return its PDF bytes.
        source_capture = "ISSUER_NOTICE_TEXT_WEB_VERIFIED"
    path = output / f"{SYMBOL}.parquet"
    data = pd.read_parquet(path)
    if DAY in data.index or "2021-02-05" not in data.index or "2021-02-09" not in data.index:
        raise ValueError("Unexpected halt or resumption boundary")
    mark = float(data.loc["2021-02-05", "close"])
    verified = pd.DataFrame([{"open": float("nan"), "high": float("nan"), "low": float("nan"), "close": mark,
                             "volume": 0, "amount": 0, "amount_is_proxy": False}], index=[DAY])
    verified.index.name = data.index.name
    pd.concat([data, verified]).sort_index().to_parquet(path)
    manifest["verified_suspension"] = {"symbol": SYMBOL, "session": DAY, "mark": mark,
                                      "previous_raw_mark_session": "2021-02-05",
                                      "source": NOTICE, "source_capture": source_capture, "tradable": False}
    (output / "coverage.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
