"""Compare the original and reranked five-session heads on common dates."""

import argparse
import json
from pathlib import Path
from statistics import mean

import pandas as pd


def summarize(days):
    if not days:
        return {"dates": 0}
    return {
        "dates": len(days),
        "original_mean_cny_per_slot": mean(day[0] for day in days),
        "rerank_mean_cny_per_slot": mean(day[1] for day in days),
        "rerank_cash_gate_mean_cny_per_slot": mean(day[2] for day in days),
        "days_rerank_beats_original": sum(day[1] > day[0] for day in days),
        "days_cash_gate_beats_original": sum(day[2] > day[0] for day in days),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    data = json.loads((args.directory / "forecasts.json").read_text())
    quotes = pd.read_parquet(args.directory / "economic-labels.parquet").set_index(["signal_session", "instrument"])
    for year in ("2025", "2026"):
        forecast_days = [row for row in data["forecasts"] if row["signal"].startswith(year) and row["expected_cny"]]
        days = []
        for row in forecast_days:
            codes = set(row["original_head"]) | set(row["rescored_head"])
            values = {code: float(quotes.at[(row["signal"], code), "label_cny"]) for code in codes}
            if any(pd.isna(value) for value in values.values()):
                continue
            days.append((
                sum(values[code] for code in row["original_head"]) / 3,
                sum(values[code] for code in row["rescored_head"]) / 3,
                sum(values[code] for code in row["rescored_head"] if row["expected_cny"][code] > 0) / 3,
            ))
        print(json.dumps({"signal_year": year, "forecast_dates": len(forecast_days), **summarize(days)}))


if __name__ == "__main__":
    main()
