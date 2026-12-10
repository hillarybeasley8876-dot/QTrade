"""Append one retrospective official SZ002294 distribution to a pinned action archive."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from qtrade.research.personal.corporate_actions import ActionEvidence
from qtrade.research.personal.observed_sources import MODE, ObservedPublicationEvidence
from scripts.build_personal_p3_actions import build, pin, read, require, write


CALENDAR_PIN = "b1f5a2e91626657a6e88589c577b3dfbe28402140ccadb8dc6df088a3d0fa2fe"
CODE = "002294"
INSTRUMENT = "SZ" + CODE
ANNOUNCEMENT = "1225314047"
PUBLICATION_ID = f"cninfo-{INSTRUMENT}-{ANNOUNCEMENT}"
PUBLICATION_DATE = "2026-05-19"
RECORD_SESSION = "2026-05-25"
EX_SESSION = "2026-05-26"
QUERY = f"{INSTRUMENT}-query-v1.json"
NOTICE = f"{INSTRUMENT}-{ANNOUNCEMENT}-notice-v1.pdf"
CAPTURES = f"{INSTRUMENT}-{ANNOUNCEMENT}-captures-v1.json"
INDEX_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
ADJUNCT = f"finalpage/{PUBLICATION_DATE}/{ANNOUNCEMENT}.PDF"
NOTICE_URL = f"https://static.cninfo.com.cn/{ADJUNCT}"
SOURCE_PINS = {
    QUERY: "4fd25399b175aa7320631a27fea28402bcc2a1a072fd91f0e4455bbf9dae86fe",
    NOTICE: "f6d5a7a1688a2dae66ca0b533f5f3cba1537af1fb478cf7fc86889b4eb2d5bb7",
    f"{QUERY}.capture.json": "a29b6f094539dbfd7ea190330d27e4e79d8163ff82cb9e1ab578fcdaa0c0d018",
    f"{NOTICE}.capture.json": "6b3dd0327528b1f80213e0523af2c08b3a2c015d8b9c78efbea10ba5284e72f0",
}


def build_actions(sources: Path, old_root: Path, old_pin: str, calendar: Path, output: Path) -> dict:
    sources, old_root, calendar, output = (path.resolve() for path in (sources, old_root, calendar, output))
    public = output.with_name(output.name + "-addition")
    request_path = output.with_name(output.name + "-request.json")
    descriptor = output.with_name(output.name + "-descriptor.json")
    for target in (output, public, request_path, descriptor):
        require(not target.exists(), "SZ002294_NEW_OUTPUT_REQUIRED")
        for source in (sources, old_root, calendar):
            require(
                not target.is_relative_to(source) and not source.is_relative_to(target),
                "SZ002294_OUTPUT_INPUT_OVERLAP",
            )

    for name, expected in SOURCE_PINS.items():
        require(pin(sources / name)["sha256"] == expected, f"SZ002294_SOURCE_PIN_{name}")
    sessions = read(calendar, CALENDAR_PIN)
    old = ActionEvidence(old_root, old_pin, sessions)
    require(
        not any(event.instrument == INSTRUMENT and event.ex_session == EX_SESSION for event in old.events),
        "SZ002294_EX_SESSION_ALREADY_COVERED",
    )
    query = read(sources / QUERY, SOURCE_PINS[QUERY])
    matched = [row for row in query["announcements"] if row["secCode"] == CODE and row["announcementId"] == ANNOUNCEMENT]
    require(len(matched) == 1 and matched[0]["adjunctUrl"] == ADJUNCT, "SZ002294_OFFICIAL_QUERY_MATCH")

    public.mkdir(parents=True)
    for name in (NOTICE, QUERY):
        shutil.copyfile(sources / name, public / name)
        require(pin(public / name)["sha256"] == SOURCE_PINS[name], f"SZ002294_COPY_PIN_{name}")
    write(public / CAPTURES, [read(sources / f"{name}.capture.json", SOURCE_PINS[f"{name}.capture.json"]) for name in (QUERY, NOTICE)])
    publication_path = public / "publication-evidence.json"
    write(publication_path, {
        "schema_version": "qtrade.personal-observed-publication.v2", "purpose": MODE,
        "files": {name: pin(public / name) for name in (NOTICE, QUERY, CAPTURES)},
        "entries": [{
            "publication_id": PUBLICATION_ID,
            "method": "CNINFO_OFFICIAL_QUERY_RETROSPECTIVE_ATTRIBUTION",
            "index_source": QUERY, "notice_source": NOTICE, "capture_receipt": CAPTURES,
            "index_url": INDEX_URL, "notice_url": NOTICE_URL,
            "stock_code": CODE, "announcement_id": ANNOUNCEMENT,
        }],
    })
    publication_pin = pin(publication_path)["sha256"]
    evidence = ObservedPublicationEvidence(public, publication_pin)
    observed = evidence.entries[PUBLICATION_ID]
    require(observed.publication_by_date == PUBLICATION_DATE, "SZ002294_OFFICIAL_PUBLICATION_DATE")

    gross = Decimal("0.55")
    issued = 1_114_816_535
    total = Decimal("613149094.25")
    require((gross * issued).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == total, "SZ002294_OFFICIAL_TOTAL")
    tax_rate = Decimal("0.20")
    tax = gross * tax_rate
    event_id = f"{INSTRUMENT}-2025annual-cash-{EX_SESSION}"
    event = {
        "event_id": event_id, "instrument": INSTRUMENT, "action_type": "CASH_DIVIDEND",
        "record_session": RECORD_SESSION, "ex_session": EX_SESSION, "credit_session": EX_SESSION,
        "tradable_session": None, "share_multiplier_numerator": None, "share_multiplier_denominator": None,
        "gross_cash_per_raw_share": str(gross), "tax_per_raw_share_scenario": str(tax),
        "first_public_at": None, "vendor_published_at": None,
        "system_observed_at": observed.notice_observed_at, "source": NOTICE, "publication_id": PUBLICATION_ID,
    }
    reference = {
        "reference_id": event_id + "-reference", "event_ids": [event_id],
        "basis": "SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE",
        "participating_raw_shares": issued, "total_issued_raw_shares": issued,
        "cash_per_total_issued_share": str(gross), "share_multiplier": "1.00",
        "coefficient_rounding": "HALF_UP_DECIMAL_PLACES", "coefficient_decimal_places": 2,
        "reference_price_rounding": "HALF_UP_FEN", "source": NOTICE,
    }
    terms = public / "terms.json"
    write(terms, {"events": [event], "references": [reference], "distributions": []})
    source_terms = public / "source-terms.json"
    write(source_terms, {
        "schema_version": "qtrade.personal-p3-corporate-action-extraction.v1", "purpose": MODE,
        "publication_evidence_sha256": publication_pin,
        "sources": [{
            "instrument": INSTRUMENT, "company": "深圳信立泰药业股份有限公司",
            "security_short_name_as_notice": "信立泰", "title": matched[0]["announcementTitle"],
            "announcement_id": ANNOUNCEMENT, "announcement_number": "2026-046",
            "notice_url": NOTICE_URL, "notice_pin": pin(public / NOTICE), "query_pin": pin(public / QUERY),
            "exchange_notice_url": "https://disc.static.szse.cn/download/disc/disk03/finalpage/2026-05-19/711b8db3-5d1a-49b6-b3ef-9e4310acd660.PDF",
            "signed_date": PUBLICATION_DATE, "query_publication_date": observed.publication_by_date,
            "publication": asdict(observed), "record_session": RECORD_SESSION, "ex_session": EX_SESSION,
            "credit_session": EX_SESSION, "gross_cash_per_raw_share": str(gross),
            "participating_raw_shares": issued, "total_issued_raw_shares": issued,
            "cash_total_cny_as_notice": str(total), "differential_distribution": False,
            "share_count_basis": "PRE_IMPLEMENTATION_TOTAL_EXPLICIT_IN_NOTICE", "share_multiplier": "1.00",
            "bonus_or_capital_transfer_events": [],
            "reference_policy": "EXACT_FULL_PARTICIPATION_CASH_DEDUCTION_0.55_HALF_UP_FEN",
            "prior_raw_close": None, "numeric_reference_price": None,
            "ordinary_personal_tax_as_notice": {"initial_withholding": "NONE", "collection": "AFTER_TRANSFER_BY_HOLDING_PERIOD"},
            "research_tax_assumption": {
                "rate": str(tax_rate), "timing": "IMMEDIATE_AT_CREDIT_SESSION", "tax_per_raw_share_scenario": str(tax),
                "net_cash_per_raw_share": str(gross - tax), "status": "RETAINED_EXPLICIT_P3_RESEARCH_SCENARIO",
            },
            "pdf_pages": 3, "numeric_extraction_checked_against_notice_pages": [1, 2, 3],
            "historical_system_availability_proved": False, "historical_pit_certified": False,
            "personal_economic_admission": False, "live_trading_enabled": False,
        }],
    })
    request = {
        "schema_version": "qtrade.personal-p3-action-bundle-build.v1",
        "old_actions": {"root": str(old_root), "sha256": old_pin},
        "calendar": {"path": str(calendar), "sha256": CALENDAR_PIN},
        "additions": [{
            "publication": {"root": str(public), "sha256": publication_pin},
            "terms": {"path": str(terms), "sha256": pin(terms)["sha256"]},
            "source_terms": {"path": str(source_terms), "sha256": pin(source_terms)["sha256"]},
        }],
    }
    write(request_path, request)
    receipt = build(request, output)
    require(receipt["event_count"] == len(old.events) + 1, "SZ002294_EXACTLY_ONE_EVENT_ADDED")
    require(receipt["reference_count"] == len(old.references) + 1, "SZ002294_EXACTLY_ONE_REFERENCE_ADDED")
    require(receipt["parent_terms_and_system_clocks_preserved"], "SZ002294_PARENT_TERMS_CHANGED")
    write(descriptor, {"root": str(output), "sha256": receipt["action_sha256"]})
    return {
        "event_id": event_id, "old_events": len(old.events), "event_count": receipt["event_count"],
        "descriptor": str(descriptor), "action_sha256": receipt["action_sha256"],
        "publication_sha256": receipt["publication_sha256"], "observed_at": observed.notice_observed_at,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--old-actions-root", type=Path, required=True)
    parser.add_argument("--old-actions-sha256", required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_actions(args.sources, args.old_actions_root, args.old_actions_sha256, args.calendar, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
