"""Rebuild the 12/01 prospective ranking from the sealed 11/30 close."""
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys


def load(path):
    return json.loads(path.read_bytes())


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def runtime(account):
    plan = load(account.parent / "preopen-plan.json")
    config = load(account / "config.json")
    assert plan["live_trading_enabled"] is False and config["live_trading_enabled"] is False
    assert plan["broker_orders_enabled"] is False and config["broker_orders_enabled"] is False
    source = Path(plan["native_source_root"])
    manifest_path = Path(plan["native_source_manifest"])
    assert pin(manifest_path) == config["source_manifest_sha256"]
    sources = load(manifest_path)
    for name, expected in sources.items():
        if not name.startswith("web/"):
            assert pin(source / name) == expected, name
    overlay = Path(plan["dependency_overlay"]["root"])
    sys.path[:0] = [str(source / "src"), str(source), str(overlay)]
    os.environ["LIVE_TRADING_ENABLED"] = "false"
    return config


def score(account, output):
    config = runtime(account)
    from qtrade.research import daily_top20_paper as paper

    execution_day = "2026-12-01"
    previous = "2026-11-30"
    target_db = Path(config["runtime_root"]) / "forward.sqlite"
    with sqlite3.connect(target_db.as_uri() + "?mode=ro", uri=True, timeout=10) as db:
        db.execute("BEGIN")
        target, = db.execute("SELECT target_id FROM sessions WHERE day=? AND status='COMPLETE'",
                             (execution_day,)).fetchone()
        payload, frozen_at = db.execute("SELECT payload,frozen_at FROM targets WHERE id=?",
                                        (target,)).fetchone()
        market_hash, market_body = db.execute(
            "SELECT input_hash,input_payload FROM sessions WHERE day=? AND status='COMPLETE'",
            (previous,)).fetchone()
    assert sha256(payload.encode()).hexdigest() == target
    assert sha256(market_body.encode()).hexdigest() == market_hash
    archived = json.loads(payload)
    market = json.loads(market_body)
    assert archived["action"] == "MARK_ONLY"
    ref = market["market_evidence"]
    assert archived["data_version"] == ref
    snapshot = Path(config["shared_daily_root"]) / "snapshots" / previous
    bundles = [load(path) for path in snapshot.glob("*/bundle.json")]
    bundle, = [b for b in bundles if b["manifest_pin"] == ref]
    observation = datetime.fromisoformat(bundle["observed_at"])
    assert datetime.fromisoformat(market["observed_at"]) == observation
    assert observation <= datetime.fromisoformat(frozen_at) < datetime.fromisoformat(archived["execution_at"])
    assert bundle["history_sessions"][-1] == previous
    assert pin(Path(bundle["root"]) / "manifest.json") == ref
    scores = paper.score_bundle(config, bundle, output / "features-20261130")
    assert len(scores) > 2400 and all(value.is_finite() for _, value in scores)
    evidence = {
        "schema_version": "qtrade.top20-replay-ranking.v1",
        "signal_session": previous,
        "execution_session": execution_day,
        "generated_for_replay_at": datetime.now(UTC).isoformat(),
        "source_observed_at": bundle["observed_at"],
        "execution_at": archived["execution_at"],
        "source_manifest_sha256": ref,
        "frozen_model_id": config["model"]["model_id"],
        "active_account_config_sha256": pin(account / "config.json"),
        "score_artifact_sha256": pin(output / "features-20261130/scores.parquet"),
        "live_trading_enabled": False,
        "scores": [[code, str(value)] for code, value in scores],
    }
    with (output / "rank-20261201.json").open("x", encoding="utf-8") as receipt:
        json.dump(evidence, receipt, indent=2)
        receipt.write("\n")
    print(json.dumps({**{key: value for key, value in evidence.items() if key != "scores"},
                      "score_count": len(scores)}), flush=True)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
