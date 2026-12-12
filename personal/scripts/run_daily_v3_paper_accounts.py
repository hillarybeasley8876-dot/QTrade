"""One-command daily v3 automated simulated PAPER trading runner + Google Drive cloud sync.

Executes the complete post-close daily simulation pipeline:
1. Incrementally syncs 19-ETF, 2,759 mainboard stocks (13s Tencent batch close quotes + auto HFQ
   ex-rights re-anchoring), Shenwan PIT industries/indices, and CN/US Treasury yields.
2. Refreshes causal multi-cycle `Alpha36` & `Alpha48` scores if a new trading session closed.
3. Settles all 4 continuous v3 PAPER accounts (`top20_v3_5d_drop2`, `top20_v3_8d_drop2`,
   `etf30k_v3_growth`, `etf30k_v3_safe`) with fail-closed historical continuity reconciliation,
   and freezes next-session T+1 open execution plans.
4. Optionally syncs status JSON & Markdown daily report in-place to Google Drive (`qtrade_cloud`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import pandas as pd

from qtrade.research.bundle_loader import load_stitched_bundle_panel
from qtrade.research.daily_market_updater import (
    effective_closed_date,
    sync_bundle_mainboard_to_store,
    update_etf_19_panel_incremental,
    update_stock_panel_incremental,
)
from qtrade.research.daily_v3_paper_runner import settle_and_freeze_four_v3_accounts
from qtrade.research.external_data_enrichment import sync_external_enrichment_data
from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import (
    SignalEngineConfig,
    WalkForwardSignalEngine,
    assert_simulation_safety,
    blend_cross_architecture_scores,
)
from scripts.run_strategy_optimization_backtest import DEFAULT_MAINBOARD_POOL


def _gdrive_upsert_file(local_path: Path, folder_id: str) -> str:
    """Idempotently update an existing file by exact name in Google Drive folder, or upload new."""
    fname = local_path.name
    existing_id: str | None = None
    search_cmd = [
        "gdrive",
        "readonly",
        "search",
        "--parent-id",
        folder_id,
        "--name-exact",
        fname,
        "--json",
    ]
    for attempt in range(4):
        res = subprocess.run(search_cmd, capture_output=True, text=True)
        if res.returncode == 0:
            items = json.loads(res.stdout.strip() or "[]")
            if isinstance(items, list) and items:
                existing_id = str(items[0].get("id") or items[0].get("ID") or "")
            break
        if "rateLimitExceeded" in (res.stderr + res.stdout) and attempt < 3:
            time.sleep(8 * (attempt + 1))
        else:
            raise RuntimeError(f"gdrive search failed for {fname}: {res.stderr}")

    if existing_id:
        mut_cmd = ["gdrive", "mutate", "update", existing_id, str(local_path)]
    else:
        mut_cmd = ["gdrive", "mutate", "upload", str(local_path), "--parent", folder_id]

    for attempt in range(4):
        res = subprocess.run(mut_cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout.strip()
        if "rateLimitExceeded" in (res.stderr + res.stdout) and attempt < 3:
            time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"gdrive sync failed for {fname}: {res.stderr}")
    raise RuntimeError(f"gdrive sync exhausted retries for {fname}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-date", default="", help="Optional YYYY-MM-DD cutoff")
    parser.add_argument("--inception-date", default="2026-11-02")
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=Path("runtime/bundle_20261210/qtrade-data"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("platform/runtime/opt_backtest"))
    parser.add_argument("--gcs-bucket", default="")
    parser.add_argument("--gcs-project", default="")
    parser.add_argument("--gcs-prefix", default="qtrade_research")
    parser.add_argument(
        "--gcs-auth", choices=("colab", "adc", "service_account_file"), default="adc"
    )
    parser.add_argument("--sync-gdrive-folder-id", default="")
    parser.add_argument("--skip-market-sync", action="store_true")
    parser.add_argument("--force-reconcile", action="store_true")
    args = parser.parse_args()

    assert_simulation_safety()
    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.gcs_bucket.strip():
        store = GCSResearchStore.create(
            bucket_name=args.gcs_bucket.strip(),
            project_id=args.gcs_project.strip(),
            prefix=args.gcs_prefix,
            auth_mode=args.gcs_auth,
            writable=True,
        )
    else:
        store = GCSResearchStore.create_local_mirror(
            mirror_root=args.output_dir / "gcs_mirror",
            bucket_name="qtrade-local-mirror",
            prefix=args.gcs_prefix,
            writable=True,
        )

    cutoff = args.target_date.strip() or effective_closed_date()
    if args.skip_market_sync:
        etf_df, _ = store.load_live_panel_if_exists("personal_etf_19_daily")
        stock_df, _ = store.load_live_panel_if_exists("ashare_bundle_2759_daily")
        pit_df, _ = store.load_live_panel_if_exists("external_sw_pit_industry_hist")
        sw_idx_df, _ = store.load_live_panel_if_exists("external_sw_l1_daily_indices")
        yield_df, _ = store.load_live_panel_if_exists("external_macro_cn_us_yields")
        if etf_df is None or stock_df is None:
            raise FileNotFoundError("Cached live panels missing; omit --skip-market-sync")
    else:
        print(
            f"[1/4] Incrementally syncing 19-ETF, 2,759 mainboard stocks & macro -> {cutoff}..."
        )
        etf_df, etf_rec = update_etf_19_panel_incremental(store=store, target_end=cutoff)
        existing_2759, _ = store.load_live_panel_if_exists("ashare_bundle_2759_daily")
        has_bundle = (args.bundle_root / "inventory.json").is_file()
        if existing_2759 is not None or has_bundle:
            stock_df, st_rec = sync_bundle_mainboard_to_store(
                bundle_root=args.bundle_root if has_bundle else Path("."),
                store=store,
                panel_name="ashare_bundle_2759_daily",
                start_date="2023-06-01",
                target_end=cutoff,
                etf_19_df=etf_df,
            )
        else:
            stock_df, st_rec = update_stock_panel_incremental(
                store=store, symbols=DEFAULT_MAINBOARD_POOL, target_end=cutoff
            )
        pit_df, sw_idx_df, yield_df, _ = sync_external_enrichment_data(
            store=store, start_date="2017-01-01", target_end=cutoff
        )
        etf_app = etf_rec["source_summary"]["appended_rows"]
        print(
            f"  Market sync complete: stocks last={st_rec['last_session']} "
            f"(+{st_rec['source_summary']['appended_rows']} rows), "
            f"ETFs last={etf_rec['last_session']} (+{etf_app} rows)"
        )

    max_stock_day = str(stock_df["date"].max())
    cache_scores_path = args.output_dir / "cached_multicycle_scores_2020_2026.parquet"
    need_score_refresh = True
    if cache_scores_path.is_file():
        cdf = pd.read_parquet(cache_scores_path).set_index(["datetime", "symbol"])
        req_cols = {"sc_a36", "sc_a36_hl500", "sc_a48_multi_raw"}
        if req_cols.issubset(set(cdf.columns)) and cdf.index.get_level_values(
            "datetime"
        ).max() >= pd.Timestamp(max_stock_day):
            sc_a36 = cdf["sc_a36"].dropna()
            sc_a36_hl500 = cdf["sc_a36_hl500"].dropna()
            sc_a48_raw = cdf["sc_a48_multi_raw"].dropna()
            need_score_refresh = False
            print(f"[2/4] Loaded up-to-date causal scores through {max_stock_day}")

    if need_score_refresh:
        print(
            f"[2/4] Refreshing causal multi-cycle Alpha36 & Alpha48 scores -> {max_stock_day}..."
        )
        if (args.bundle_root / "inventory.json").is_file():
            train_panel, _ = load_stitched_bundle_panel(
                args.bundle_root,
                start_date="2020-01-01",
                universe="shared_mainboard_2759",
                hfq_overlap_policy="quarantine",
                include_benchmark=True,
                etf_510300_bridge_df=etf_df,
                live_extension_df=stock_df,
            )
            tr_sess = 480
            step_sess = 80
        else:
            train_panel = stock_df
            tr_sess = 360
            step_sess = 60
        equities = sorted(s for s in train_panel["symbol"].unique() if s != "sh510300")
        ext_ctx = {
            "pit_industry_df": pit_df,
            "sw_l1_index_df": sw_idx_df,
            "macro_yield_df": yield_df,
            "etf_19_df": etf_df,
        }
        sig_36 = SignalEngineConfig(
            feature_set="alpha36_enriched",
            cross_sectional_neutralize=True,
            industry_neutralize=True,
            label_horizon_sessions=5,
            secondary_horizon_sessions=15,
            secondary_horizon_weight=0.40,
            label_mode="open_to_open_vol_adjusted",
            model_family="lgbm_ridge_ensemble",
            refit_mode="expanding_walk_forward",
            train_sessions=tr_sess,
            validation_sessions=80,
            step_sessions=step_sess,
        )
        sig_36_hl = SignalEngineConfig(
            feature_set="alpha36_enriched",
            cross_sectional_neutralize=True,
            industry_neutralize=True,
            label_horizon_sessions=5,
            secondary_horizon_sessions=15,
            secondary_horizon_weight=0.40,
            recency_halflife_sessions=500.0,
            label_mode="open_to_open_vol_adjusted",
            model_family="lgbm_ridge_ensemble",
            refit_mode="expanding_walk_forward",
            train_sessions=tr_sess,
            validation_sessions=80,
            step_sessions=step_sess,
        )
        sig_48 = SignalEngineConfig(
            feature_set="alpha48_nextgen",
            cross_sectional_neutralize=True,
            industry_neutralize=True,
            label_horizon_sessions=5,
            secondary_horizon_sessions=15,
            secondary_horizon_weight=0.40,
            lgbm_loss="huber",
            recency_halflife_sessions=500.0,
            multi_memory_blend_weight=0.45,
            score_ema_span=1,
            label_mode="open_to_open_vol_adjusted",
            model_family="lgbm_ridge_ensemble",
            refit_mode="expanding_walk_forward",
            train_sessions=tr_sess,
            validation_sessions=80,
            step_sessions=step_sess,
        )
        sc_a36, _ = WalkForwardSignalEngine(sig_36).generate_signals(
            train_panel,
            benchmark_symbol="sh510300",
            tradable_symbols=equities,
            external_context=ext_ctx,
        )
        sc_a36_hl500, _ = WalkForwardSignalEngine(sig_36_hl).generate_signals(
            train_panel,
            benchmark_symbol="sh510300",
            tradable_symbols=equities,
            external_context=ext_ctx,
        )
        sc_a48_raw, _ = WalkForwardSignalEngine(sig_48).generate_signals(
            train_panel,
            benchmark_symbol="sh510300",
            tradable_symbols=equities,
            external_context=ext_ctx,
        )
        out_sc = pd.DataFrame(
            {
                "sc_a36": sc_a36,
                "sc_a36_hl500": sc_a36_hl500,
                "sc_a48_multi_raw": sc_a48_raw,
            }
        ).reset_index()
        if cache_scores_path.is_file():
            old_df = pd.read_parquet(cache_scores_path)
            for keep_col in ("sc_base", "sc_a24"):
                if keep_col in old_df.columns:
                    out_sc = out_sc.merge(
                        old_df[["datetime", "symbol", keep_col]],
                        on=["datetime", "symbol"],
                        how="left",
                    )
        out_sc.to_parquet(cache_scores_path, index=False)

    sc_a36_mm = blend_cross_architecture_scores(sc_a36, sc_a36_hl500, weight_a=0.55, ema_span=1)
    sc_grand_ema4 = blend_cross_architecture_scores(
        sc_a36_mm, sc_a48_raw, weight_a=0.50, ema_span=4
    )

    print("[3/4] Settling 4 continuous v3 PAPER accounts & freezing T+1 open orders...")
    settle_and_freeze_four_v3_accounts(
        stock_panel_df=stock_df,
        etf_df=etf_df,
        pit_df=pit_df,
        sw_idx_df=sw_idx_df,
        yield_df=yield_df,
        sc_grand_ema4=sc_grand_ema4,
        sc_a36_multimem=sc_a36_mm,
        output_dir=args.output_dir,
        store=store,
        inception_date=args.inception_date,
        force_reconcile=args.force_reconcile,
    )

    if args.sync_gdrive_folder_id.strip():
        fid = args.sync_gdrive_folder_id.strip()
        print(f"[4/4] Syncing daily PAPER status & report to Google Drive folder {fid}...")
        for fpath in (
            args.output_dir / "daily_v3_paper_accounts_status.json",
            args.output_dir / "daily_v3_paper_daily_report.md",
        ):
            msg = _gdrive_upsert_file(fpath, fid)
            print(f"  Synced {fpath.name}: {msg}")

    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s.")
    print((args.output_dir / "daily_v3_paper_daily_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
