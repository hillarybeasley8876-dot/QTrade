"""Point-in-time external data acquisition & causal feature enrichment for QTrade.

Fetches, validates, archives to `GCSResearchStore`, and causally aligns:
1. Point-in-time Shenwan historical industry classifications (`stock_industry_clf_hist_sw`,
   resolved strictly via `start_date <= session` with zero reclassification lookahead).
2. All 31 official Shenwan Level-1 daily industry index OHLCV & turnover series
   (`index_first_info_sw` + `index_component_sw` + `index_hist_sw`).
3. Daily China & US sovereign Treasury yield curves (`bond_zh_us_yield_em`), applying
   an explicit 1-session lag to US Treasury yields to prevent New York -> Shanghai
   timezone lookahead leakage.
4. Cross-asset A-share style spreads from the 19-ETF panel (`sh512100` Small vs
   `sh510300` Large, `sh510880` Dividend vs `sz159915` Growth, `sz159920` Offshore HSI
   vs `sh510300`, `sh518880` Gold, `sh511260` 10Y CGB).
"""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import assert_simulation_safety

SW_PIT_PANEL_NAME = "external_sw_pit_industry_hist"
SW_L1_INDEX_PANEL_NAME = "external_sw_l1_daily_indices"
MACRO_YIELD_PANEL_NAME = "external_macro_cn_us_yields"


@dataclass(frozen=True, slots=True)
class ExternalDataSyncSummary:
    pit_industry_rows: int
    pit_unique_stocks: int
    sw_l1_index_count: int
    sw_l1_index_rows: int
    sw_l1_last_session: str
    macro_yield_rows: int
    macro_yield_last_session: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fetch_sw_pit_and_mapping() -> tuple[pd.DataFrame, dict[str, str]]:
    """Fetch point-in-time Shenwan classification history and map 2-digit L1 prefix -> 801xxx."""
    import akshare as ak

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = ak.stock_industry_clf_hist_sw().copy()
        sw1_info = ak.index_first_info_sw().copy()

    clf["code6"] = clf["symbol"].astype(str).str.strip().str.zfill(6)
    clf["start_date"] = pd.to_datetime(clf["start_date"]).dt.strftime("%Y-%m-%d")
    clf["industry_code"] = clf["industry_code"].astype(str).str.strip()
    clf["sw_l1_prefix"] = clf["industry_code"].str[:2]
    clf["sw_l2_prefix"] = clf["industry_code"].str[:4]
    clf = (
        clf[["code6", "start_date", "industry_code", "sw_l1_prefix", "sw_l2_prefix"]]
        .dropna(subset=["code6", "start_date", "sw_l1_prefix"])
        .sort_values(["code6", "start_date"])
        .drop_duplicates(["code6", "start_date"], keep="last")
        .reset_index(drop=True)
    )

    latest_prefix_by_code6 = clf.groupby("code6")["sw_l1_prefix"].last().to_dict()
    prefix_to_sw_index: dict[str, str] = {}
    prefix_to_sw_name: dict[str, str] = {}

    for _, row in sw1_info.iterrows():
        idx_code = str(row["行业代码"]).replace(".SI", "").strip()
        idx_name = str(row["行业名称"]).strip()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cons = ak.index_component_sw(symbol=idx_code)
            if cons is not None and not cons.empty:
                c_codes = cons["证券代码"].astype(str).str.strip().str.zfill(6).tolist()
                votes = Counter(
                    latest_prefix_by_code6[c] for c in c_codes if c in latest_prefix_by_code6
                )
                if votes:
                    best_prefix, _ = votes.most_common(1)[0]
                    prefix_to_sw_index[best_prefix] = idx_code
                    prefix_to_sw_name[best_prefix] = idx_name
        except Exception:
            continue

    clf["sw_l1_index_code"] = clf["sw_l1_prefix"].map(lambda p: prefix_to_sw_index.get(p, ""))
    clf["sw_l1_name"] = clf["sw_l1_prefix"].map(lambda p: prefix_to_sw_name.get(p, f"SW_{p}"))
    # Add `date` & `symbol` aliases so GCSResearchStore.save_live_panel schema hooks work cleanly
    clf["date"] = clf["start_date"]
    clf["symbol"] = clf["code6"]
    return clf, prefix_to_sw_index


def _fetch_sw_l1_daily_indices(
    start_date: str = "2017-01-01",
    end_date: str = "2026-12-31",
) -> pd.DataFrame:
    """Fetch all 31 official Shenwan Level-1 industry daily index OHLCV & turnover series."""
    import akshare as ak

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sw1_info = ak.index_first_info_sw().copy()

    frames: list[pd.DataFrame] = []
    for _, row in sw1_info.iterrows():
        idx_code = str(row["行业代码"]).replace(".SI", "").strip()
        idx_name = str(row["行业名称"]).strip()
        hist = None
        for attempt in range(3):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    hist = ak.index_hist_sw(symbol=idx_code, period="day")
                if hist is not None and not hist.empty:
                    break
            except Exception:
                if attempt < 2:
                    import time as _time

                    _time.sleep(0.4 * (attempt + 1))
        if hist is None or hist.empty:
            continue
        sub = pd.DataFrame(
            {
                "date": pd.to_datetime(hist["日期"]).dt.strftime("%Y-%m-%d"),
                "symbol": f"sw_{idx_code}",
                "sw_l1_index_code": idx_code,
                "sw_l1_name": idx_name,
                "open": pd.to_numeric(hist["开盘"], errors="coerce"),
                "high": pd.to_numeric(hist["最高"], errors="coerce"),
                "low": pd.to_numeric(hist["最低"], errors="coerce"),
                "close": pd.to_numeric(hist["收盘"], errors="coerce"),
                "volume": pd.to_numeric(hist["成交量"], errors="coerce"),
                "amount": pd.to_numeric(hist["成交额"], errors="coerce"),
            }
        )
        sub = sub[(sub["date"] >= start_date) & (sub["date"] <= end_date)].dropna(
            subset=["close"]
        )
        frames.append(sub)

    if not frames:
        raise RuntimeError("EXTERNAL_SW_L1_INDICES_EMPTY")
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(["date", "symbol"], keep="last")
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )


def _fetch_macro_cn_us_yields(
    start_date: str = "2017-01-01",
    end_date: str = "2026-12-31",
) -> pd.DataFrame:
    """Fetch China & US sovereign yield curves (`bond_zh_us_yield_em`)."""
    import akshare as ak

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = ak.bond_zh_us_yield_em(start_date=start_date.replace("-", ""))

    if raw is None or raw.empty:
        raise RuntimeError("EXTERNAL_MACRO_YIELDS_EMPTY")

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw["日期"]).dt.strftime("%Y-%m-%d"),
            "symbol": "macro_cn_us_yield",
            "cn_2y": pd.to_numeric(raw.get("中国国债收益率2年"), errors="coerce"),
            "cn_5y": pd.to_numeric(raw.get("中国国债收益率5年"), errors="coerce"),
            "cn_10y": pd.to_numeric(raw.get("中国国债收益率10年"), errors="coerce"),
            "cn_30y": pd.to_numeric(raw.get("中国国债收益率30年"), errors="coerce"),
            "cn_10y_2y": pd.to_numeric(raw.get("中国国债收益率10年-2年"), errors="coerce"),
            "us_2y_raw": pd.to_numeric(raw.get("美国国债收益率2年"), errors="coerce"),
            "us_10y_raw": pd.to_numeric(raw.get("美国国债收益率10年"), errors="coerce"),
            "us_10y_2y_raw": pd.to_numeric(raw.get("美国国债收益率10年-2年"), errors="coerce"),
        }
    )
    df = (
        df[(df["date"] >= start_date) & (df["date"] <= end_date)]
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    # Causal forward-fill across holiday mismatches, then lag US yields by 1 day
    # so New York post-Shanghai-close moves never leak into day-t Shanghai close!
    for col in ("cn_2y", "cn_5y", "cn_10y", "cn_30y", "cn_10y_2y"):
        df[col] = df[col].ffill()
    df["us_2y_lag1"] = df["us_2y_raw"].ffill().shift(1)
    df["us_10y_lag1"] = df["us_10y_raw"].ffill().shift(1)
    df["cn_us_10y_spread"] = df["cn_10y"] - df["us_10y_lag1"]
    return df


def sync_external_enrichment_data(
    *,
    store: GCSResearchStore,
    start_date: str = "2017-01-01",
    target_end: str = "2026-12-10",
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ExternalDataSyncSummary]:
    """Ensure Shenwan PIT industries, 31 Shenwan L1 indices, and CN/US yields exist in store."""
    assert_simulation_safety()

    pit_df, _ = (
        (None, None) if force_refresh else store.load_live_panel_if_exists(SW_PIT_PANEL_NAME)
    )
    if pit_df is None or pit_df.empty:
        pit_df, _ = _fetch_sw_pit_and_mapping()
        store.save_live_panel(
            SW_PIT_PANEL_NAME,
            pit_df,
            source_summary={
                "source": "akshare.stock_industry_clf_hist_sw",
                "rows": len(pit_df),
                "unique_stocks": int(pit_df["code6"].nunique()),
            },
        )

    sw_idx_df, _ = (
        (None, None) if force_refresh else store.load_live_panel_if_exists(SW_L1_INDEX_PANEL_NAME)
    )
    if (
        sw_idx_df is None
        or sw_idx_df.empty
        or str(sw_idx_df["date"].max()) < target_end
    ):
        try:
            fetched_sw = _fetch_sw_l1_daily_indices(start_date=start_date, end_date=target_end)
            if sw_idx_df is not None and not sw_idx_df.empty:
                merged_sw = (
                    pd.concat([sw_idx_df, fetched_sw], ignore_index=True)
                    .drop_duplicates(["date", "symbol"], keep="last")
                    .sort_values(["date", "symbol"])
                    .reset_index(drop=True)
                )
            else:
                merged_sw = fetched_sw
            if sw_idx_df is None or len(merged_sw) > len(sw_idx_df) or str(
                merged_sw["date"].max()
            ) > str(sw_idx_df["date"].max()):
                sw_idx_df = merged_sw
                store.save_live_panel(
                    SW_L1_INDEX_PANEL_NAME,
                    sw_idx_df,
                    source_summary={
                        "source": "akshare.index_hist_sw_l1_31",
                        "rows": len(sw_idx_df),
                        "indices": int(sw_idx_df["sw_l1_index_code"].nunique()),
                        "last_session": str(sw_idx_df["date"].max()),
                    },
                )
        except Exception:
            if sw_idx_df is None or sw_idx_df.empty:
                raise

    yield_df, _ = (
        (None, None) if force_refresh else store.load_live_panel_if_exists(MACRO_YIELD_PANEL_NAME)
    )
    if (
        yield_df is None
        or yield_df.empty
        or str(yield_df["date"].max()) < target_end
    ):
        try:
            fetched_yd = _fetch_macro_cn_us_yields(start_date=start_date, end_date=target_end)
            if yield_df is not None and not yield_df.empty:
                merged_yd = (
                    pd.concat([yield_df, fetched_yd], ignore_index=True)
                    .drop_duplicates(["date", "symbol"], keep="last")
                    .sort_values("date")
                    .reset_index(drop=True)
                )
            else:
                merged_yd = fetched_yd
            if yield_df is None or len(merged_yd) > len(yield_df) or str(
                merged_yd["date"].max()
            ) > str(yield_df["date"].max()):
                yield_df = merged_yd
                store.save_live_panel(
                    MACRO_YIELD_PANEL_NAME,
                    yield_df,
                    source_summary={
                        "source": "akshare.bond_zh_us_yield_em_causal_us_lag1",
                        "rows": len(yield_df),
                        "last_session": str(yield_df["date"].max()),
                    },
                )
        except Exception:
            if yield_df is None or yield_df.empty:
                raise

    summary = ExternalDataSyncSummary(
        pit_industry_rows=int(len(pit_df)),
        pit_unique_stocks=int(pit_df["code6"].nunique()),
        sw_l1_index_count=int(sw_idx_df["sw_l1_index_code"].nunique()),
        sw_l1_index_rows=int(len(sw_idx_df)),
        sw_l1_last_session=str(sw_idx_df["date"].max()),
        macro_yield_rows=int(len(yield_df)),
        macro_yield_last_session=str(yield_df["date"].max()),
    )
    return pit_df, sw_idx_df, yield_df, summary


def build_pit_industry_matrix(
    sessions: pd.DatetimeIndex,
    symbols: pd.Index,
    pit_df: pd.DataFrame,
) -> pd.DataFrame:
    """Resolve strictly point-in-time `sw_l1_prefix` (`start_date <= session`).

    Never looks ahead at future reclassifications; pre-classification dates receive `'UNASSIGNED'`.
    """
    pit = pit_df.copy()
    if "code6" not in pit.columns and "symbol" in pit.columns:
        pit["code6"] = pit["symbol"].astype(str).str[-6:]
    val_col = "sw_l1_prefix" if "sw_l1_prefix" in pit.columns else "sw_l1_index_code"
    pit["start_dt"] = pd.to_datetime(pit["start_date"])
    pit = pit.sort_values(["code6", "start_dt"])
    grouped = {code6: grp for code6, grp in pit.groupby("code6", sort=False)}

    sess_ns = sessions.to_numpy(dtype="datetime64[ns]")
    out_cols: dict[str, np.ndarray] = {}
    default_arr = np.full(len(sessions), "UNASSIGNED", dtype=object)

    for sym in symbols:
        s_str = str(sym)
        code6 = s_str[-6:] if len(s_str) >= 6 else s_str
        grp = grouped.get(code6)
        if grp is None or grp.empty:
            out_cols[s_str] = default_arr.copy()
            continue
        starts = grp["start_dt"].to_numpy(dtype="datetime64[ns]")
        vals = grp[val_col].astype(str).to_numpy(dtype=object)
        # searchsorted(side='right') - 1 finds latest start_dt <= session
        pos = np.searchsorted(starts, sess_ns, side="right") - 1
        col_arr = np.where(pos >= 0, vals[np.maximum(pos, 0)], "UNASSIGNED")
        out_cols[s_str] = col_arr

    return pd.DataFrame(out_cols, index=sessions, columns=symbols)


def build_causal_macro_style_table(
    sessions: pd.DatetimeIndex,
    *,
    yield_df: pd.DataFrame | None = None,
    etf_19_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build daily causal macro yield & cross-asset style regime series aligned to `sessions`."""
    idx_str = sessions.strftime("%Y-%m-%d")
    out = pd.DataFrame(index=sessions)

    if yield_df is not None and not yield_df.empty:
        y = yield_df.drop_duplicates("date", keep="last").set_index("date").sort_index()
        # Reindex across union of dates and causally ffill onto trading calendar
        union_d = sorted(set(y.index) | set(idx_str))
        y_aligned = y.reindex(union_d).ffill().reindex(idx_str)
        y_aligned.index = sessions
        cn10 = y_aligned["cn_10y"].astype(float)
        cn_us = y_aligned["cn_us_10y_spread"].astype(float)
        term = y_aligned["cn_10y_2y"].astype(float)
        # Convert percentage-point 20d change into basis points (1.00% = 100 bp)
        out["cn_10y_chg20_bp"] = (cn10 - cn10.shift(20)) * 100.0
        out["cn_term_spread_bp"] = term * 100.0
        out["cn_us_spread_chg20_bp"] = (cn_us - cn_us.shift(20)) * 100.0
    else:
        out["cn_10y_chg20_bp"] = 0.0
        out["cn_term_spread_bp"] = 0.0
        out["cn_us_spread_chg20_bp"] = 0.0

    if etf_19_df is not None and not etf_19_df.empty:
        ed = etf_19_df.copy()
        ed["symbol"] = ed["symbol"].astype(str).str.lower().str.replace(".", "", regex=False)
        ep = (
            ed.drop_duplicates(["date", "symbol"], keep="last")
            .pivot(index="date", columns="symbol", values="hfq_close")
            .sort_index()
        )
        union_e = sorted(set(ep.index) | set(idx_str))
        ep_al = ep.reindex(union_e).ffill().reindex(idx_str)
        ep_al.index = sessions

        def _ret(sym_name: str, win: int) -> pd.Series:
            if sym_name not in ep_al.columns:
                return pd.Series(0.0, index=sessions)
            s = ep_al[sym_name].astype(float)
            return (s / s.shift(win) - 1.0).fillna(0.0)

        out["small_vs_large_20"] = _ret("sh512100", 20) - _ret("sh510300", 20)
        out["div_vs_growth_20"] = _ret("sh510880", 20) - _ret("sz159915", 20)
        out["hsi_vs_csi300_5"] = _ret("sz159920", 5) - _ret("sh510300", 5)
        out["gold_ret20"] = _ret("sh518880", 20)
        out["cgb10y_ret20"] = _ret("sh511260", 20)
    else:
        out["small_vs_large_20"] = 0.0
        out["div_vs_growth_20"] = 0.0
        out["hsi_vs_csi300_5"] = 0.0
        out["gold_ret20"] = 0.0
        out["cgb10y_ret20"] = 0.0

    return out.fillna(0.0)


def build_sw_l1_official_features(
    sessions: pd.DatetimeIndex,
    pit_df: pd.DataFrame,
    sw_idx_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Map official Shenwan L1 daily index returns & turnover accel to `sw_l1_prefix`."""
    idx_str = sessions.strftime("%Y-%m-%d")
    prefix_map = (
        pit_df[pit_df["sw_l1_index_code"].astype(str).str.len() > 0]
        .groupby("sw_l1_prefix")["sw_l1_index_code"]
        .last()
        .to_dict()
    )
    inv_map = {v: k for k, v in prefix_map.items()}

    sub = sw_idx_df[sw_idx_df["sw_l1_index_code"].isin(inv_map)].copy()
    sub["sw_l1_prefix"] = sub["sw_l1_index_code"].map(inv_map)
    close_p = (
        sub.drop_duplicates(["date", "sw_l1_prefix"], keep="last")
        .pivot(index="date", columns="sw_l1_prefix", values="close")
        .sort_index()
    )
    amt_p = (
        sub.drop_duplicates(["date", "sw_l1_prefix"], keep="last")
        .pivot(index="date", columns="sw_l1_prefix", values="amount")
        .sort_index()
    )
    union_d = sorted(set(close_p.index) | set(idx_str))
    close_al = close_p.reindex(union_d).ffill().reindex(idx_str)
    amt_al = amt_p.reindex(union_d).ffill().reindex(idx_str)
    close_al.index = sessions
    amt_al.index = sessions

    ret5 = close_al / close_al.shift(5) - 1.0
    ret20 = close_al / close_al.shift(20) - 1.0
    amt5 = amt_al.rolling(5, min_periods=3).mean()
    amt20 = amt_al.rolling(20, min_periods=10).mean()
    amt_accel = np.log((amt5 + 1.0) / (amt20 + 1.0))
    return {
        "ret5": ret5,
        "ret20": ret20,
        "amt_accel": amt_accel,
    }
