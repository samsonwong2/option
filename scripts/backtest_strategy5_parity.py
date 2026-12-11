#!/usr/bin/env python3
"""Close-price study of strategy 5 for 588000.

Butterfly and box spreads use same-expiry strikes 0.05 yuan apart.
Put-call parity uses the ETF close. Dividend present value and financing
rates are not in the dataset, so the parity level is reported with those
two terms still inside it. Ordering bounds use 0 and the undiscounted
strike spacing. Nothing here is recorded as a fill.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/huangtuo/option/data/sse_option_daily")
UNDERLYING = "588000"
REPORT = Path("/home/huangtuo/option/docs/05_平价收敛与排序_回测.md")

WIDTH = 0.05
WIDTH_TICKS = 500
BUFFER_TICKS = 4
TICK = 0.0001
VOL_MIN = 100
NEAR = 0.20
TIGHT = 0.10
EXAMPLE_RATE = 0.02
CONTRACT_UNIT = 10000


def to_ticks(values: pd.Series | np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(values, dtype=float) * 10000).astype(np.int64)


def fmt_share(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.4f}"


def fmt_contract(yuan_per_share: float) -> str:
    if yuan_per_share is None or not np.isfinite(yuan_per_share):
        return "—"
    yuan = yuan_per_share * CONTRACT_UNIT
    if abs(yuan - round(yuan)) < 1e-6:
        return f"{yuan:.0f}"
    return f"{yuan:.1f}"


def fmt_pct(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value * 100:.1f}%"


def fmt_int(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.0f}"


def quantile_text(series: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if values.size == 0:
        return {}
    points = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "n": float(values.size),
        "mean": float(values.mean()),
        "p05": float(points[0]),
        "p25": float(points[1]),
        "p50": float(points[2]),
        "p75": float(points[3]),
        "p95": float(points[4]),
    }


def add_table(lines: list[str], headers: list[str], rows: list[list[str]]) -> None:
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")


def tenor_bucket(tau: float) -> str:
    if tau is None or (isinstance(tau, float) and math.isnan(tau)):
        return "存续"
    tau = int(tau)
    if tau <= 0:
        return "0"
    if tau <= 5:
        return "1–5"
    if tau <= 20:
        return "6–20"
    if tau <= 60:
        return "21–60"
    return "61+"


BUCKETS = ["0", "1–5", "6–20", "21–60", "61+", "存续"]


def year_basis(expiry: str, full_year_days: dict[int, int]) -> int:
    year = int(expiry[:4])
    return full_year_days.get(year, 242)


def load() -> dict:
    contracts = pd.read_csv(
        ROOT / UNDERLYING / "contracts.csv",
        usecols=["合约编码", "类型", "行权价", "到期月份", "到期日", "行权交收日", "存续状态"],
    )
    bars = pd.read_csv(
        ROOT / UNDERLYING / "daily_bars.csv",
        usecols=["合约编码", "日期", "收盘", "成交量"],
    )
    underlying = pd.read_csv(
        ROOT / UNDERLYING / "underlying_daily.csv",
        usecols=["日期", "收盘"],
    ).rename(columns={"收盘": "S"})
    trading_days = pd.read_csv(ROOT / "trading_days.csv")["date"].astype(str).tolist()

    contracts["合约编码"] = contracts["合约编码"].astype(np.int64)
    bars["合约编码"] = bars["合约编码"].astype(np.int64)
    contracts["k"] = np.rint(contracts["行权价"].astype(float) * 1000).astype(np.int64)
    expired = contracts["存续状态"].eq("已到期")
    contracts["expiry"] = np.where(expired, contracts["行权交收日"], contracts["到期日"])
    contracts["expiry"] = contracts["expiry"].astype(str)

    expired_expiries = sorted(contracts.loc[expired, "expiry"].unique())
    live_expiries = sorted(contracts.loc[~expired, "expiry"].unique())
    weekdays = {datetime.strptime(day, "%Y-%m-%d").weekday() for day in expired_expiries}
    live_weekdays = {datetime.strptime(day, "%Y-%m-%d").weekday() for day in live_expiries}
    if weekdays != {2} or live_weekdays != {2}:
        raise RuntimeError(f"到期日不是星期三: 已到期 {weekdays}, 存续 {live_weekdays}")

    calendar_set = set(trading_days)
    missing_expired = [day for day in expired_expiries if day not in calendar_set]
    if missing_expired:
        raise RuntimeError(f"已到期星期三不在交易日里: {missing_expired[:5]}")

    bars["日期"] = bars["日期"].astype(str)
    bars["收盘"] = bars["收盘"].astype(float).round(4)
    bars["成交量"] = bars["成交量"].astype(float)
    underlying["日期"] = underlying["日期"].astype(str)
    underlying["S"] = underlying["S"].astype(float).round(4)
    spot = dict(zip(underlying["日期"], underlying["S"]))

    merged = bars.merge(
        contracts[["合约编码", "类型", "k", "expiry", "到期日", "存续状态"]],
        on="合约编码",
        how="left",
    )
    if merged["expiry"].isna().any():
        raise RuntimeError("有日线对不上合约")
    after_expiry = int((merged["日期"] > merged["expiry"]).sum())
    merged = merged.loc[merged["日期"].isin(calendar_set) & merged["日期"].le(merged["expiry"])].copy()

    file_expiry_volume = bars.merge(
        contracts.loc[expired, ["合约编码", "到期日", "expiry"]],
        on="合约编码",
        how="inner",
    )
    wednesday = file_expiry_volume.loc[file_expiry_volume["日期"].eq(file_expiry_volume["expiry"]), "成交量"]

    calls = merged.loc[merged["类型"].eq("认购"), ["日期", "expiry", "k", "收盘", "成交量"]].rename(
        columns={"收盘": "C", "成交量": "vc"}
    )
    puts = merged.loc[merged["类型"].eq("认沽"), ["日期", "expiry", "k", "收盘", "成交量"]].rename(
        columns={"收盘": "P", "成交量": "vp"}
    )
    paired = calls.merge(puts, on=["日期", "expiry", "k"], how="outer", indicator=True)
    pair_counts = paired["_merge"].value_counts().to_dict()
    pair = paired.loc[paired["_merge"].eq("both")].drop(columns="_merge")
    pair = pair.merge(underlying, left_on="日期", right_on="日期", how="left")
    missing_spot = int(pair["S"].isna().sum())
    pair = pair.dropna(subset=["S"]).copy()
    if pair.duplicated(["日期", "expiry", "k"]).any():
        raise RuntimeError("同一天、同一到期日、同一行权价有重复配对")

    day_index = {day: index for index, day in enumerate(trading_days)}
    pair["tau"] = [day_index[exp] - day_index[day] if exp in day_index else np.nan for day, exp in zip(pair["日期"], pair["expiry"])]
    pair["year"] = pair["expiry"].str.slice(0, 4).astype(int)
    pair["K"] = pair["k"] / 1000
    pair["raw"] = (pair["C"] - pair["P"] - (pair["S"] - pair["K"])).astype(float)
    pair["dist"] = (pair["K"] - pair["S"]).abs()
    pair["liquid"] = pair["vc"].ge(VOL_MIN) & pair["vp"].ge(VOL_MIN)
    pair["call_ticks"] = to_ticks(pair["C"])
    pair["put_ticks"] = to_ticks(pair["P"])
    pair["raw_ticks"] = to_ticks(pair["raw"])
    pair["intrinsic_c"] = np.maximum(pair["S"] - pair["K"], 0)
    pair["intrinsic_p"] = np.maximum(pair["K"] - pair["S"], 0)
    pair["gap_c"] = pair["C"] - pair["intrinsic_c"]
    pair["gap_p"] = pair["P"] - pair["intrinsic_p"]

    year_counts = underlying["日期"].str.slice(0, 4).value_counts().to_dict()
    full_year_days = {}
    for year, count in year_counts.items():
        if int(year) in (2024, 2025):
            full_year_days[int(year)] = int(count)

    return {
        "trading_days": trading_days,
        "day_index": day_index,
        "spot": spot,
        "pair": pair,
        "pair_counts": pair_counts,
        "after_expiry": after_expiry,
        "wednesday_volume_median": float(wednesday.median()) if len(wednesday) else np.nan,
        "wednesday_rows": int(len(wednesday)),
        "expired_contracts": int(expired.sum()),
        "live_contracts": int((~expired).sum()),
        "expired_expiries": expired_expiries,
        "live_expiries": live_expiries,
        "missing_spot": missing_spot,
        "full_year_days": full_year_days,
        "window": (trading_days[0], trading_days[-1], len(trading_days)),
        "underlying_min": float(underlying["S"].min()),
        "underlying_max": float(underlying["S"].max()),
    }


def build_structures(pair: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_cols = ["日期", "expiry", "k", "C", "P", "vc", "vp"]
    meta_cols = ["日期", "expiry", "tau", "S", "year", "k", "C", "P", "vc", "vp"]
    base = pair[base_cols]
    meta = pair[meta_cols]

    left = base.rename(columns={"k": "k_lo", "C": "C_lo", "P": "P_lo", "vc": "vc_lo", "vp": "vp_lo"})
    right = meta.rename(columns={"k": "k_hi", "C": "C_hi", "P": "P_hi", "vc": "vc_hi", "vp": "vp_hi"})
    right["k_lo"] = right["k_hi"] - 50
    box = left.merge(right, on=["日期", "expiry", "k_lo"], how="inner")
    if not (box["k_hi"] - box["k_lo"]).eq(50).all():
        raise RuntimeError("盒式行权价间距不是 0.05")
    box["price"] = (box["C_lo"] - box["C_hi"] - box["P_lo"] + box["P_hi"]).round(4)
    box["ticks"] = to_ticks(box["price"])
    box["vmin"] = box[["vc_lo", "vp_lo", "vc_hi", "vp_hi"]].min(axis=1)
    box["span"] = np.maximum((box["k_lo"] / 1000 - box["S"]).abs(), (box["k_hi"] / 1000 - box["S"]).abs())
    box["instrument"] = box["k_lo"].astype(str)
    box["penny"] = (
        box[["C_lo", "C_hi", "P_lo", "P_hi"]].le(TICK).any(axis=1)
    )

    low = base.rename(columns={"k": "k_lo", "C": "C_lo", "P": "P_lo", "vc": "vc_lo", "vp": "vp_lo"})
    low["k_mid"] = low["k_lo"] + 50
    mid = meta.rename(columns={"k": "k_mid", "C": "C_mid", "P": "P_mid", "vc": "vc_mid", "vp": "vp_mid"})
    high = base.rename(columns={"k": "k_hi", "C": "C_hi", "P": "P_hi", "vc": "vc_hi", "vp": "vp_hi"})
    high["k_mid"] = high["k_hi"] - 50
    fly = low.merge(mid, on=["日期", "expiry", "k_mid"], how="inner").merge(
        high, on=["日期", "expiry", "k_mid"], how="inner"
    )
    if not ((fly["k_mid"] - fly["k_lo"]).eq(50) & (fly["k_hi"] - fly["k_mid"]).eq(50)).all():
        raise RuntimeError("蝶式行权价间距不是 0.05")
    fly["bc"] = (fly["C_lo"] - 2 * fly["C_mid"] + fly["C_hi"]).round(4)
    fly["bp"] = (fly["P_lo"] - 2 * fly["P_mid"] + fly["P_hi"]).round(4)
    fly["ticks_c"] = to_ticks(fly["bc"])
    fly["ticks_p"] = to_ticks(fly["bp"])
    fly["diff_ticks"] = fly["ticks_c"] - fly["ticks_p"]
    fly["vmin_c"] = fly[["vc_lo", "vc_mid", "vc_hi"]].min(axis=1)
    fly["vmin_p"] = fly[["vp_lo", "vp_mid", "vp_hi"]].min(axis=1)
    fly["span"] = np.maximum.reduce(
        [
            (fly["k_lo"] / 1000 - fly["S"]).abs(),
            (fly["k_mid"] / 1000 - fly["S"]).abs(),
            (fly["k_hi"] / 1000 - fly["S"]).abs(),
        ]
    )
    fly["penny_c"] = fly[["C_lo", "C_mid", "C_hi"]].le(TICK).any(axis=1)
    fly["penny_p"] = fly[["P_lo", "P_mid", "P_hi"]].le(TICK).any(axis=1)
    return box, fly


def nearest_liquid(pair: pd.DataFrame) -> pd.DataFrame:
    liquid = pair.loc[pair["liquid"]].sort_values(["日期", "expiry", "dist", "k"])
    return liquid.groupby(["日期", "expiry"], as_index=False).head(1).copy()


def fit_parity(pair: pd.DataFrame, full_year_days: dict[int, int]) -> pd.DataFrame:
    rows = []
    usable = pair.loc[pair["liquid"] & pair["dist"].le(0.30)]
    for (date, expiry), group in usable.groupby(["日期", "expiry"], sort=False):
        if len(group) < 5:
            continue
        strike = group["K"].to_numpy(dtype=float)
        residual = group["raw"].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(group)), strike])
        slope, _, _, _ = np.linalg.lstsq(design, residual, rcond=None)
        fitted = design @ slope
        error = residual - fitted
        ss_res = float(np.sum(error**2))
        ss_tot = float(np.sum((residual - residual.mean()) ** 2))
        tau = float(group["tau"].iloc[0]) if pd.notna(group["tau"].iloc[0]) else np.nan
        implied = np.nan
        if np.isfinite(tau) and tau >= 21 and 0 < slope[1] < 0.5:
            tenor = tau / year_basis(str(expiry), full_year_days)
            if tenor > 0 and slope[1] < 1:
                implied = -math.log(1 - slope[1]) / tenor
        rows.append(
            {
                "日期": date,
                "expiry": expiry,
                "tau": tau,
                "n": len(group),
                "a": float(slope[0]),
                "b": float(slope[1]),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "median_abs": float(np.median(np.abs(error))),
                "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
                "implied_r": implied,
                "bucket": tenor_bucket(tau),
            }
        )
    return pd.DataFrame(rows)


def outside_mask(ticks: pd.Series, buffer: int) -> pd.Series:
    if buffer <= 0:
        return ticks.lt(0) | ticks.gt(WIDTH_TICKS)
    return ticks.le(-buffer) | ticks.ge(WIDTH_TICKS + buffer)


def rate_row(name: str, ticks: pd.Series, mask: pd.Series, penny: pd.Series | None = None) -> list[str]:
    subset = ticks.loc[mask]
    count = int(mask.sum())
    if count == 0:
        return [name, "0", "—", "—", "—", "—"]
    hard = outside_mask(subset, 0)
    buffered = outside_mask(subset, BUFFER_TICKS)
    penny_share = "—"
    if penny is not None and int(hard.sum()):
        penny_share = fmt_pct(float(penny.loc[mask].loc[hard].mean()))
    return [
        name,
        f"{count}",
        fmt_pct(float(hard.mean())),
        fmt_pct(float(buffered.mean())),
        fmt_int(float(hard.sum())),
        penny_share,
    ]


def fly_side_frame(fly: pd.DataFrame) -> pd.DataFrame:
    common = fly[["日期", "expiry", "tau", "S", "year", "k_mid", "span"]].copy()
    common["center"] = common["k_mid"].astype(str)
    call = common.copy()
    call["instrument"] = call["center"] + "|C"
    call["price"] = fly["bc"].to_numpy()
    call["ticks"] = fly["ticks_c"].to_numpy()
    call["vmin"] = fly["vmin_c"].to_numpy()
    call["penny"] = fly["penny_c"].to_numpy()
    put = common.copy()
    put["instrument"] = put["center"] + "|P"
    put["price"] = fly["bp"].to_numpy()
    put["ticks"] = fly["ticks_p"].to_numpy()
    put["vmin"] = fly["vmin_p"].to_numpy()
    put["penny"] = fly["penny_p"].to_numpy()
    return pd.concat([call, put], ignore_index=True)


def attach_book_flags(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["breach"] = 0.0
    below = out["ticks"] < 0
    above = out["ticks"] > WIDTH_TICKS
    out.loc[below, "breach"] = -out.loc[below, "price"]
    out.loc[above, "breach"] = out.loc[above, "price"] - WIDTH
    out["trade"] = np.where(below, "buy", np.where(above, "sell", ""))
    liquid = out["vmin"] >= VOL_MIN
    off_expiry = out["tau"].isna() | out["tau"].ge(1)
    buffered = out["ticks"].pipe(lambda series: outside_mask(series, BUFFER_TICKS))
    wide = out["ticks"].ge(WIDTH_TICKS + 20) | out["ticks"].le(-20)
    out["qualify_near"] = liquid & off_expiry & out["span"].le(NEAR) & out["breach"].gt(0) & buffered
    out["qualify_near_hard"] = liquid & off_expiry & out["span"].le(NEAR) & out["breach"].gt(0)
    out["qualify_near_20"] = liquid & off_expiry & out["span"].le(NEAR) & wide
    out["qualify_tight"] = liquid & off_expiry & out["span"].le(TIGHT) & out["breach"].gt(0) & buffered
    out["qualify_wing"] = liquid & off_expiry & out["span"].gt(NEAR) & out["breach"].gt(0) & buffered
    return out


def walk_book(
    frame: pd.DataFrame,
    group_cols: list[str],
    qualify_col: str,
    trading_days: list[str],
    day_index: dict[str, int],
    spot: dict[str, float],
    kind: str,
) -> list[dict]:
    episodes = []
    for _, group in frame.groupby(group_cols, sort=False):
        expiry = str(group["expiry"].iloc[0])
        if expiry not in day_index:
            continue
        by_date: dict[str, pd.DataFrame] = {date: day for date, day in group.groupby("日期", sort=False)}
        first = day_index[group["日期"].min()]
        last = day_index[expiry]
        holding = None
        for index in range(first, last + 1):
            date = trading_days[index]
            tau = last - index
            day = by_date.get(date)
            if holding is None:
                if tau == 0 or day is None or qualify_col not in day:
                    continue
                candidates = day.loc[day[qualify_col]]
                if candidates.empty:
                    continue
                row = candidates.sort_values(["breach", "instrument"], ascending=[False, True]).iloc[0]
                holding = {
                    "kind": kind,
                    "expiry": expiry,
                    "instrument": str(row["instrument"]),
                    "entry_date": date,
                    "entry_tau": int(tau),
                    "entry": float(row["price"]),
                    "trade": str(row["trade"]),
                    "breach": float(row["breach"]),
                    "mtm_min": 0.0,
                    "marks": 1,
                    "inside_mtm": None,
                    "inside_date": None,
                    "expiry_close_mtm": None,
                    "span": float(row["span"]),
                }
                continue
            if day is not None:
                quote = day.loc[day["instrument"].eq(holding["instrument"])]
                if not quote.empty:
                    price = float(quote["price"].iloc[0])
                    if holding["trade"] == "buy":
                        mark = price - holding["entry"]
                    else:
                        mark = holding["entry"] - price
                    holding["marks"] += 1
                    holding["mtm_min"] = min(holding["mtm_min"], mark)
                    price_ticks = int(quote["ticks"].iloc[0])
                    back_inside = -BUFFER_TICKS <= price_ticks <= WIDTH_TICKS + BUFFER_TICKS
                    if holding["inside_mtm"] is None and back_inside:
                        holding["inside_mtm"] = mark
                        holding["inside_date"] = date
                    if tau == 0:
                        holding["expiry_close_mtm"] = mark
            if tau == 0:
                underlying = spot.get(expiry, np.nan)
                holding["payoff"] = terminal_payoff(kind, holding["instrument"], underlying)
                if np.isfinite(holding["payoff"]):
                    if holding["trade"] == "buy":
                        holding["locked"] = holding["payoff"] - holding["entry"]
                    else:
                        holding["locked"] = holding["entry"] - holding["payoff"]
                else:
                    holding["locked"] = np.nan
                holding["status"] = "expired"
                episodes.append(holding)
                holding = None
        if holding is not None:
            holding["payoff"] = np.nan
            holding["locked"] = np.nan
            holding["status"] = "open"
            episodes.append(holding)
    return episodes


def terminal_payoff(kind: str, instrument: str, underlying: float) -> float:
    if kind == "box":
        return WIDTH
    if not np.isfinite(underlying):
        return np.nan
    strike = int(instrument.split("|")[0]) / 1000
    low = underlying - (strike - WIDTH)
    mid = underlying - strike
    high = underlying - (strike + WIDTH)
    return max(low, 0) - 2 * max(mid, 0) + max(high, 0)


def book_summary(episodes: list[dict]) -> dict:
    if not episodes:
        return {"n": 0}
    locked = np.array([item["locked"] for item in episodes], dtype=float)
    adverse = np.array([item["mtm_min"] for item in episodes], dtype=float)
    breach = np.array([item["breach"] for item in episodes], dtype=float)
    payoff = np.array([item.get("payoff", np.nan) for item in episodes], dtype=float)
    inside = [item["inside_mtm"] for item in episodes if item["inside_mtm"] is not None]
    close_gap = []
    for item in episodes:
        if item["expiry_close_mtm"] is None or not np.isfinite(item.get("locked", np.nan)):
            continue
        close_gap.append(item["expiry_close_mtm"] - item["locked"])
    entry_tau = np.array([item["entry_tau"] for item in episodes], dtype=float)
    return {
        "n": len(episodes),
        "open": sum(item["status"] == "open" for item in episodes),
        "breach": quantile_text(pd.Series(breach)),
        "adverse": quantile_text(pd.Series(adverse)),
        "locked": quantile_text(pd.Series(locked)),
        "payoff": quantile_text(pd.Series(payoff)),
        "inside_n": len(inside),
        "inside": quantile_text(pd.Series(inside, dtype=float)),
        "close_gap": quantile_text(pd.Series(close_gap, dtype=float)),
        "entry_tau_median": float(np.median(entry_tau)),
        "worst": min(episodes, key=lambda item: item["mtm_min"]),
        "largest": max(episodes, key=lambda item: item["breach"]),
        "buy_n": sum(item["trade"] == "buy" for item in episodes),
        "sell_n": sum(item["trade"] == "sell" for item in episodes),
        "payoff_zero": int(np.sum(np.isfinite(payoff) & (to_ticks(payoff) <= 0))),
        "marks_median": float(np.median([item["marks"] for item in episodes])),
    }


def describe_instrument(kind: str, instrument: str) -> str:
    if kind == "box":
        strike = int(instrument) / 1000
        return f"{strike:.3f}/{strike + WIDTH:.3f} 盒"
    strike_text, side = instrument.split("|")
    strike = int(strike_text) / 1000
    name = "认购蝶" if side == "C" else "认沽蝶"
    return f"{strike:.3f} {name}"


def mask_phrase(frame: pd.DataFrame, span_limit: float | None, liquid: bool, off_expiry: bool) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    if span_limit is not None:
        mask &= frame["span"].le(span_limit)
    if liquid:
        mask &= frame["vmin"].ge(VOL_MIN)
    if off_expiry:
        mask &= frame["tau"].isna() | frame["tau"].ge(1)
    return mask


def distribution_rows(frame: pd.DataFrame, value_col: str, bucket_col: str = "bucket") -> list[list[str]]:
    rows = []
    for bucket in BUCKETS:
        subset = frame.loc[frame[bucket_col].eq(bucket), value_col]
        stats = quantile_text(subset)
        if not stats:
            continue
        rows.append(
            [
                bucket,
                fmt_int(stats["n"]),
                fmt_share(stats["p50"]),
                fmt_contract(stats["p50"]),
                fmt_share(stats["p05"]),
                fmt_share(stats["p95"]),
            ]
        )
    return rows


def calendar_check(pair: pd.DataFrame) -> dict[str, float]:
    liquid = pair.loc[pair["liquid"], ["日期", "expiry", "k", "C", "P", "tau"]].copy()
    liquid = liquid.loc[liquid["tau"].isna() | liquid["tau"].ge(1)]
    out = {}
    for name, column in (("认购", "C"), ("认沽", "P")):
        ordered = liquid.sort_values(["日期", "k", "expiry"])
        previous = ordered.groupby(["日期", "k"], sort=False)[column].shift(1)
        current = ordered[column]
        comparable = previous.notna()
        negative = comparable & current.add(BUFFER_TICKS * TICK).lt(previous)
        out[name] = {
            "n": int(comparable.sum()),
            "negative": int(negative.sum()),
            "share": float(negative.sum() / comparable.sum()) if comparable.sum() else np.nan,
        }
    return out


def render(context: dict) -> str:
    lines: list[str] = []
    window_start, window_end, window_days = context["window"]
    near = context["nearest"]
    near["bucket"] = near["tau"].map(tenor_bucket)
    box = context["box"]
    fly = context["fly"]
    reg = context["reg"]
    lines.append("# 策略 5　平价与排序的收盘回测（588000）")
    lines.append("")
    lines.append(
        f"样本是 {window_start} 至 {window_end} 的 {window_days} 个交易日，标的收盘价从 {context['underlying_min']:.3f} 到 {context['underlying_max']:.3f}。"
        "蝶式和盒式只用同一到期日、间距 0.05 元的期权收盘价。平价另外用了 588000 的收盘价。"
        "分红现值和融资利率没有采集，平价残差里仍含着这两项。买卖价、手续费、保证金、融券费和申赎状态也没有，下面的持有路径是收盘价盯市，不是可成交利润。"
    )
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.extend(context["conclusion"])
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append("价格单位是元/份。一张合约是 10000 份，表里的元/张等于元/份乘以 10000。期权最小报价单位是 0.0001 元/份，合 1 元/张。")
    lines.append("")
    lines.append("平价残差定义为 (C − P) − (S − K)。平价成立时，它等于 −PV(div) + K (1 − e^{−rT})。本库没有 PV(div) 和 r，所以不把这个残差当成转换或反转的入场。")
    lines.append("")
    lines.append("盒价是 C(K) − C(K+0.05) − P(K) + P(K+0.05)。认购蝶价是 C(K−0.05) − 2C(K) + C(K+0.05)，认沽蝶用同一组行权价。欧式平价下，认购蝶价减认沽蝶价应为 0，这一项不需要标的、分红或融资。")
    lines.append("")
    lines.append(
        "利率不为负时，盒价和蝶价应落在 0 与 0.05 之间。折现后的上界是 e^{−rT} × 0.05，比 0.05 更紧。"
        "r 没有采集，回测不假设一个利率去收紧上界，只把小于 0 或大于 0.05 的收盘价记为排序破坏。"
        "策略文档里 20 个交易日、2% 的演算只拿来对照残差的量级，不参与入场。"
    )
    lines.append("")
    if context["after_expiry"] == 0:
        after_expiry_text = "这个星期三之后没有日线。"
    else:
        after_expiry_text = f"到期日之后另有 {context['after_expiry']} 行日线，没有使用。"
    lines.append(
        f"已到期合约 {context['expired_contracts']} 张，合约表里的到期日是风险指标的最后一条，比到期月的第四个星期三早一个交易日。"
        f"这 {len(context['expired_expiries'])} 个星期三都在交易日列表里，当天日线的成交量中位数是 {context['wednesday_volume_median']:.0f} 张。"
        f"回测把这个星期三当作到期日，并把当天的收盘价留在样本里。{after_expiry_text}"
        f"存续合约 {context['live_contracts']} 张，共 {len(context['live_expiries'])} 个到期日（{'、'.join(context['live_expiries'])}），使用合约表里的官方到期日。"
        "这四个到期日还没有走完，只进入频率，不进入持有到期的账本。"
    )
    lines.append("")
    if context["missing_spot"] == 0:
        spot_text = "这些配对都有标的收盘价。"
    else:
        spot_text = f"配对后缺少标的收盘价的有 {context['missing_spot']} 行。"
    lines.append(
        f"认购和认沽能配成对的行权价有 {context['pair_counts'].get('both', 0)} 个，只有认购的有 {context['pair_counts'].get('left_only', 0)} 个，只有认沽的有 {context['pair_counts'].get('right_only', 0)} 个。"
        f"{spot_text}"
        f"同一天、同一到期日的成对行权价中位数是 {context['strikes_per_chain']:.0f} 档。"
        "相邻档才能组成盒，连续三档才能组成蝶。成交量筛选是结构里每一腿都不低于 100 张。近端是结构里每个行权价离当天标的收盘价都不超过 0.20 元，更紧的一档对照用 0.10 元。"
    )
    lines.append("")
    lines.append(
        f"年化对照的分母：2024 年 {context['full_year_days'].get(2024, 242)} 个交易日，2025 年 {context['full_year_days'].get(2025, 242)} 个。"
        "2023 和 2026 在本库里不是完整自然年，分母用 242。这个比例只用于平价截面斜率的年化和 2% 对照项。"
    )
    lines.append("")
    lines.append("## 平价")
    lines.append("")
    lines.append(
        "最近行权价指当天该到期日上，认购和认沽成交量都不少于 100 张、且离标的收盘价最近的一档。距离相同时取较低的行权价。"
        f"这样的到期日—交易日有 {len(near)} 个，覆盖全部到期日—交易日的 {fmt_pct(context['nearest_coverage'])}。"
    )
    lines.append("")
    lines.append("残差按剩余交易日分组。2% 对照项是同一行的 K (1 − e^{−0.02 × τ/年交易日})，再取组内中位数。它不是采集到的融资，也没有扣除分红。存续合约的期限用工作日除以 242，没有再扣节假日。")
    lines.append("")
    add_table(
        lines,
        ["剩余交易日", "个数", "残差中位数（元/份）", "残差中位数（元/张）", "2% 对照中位数（元/张）", "残差减对照（元/张）"],
        context["parity_rows"],
    )
    lines.append(
        "策略文档的演算是平值、20 个交易日、利率 2%、没有已公告分红时，融资项大约 0.00165 元/份，合 16.5 元/张。"
        f"6–20 个交易日这一组的最近档残差中位数是 {context['parity_mid_text']}。"
        "残差减对照之后还剩的部分，同时含着分红现值和真实融资与 2% 的差别，回测没有把这两样拆开。"
    )
    lines.append("")
    lines.append(
        "同一天、同一到期日，用离现货不超过 0.30 元、两边成交量不少于 100 张、至少五个行权价的截面，做 raw = a + b K 的最小二乘。"
        "a 占公式里 −PV(div) 的位置，b 占 1 − e^{−rT} 的位置。这是收盘价里的形状，不是公告分红，也不是融资报价。"
        "剩余交易日不到 21 天时，K 乘上融资项通常到不了一个最小报价单位，表里不读年化斜率。"
    )
    lines.append("")
    add_table(
        lines,
        ["剩余交易日", "回归个数", "截距中位数（元/份）", "斜率中位数", "斜率年化中位数", "RMSE 中位数（元/份）", "R² 中位数"],
        context["reg_rows"],
    )
    lines.append(context["reg_sentence"])
    lines.append("")
    lines.append(
        "到期日当天，若两腿收盘价等于同一标的收盘价下的内在价值，平价残差应为 0。这一条不再依赖融资和分红。"
        "下表只用到期日、且两边成交量不少于 100 张的配对。"
    )
    lines.append("")
    add_table(
        lines,
        ["项目", "个数", "中位数（元/份）", "中位数（元/张）", "绝对值在 4 元/张以内"],
        context["expiry_rows"],
    )
    lines.append(context["expiry_sentence"])
    lines.append("")
    lines.append("## 盒式")
    lines.append("")
    lines.append("每个盒子用同一到期日的两个相邻行权价、四张合约的收盘价。标的价格和分红会从平价里消掉，所以盒子不读取标的价，近端筛选才用标的价。")
    lines.append("")
    add_table(
        lines,
        ["样本", "个数", "越出 [0, 0.05]", "越过四档报价单位", "越出个数", "越出样本中含 0.0001 收盘价"],
        context["box_rate_rows"],
    )
    lines.append("四档报价单位是 0.0004 元/份，合 4 元/张。盒价刚好等于 0 或 0.05 不算越出。")
    lines.append("")
    lines.append(context["box_direction_sentence"])
    lines.append("")
    lines.append("下表是近端、四腿成交量不少于 100 张、且不是到期日的盒价减 0.05。负数表示盒价低于未折现宽度。近端样本里这个差没有负到把盒价打到 0 以下。")
    lines.append("")
    add_table(
        lines,
        ["剩余交易日", "个数", "中位数（元/份）", "中位数（元/张）", "5% 分位（元/份）", "95% 分位（元/份）"],
        context["box_gap_rows"],
    )
    lines.append("## 蝶式")
    lines.append("")
    lines.append("每个蝶用同一到期日连续三个 0.05 元行权价。认购和认沽分开统计。两边同时越界指两边都低于 0，或都高于 0.05。")
    lines.append("")
    add_table(
        lines,
        ["样本", "个数", "越出 [0, 0.05]", "越过四档报价单位", "越出个数", "越出样本中含 0.0001 收盘价"],
        context["fly_rate_rows"],
    )
    lines.append("认购蝶价减认沽蝶价在平价下应为 0。这项检验不使用标的、分红和融资。")
    lines.append("")
    add_table(
        lines,
        ["样本", "个数", "差额中位数（元/张）", "5% 分位（元/张）", "95% 分位（元/张）", "绝对值不超过 4 元/张"],
        context["fly_diff_rows"],
    )
    lines.append(context["fly_diff_sentence"])
    lines.append("")
    lines.append(context["fly_side_sentence"])
    lines.append("")
    lines.append("近端、三腿成交量不少于 100 张、且不是到期日的蝶价本身：")
    lines.append("")
    add_table(
        lines,
        ["剩余交易日", "个数", "中位数（元/份）", "中位数（元/张）", "5% 分位（元/份）", "95% 分位（元/份）"],
        context["fly_level_rows"],
    )
    lines.append("## 越界之后的收盘价路径")
    lines.append("")
    lines.append(
        "账本只在到期日以外开仓，只统计已经走完的到期月。每一腿成交量不少于 100 张。"
        "盒式的主规则是收盘价高出 0.05 或低于 0 至少 4 元，另有一档把门槛放到 20 元。"
        "蝶式的主规则是认购和认沽同时低于 0 至少 4 元。单边越过边界的账本对照用，不把它当成已经确认的负概率。"
        "每个已到期月份同时只持有一只近端结构，当天取越界金额最大的一档。"
        "入场价是当天的组合收盘价。之后用仍能配齐的收盘价盯市，直到该星期三。"
        "买入低于 0 的结构时，盯市等于后来的组合价减入场价；卖出高于 0.05 的结构时方向相反。"
        "最不利盯市是持有期内这些盯市的最小值，入场当天记为 0。"
    )
    lines.append("")
    lines.append(
        "盒式持有到到期的合约赔付是宽度 0.05，与标的路径无关。因此盒式的到期差额在入场时就已经由入场价决定，符号也由入场条件决定。"
        "蝶式到期赔付落在 0 和 0.05 之间，具体数值用到期日标的收盘价计算，下界同样在入场时就定了。"
        "这两列用来看越界有多大，不累加成收益。路径里新的内容是：收盘价在到期前会不会回到界内，以及中间最坏的收盘盯市有多深。"
        "没有保证金数据，回测不模拟强平，最不利盯市只是「若在那个收盘价了结」的标记。"
    )
    lines.append("")
    add_table(
        lines,
        ["账本", "笔数", "买入/卖出", "入场越界中位数（元/张）", "最不利盯市中位数（元/张）", "最不利 5%（元/张）", "回到界内", "回到当天中位数（元/张）", "到期差额中位数（元/张）"],
        context["book_rows"],
    )
    lines.extend(context["book_notes"])
    lines.append("")
    lines.append("## 日历价差")
    lines.append("")
    lines.append(
        "同一行权价上，把当天有报价的到期日按先后排好，只比较相邻的两个。成交量两边都不少于 100 张，并且都不是到期日。"
        f"认购里，远月收盘价比近月至少低四个最小报价单位的有 {context['calendar']['认购']['negative']} / {context['calendar']['认购']['n']}（{fmt_pct(context['calendar']['认购']['share'])}）。"
        f"认沽是 {context['calendar']['认沽']['negative']} / {context['calendar']['认沽']['n']}（{fmt_pct(context['calendar']['认沽']['share'])}）。"
        "欧式合约在有分红和融资时，远月不一定更贵。这两项没有采集，这里只计数，不开仓。"
    )
    lines.append("")
    lines.append("## 这次没有做成的交易")
    lines.append("")
    lines.append("转换和反转没有建仓。平价残差的水平项就是未采集的分红现值和融资折现，扣不掉之前不能判断锁定收益。截面回归剩下的残差，经济内容已经进了盒式和蝶式。")
    lines.append("")
    lines.append("入场条件里的买卖价、佣金、经手费、维持保证金、融券费、申购赎回和成分股涨跌停，本库都没有。收盘价越过排序边界，只说明这组收盘价彼此对不齐，不说明当时能够按这个价格成交四条腿。")
    lines.append("")
    lines.append("复现命令是 `python3 scripts/backtest_strategy5_parity.py`。数据目录是 `data/sse_option_daily/588000/`。")
    lines.append("")
    return "\n".join(lines)


def conclusion_lines(stats: dict) -> list[str]:
    lines = [
        (
            f"近端、每腿不少于 100 张、且不是到期日的盒子{stats['box_zero_text']}。"
            f"盒价相对 0.05 的中位数是 {stats['box_gap_median']} 元/张。"
            f"高于 0.05 的占 {stats['box_above']}，其中至少高出 4 元的占 {stats['box_above_4']}；"
            f"至少低于宽度 4 元、但仍然大于 0 的占 {stats['box_below_width_4']}。"
            "上界被越过，是因为收盘价的中心贴着未折现宽度，上下几十元的起伏就会穿过去。"
        ),
        "",
        (
            f"同一筛选下，认购蝶越出 [0, 0.05] 的比例是 {stats['call_near_hard']}，认沽蝶是 {stats['put_near_hard']}。"
            f"{stats['rich_text']}"
            f"两边同时低于 0 的占 {stats['both_neg']}，同时至少低 4 元的占 {stats['both_neg_4']}。"
            f"单边至少低 4 元、另一边仍大于 0 的有 {stats['opposite']} 个。"
            f"认购蝶减认沽蝶的中位数是 {stats['diff_median']} 元/张，{stats['diff_within']} 落在 ±4 元以内，5% 分位是 {stats['diff_p05']} 元/张，95% 分位是 {stats['diff_p95']} 元/张。"
        ),
        "",
        (
            f"最近档平价残差在 6–20 个交易日的中位数是 {stats['parity_mid']} 元/张。"
            f"同一行按 2% 算出的融资项中位数是 {stats['parity_mid_benchmark']} 元/张。这个 2% 来自策略文档的演算，不是采集到的融资利率，分红也没有减。"
            f"剩余期限不少于 21 个交易日时，截面斜率的年化中位数大约是 {stats['implied_r_text']}，截距为负。"
            f"回归残差的 RMSE 中位数是 {stats['rmse']} 元/张。"
            f"到期日残差中位数是 {stats['expiry_median']} 元/张，绝对值在 4 元以内的只有 {stats['expiry_within']}。"
            "残差的水平留在分红和融资的位置上，没有用来做转换或反转。"
        ),
        "",
        stats["book_conclusion"],
    ]
    return lines


def build_parity_rows(nearest: pd.DataFrame, full_year_days: dict[int, int]) -> list[list[str]]:
    rows = []
    work = nearest.copy()
    missing = work["tau"].isna().to_numpy()
    bus = np.full(len(work), np.nan)
    if missing.any():
        bus[missing] = np.busday_count(
            work.loc[missing, "日期"].to_numpy().astype("datetime64[D]"),
            work.loc[missing, "expiry"].to_numpy().astype("datetime64[D]"),
        )
    tenor = []
    for tau, expiry, bus_days in zip(work["tau"], work["expiry"], bus):
        if pd.notna(tau):
            tenor.append(float(tau) / year_basis(str(expiry), full_year_days))
        elif np.isfinite(bus_days):
            tenor.append(float(bus_days) / 242.0)
        else:
            tenor.append(np.nan)
    work["benchmark"] = work["K"] * (1 - np.exp(-EXAMPLE_RATE * np.asarray(tenor, dtype=float)))
    work["bucket"] = work["tau"].map(tenor_bucket)
    for bucket in BUCKETS:
        subset = work.loc[work["bucket"].eq(bucket)]
        if subset.empty:
            continue
        raw = quantile_text(subset["raw"])
        benchmark = quantile_text(subset["benchmark"])
        gap = quantile_text(subset["raw"] - subset["benchmark"])
        rows.append(
            [
                bucket,
                fmt_int(raw["n"]),
                fmt_share(raw["p50"]),
                fmt_contract(raw["p50"]),
                fmt_contract(benchmark.get("p50", np.nan)),
                fmt_contract(gap.get("p50", np.nan)),
            ]
        )
    return rows


def build_reg_rows(reg: pd.DataFrame) -> list[list[str]]:
    rows = []
    if reg.empty:
        return rows
    for bucket in BUCKETS:
        subset = reg.loc[reg["bucket"].eq(bucket)]
        if subset.empty:
            continue
        implied = subset["implied_r"]
        implied_median = float(implied.median()) if implied.notna().any() else np.nan
        if not np.isfinite(implied_median) or abs(implied_median) > 0.5:
            implied_text = "—"
        else:
            implied_text = f"{implied_median * 100:.1f}%"
        rows.append(
            [
                bucket,
                fmt_int(len(subset)),
                fmt_share(float(subset["a"].median())),
                f"{float(subset['b'].median()):.5f}",
                implied_text,
                fmt_share(float(subset["rmse"].median())),
                f"{float(subset['r2'].median()):.2f}",
            ]
        )
    return rows


def build_expiry_rows(pair: pd.DataFrame) -> list[list[str]]:
    expiry = pair.loc[pair["tau"].eq(0) & pair["liquid"]]
    rows = []
    for name, series in (
        ("平价残差", expiry["raw"]),
        ("认购减内在价值", expiry["gap_c"]),
        ("认沽减内在价值", expiry["gap_p"]),
    ):
        stats = quantile_text(series)
        if not stats:
            continue
        within = float(np.mean(np.abs(to_ticks(series)) <= BUFFER_TICKS))
        rows.append([name, fmt_int(stats["n"]), fmt_share(stats["p50"]), fmt_contract(stats["p50"]), fmt_pct(within)])
    return rows


def gap_rows(frame: pd.DataFrame, column: str) -> list[list[str]]:
    work = frame.copy()
    work["bucket"] = work["tau"].map(tenor_bucket)
    return distribution_rows(work, column)


def book_row(name: str, summary: dict) -> list[str]:
    if summary["n"] == 0:
        return [name, "0", "—", "—", "—", "—", "—", "—", "—"]
    inside = f"{summary['inside_n']}/{summary['n']}"
    inside_median = fmt_contract(summary["inside"].get("p50", np.nan)) if summary["inside"] else "—"
    return [
        name,
        str(summary["n"]),
        f"{summary['buy_n']}/{summary['sell_n']}",
        fmt_contract(summary["breach"]["p50"]),
        fmt_contract(summary["adverse"]["p50"]),
        fmt_contract(summary["adverse"]["p05"]),
        inside,
        inside_median,
        fmt_contract(summary["locked"].get("p50", np.nan)),
    ]


def episode_note(title: str, summary: dict) -> list[str]:
    if summary["n"] == 0:
        return [f"{title}没有满足条件的入场。", ""]
    largest = summary["largest"]
    worst = summary["worst"]
    lines = [
        (
            f"{title}共 {summary['n']} 笔，买入下界之外 {summary['buy_n']} 笔，卖出上界之外 {summary['sell_n']} 笔，"
            f"入场时剩余交易日的中位数是 {summary['entry_tau_median']:.0f}。"
            f"最大的一笔是 {largest['entry_date']} 进、{largest['expiry']} 到期的 {describe_instrument(largest['kind'], largest['instrument'])}，"
            f"入场组合价 {largest['entry']:.4f} 元/份，越界 {fmt_contract(largest['breach'])} 元/张，"
            f"最不利盯市 {fmt_contract(largest['mtm_min'])} 元/张，到期差额 {fmt_contract(largest.get('locked', np.nan))} 元/张。"
        ),
        "",
        (
            f"盯市最深的一笔是 {worst['entry_date']} 的 {describe_instrument(worst['kind'], worst['instrument'])}，"
            f"最不利盯市 {fmt_contract(worst['mtm_min'])} 元/张，入场越界 {fmt_contract(worst['breach'])} 元/张。"
        ),
    ]
    if summary["close_gap"]:
        lines.append("")
        lines.append(
            f"有到期日收盘价的笔里，到期日组合收盘价相对合约赔付的差额中位数是 {fmt_contract(summary['close_gap']['p50'])} 元/张。"
        )
    if "蝶" in title and "两边同时" not in title:
        lines.append("")
        lines.append("这组只要求一边越过边界，另一边可以仍在界内。单边收盘价对不齐，记在认购蝶和认沽蝶的差额里。")
    if summary.get("payoff") and summary["kind_is_fly"]:
        lines.append("")
        lines.append(
            f"蝶式到期赔付中位数是 {fmt_contract(summary['payoff']['p50'])} 元/张，其中赔付为 0 的有 {summary['payoff_zero']} 笔。"
        )
    lines.append("")
    return lines


def main() -> None:
    loaded = load()
    pair = loaded["pair"]
    box, fly = build_structures(pair)
    nearest = nearest_liquid(pair)
    reg = fit_parity(pair, loaded["full_year_days"])
    chain_sizes = pair.groupby(["日期", "expiry"]).size()
    box = attach_book_flags(box)
    fly_long = attach_book_flags(fly_side_frame(fly))
    both_flag = fly[["日期", "expiry", "k_mid", "ticks_c", "ticks_p", "vmin_c", "vmin_p", "span", "tau"]].copy()
    both_flag["center"] = both_flag["k_mid"].astype(str)
    both_ready = (
        both_flag["vmin_c"].ge(VOL_MIN)
        & both_flag["vmin_p"].ge(VOL_MIN)
        & (both_flag["tau"].isna() | both_flag["tau"].ge(1))
        & both_flag["span"].le(NEAR)
    )
    both_flag["both_cheap"] = both_ready & both_flag["ticks_c"].le(-BUFFER_TICKS) & both_flag["ticks_p"].le(-BUFFER_TICKS)
    both_flag["both_cheap_20"] = both_ready & both_flag["ticks_c"].le(-20) & both_flag["ticks_p"].le(-20)
    fly_long = fly_long.merge(
        both_flag[["日期", "expiry", "center", "both_cheap", "both_cheap_20"]],
        on=["日期", "expiry", "center"],
        how="left",
    )
    fly_long["qualify_both"] = fly_long["qualify_near"] & fly_long["both_cheap"].fillna(False)
    fly_long["qualify_both_20"] = fly_long["ticks"].le(-20) & fly_long["both_cheap_20"].fillna(False) & fly_long["qualify_near_20"]

    off = box["tau"].isna() | box["tau"].ge(1)
    liquid = box["vmin"].ge(VOL_MIN)
    box_rate_rows = [
        rate_row("全部相邻档", box["ticks"], pd.Series(True, index=box.index), box["penny"]),
        rate_row("四腿成交量≥100", box["ticks"], liquid, box["penny"]),
        rate_row("近端，且成交量≥100，到期日以外", box["ticks"], liquid & off & box["span"].le(NEAR), box["penny"]),
        rate_row("更近 0.10 元，且成交量≥100，到期日以外", box["ticks"], liquid & off & box["span"].le(TIGHT), box["penny"]),
        rate_row("远端，且成交量≥100，到期日以外", box["ticks"], liquid & off & box["span"].gt(NEAR), box["penny"]),
        rate_row("到期日，且成交量≥100", box["ticks"], box["tau"].eq(0) & liquid, box["penny"]),
    ]

    def fly_rates(label_prefix: str, ticks: pd.Series, penny: pd.Series, vmin: pd.Series) -> list[list[str]]:
        off_fly = fly["tau"].isna() | fly["tau"].ge(1)
        liquid_fly = vmin.ge(VOL_MIN)
        return [
            rate_row(f"{label_prefix}全部", ticks, pd.Series(True, index=fly.index), penny),
            rate_row(f"{label_prefix}成交量≥100", ticks, liquid_fly, penny),
            rate_row(f"{label_prefix}近端，成交量≥100，到期日以外", ticks, liquid_fly & off_fly & fly["span"].le(NEAR), penny),
            rate_row(f"{label_prefix}更近 0.10 元，成交量≥100，到期日以外", ticks, liquid_fly & off_fly & fly["span"].le(TIGHT), penny),
            rate_row(f"{label_prefix}远端，成交量≥100，到期日以外", ticks, liquid_fly & off_fly & fly["span"].gt(NEAR), penny),
        ]

    fly_rate_rows = fly_rates("认购 ", fly["ticks_c"], fly["penny_c"], fly["vmin_c"])
    fly_rate_rows += fly_rates("认沽 ", fly["ticks_p"], fly["penny_p"], fly["vmin_p"])
    both_direction = np.sign(fly["ticks_c"].clip(-1, 1)) 
    call_out = outside_mask(fly["ticks_c"], 0)
    put_out = outside_mask(fly["ticks_p"], 0)
    same_direction = call_out & put_out & (np.sign(fly["ticks_c"].to_numpy()) == np.sign(fly["ticks_p"].to_numpy()))
    near_liquid_off = (fly["vmin_c"].ge(VOL_MIN) & fly["vmin_p"].ge(VOL_MIN) & (fly["tau"].isna() | fly["tau"].ge(1)) & fly["span"].le(NEAR))
    fly_rate_rows.append(
        [
            "近端两边同时、同方向越出",
            str(int(near_liquid_off.sum())),
            fmt_pct(float(same_direction.loc[near_liquid_off].mean())) if near_liquid_off.any() else "—",
            "—",
            fmt_int(float(same_direction.loc[near_liquid_off].sum())) if near_liquid_off.any() else "—",
            "—",
        ]
    )

    diff_rows = []
    for name, mask in (
        ("全部成对蝶", pd.Series(True, index=fly.index)),
        ("两边成交量≥100", fly["vmin_c"].ge(VOL_MIN) & fly["vmin_p"].ge(VOL_MIN)),
        ("近端，两边成交量≥100，到期日以外", near_liquid_off),
    ):
        subset = fly.loc[mask, "diff_ticks"]
        if subset.empty:
            continue
        stats = quantile_text(subset.astype(float))
        within = float(np.mean(np.abs(subset.to_numpy()) <= BUFFER_TICKS))
        diff_rows.append(
            [
                name,
                fmt_int(stats["n"]),
                f"{stats['p50']:.1f}",
                f"{stats['p05']:.1f}",
                f"{stats['p95']:.1f}",
                fmt_pct(within),
            ]
        )

    box_focus = box.loc[liquid & off & box["span"].le(NEAR)].copy()
    box_focus["gap"] = box_focus["price"] - WIDTH
    call_focus = fly.loc[fly["vmin_c"].ge(VOL_MIN) & (fly["tau"].isna() | fly["tau"].ge(1)) & fly["span"].le(NEAR), ["tau", "bc"]].rename(columns={"bc": "price"})
    put_focus = fly.loc[fly["vmin_p"].ge(VOL_MIN) & (fly["tau"].isna() | fly["tau"].ge(1)) & fly["span"].le(NEAR), ["tau", "bp"]].rename(columns={"bp": "price"})
    fly_level = pd.concat([call_focus, put_focus], ignore_index=True)

    books = {
        "盒，近端，高出或低于边界至少 4 元，每月一只": walk_book(box, ["expiry"], "qualify_near", loaded["trading_days"], loaded["day_index"], loaded["spot"], "box"),
        "盒，近端，高出或低于边界至少 20 元，每月一只": walk_book(box, ["expiry"], "qualify_near_20", loaded["trading_days"], loaded["day_index"], loaded["spot"], "box"),
        "盒，近端，刚越出边界，每月一只": walk_book(box, ["expiry"], "qualify_near_hard", loaded["trading_days"], loaded["day_index"], loaded["spot"], "box"),
        "蝶，单边，四档缓冲，每月一只": walk_book(fly_long, ["expiry"], "qualify_near", loaded["trading_days"], loaded["day_index"], loaded["spot"], "fly"),
        "蝶，两边同时为负至少 4 元，每月一只": walk_book(fly_long, ["expiry"], "qualify_both", loaded["trading_days"], loaded["day_index"], loaded["spot"], "fly"),
        "蝶，两边同时为负至少 20 元，每月一只": walk_book(fly_long, ["expiry"], "qualify_both_20", loaded["trading_days"], loaded["day_index"], loaded["spot"], "fly"),
        "蝶，两边同时为负至少 4 元，每个中间档一只": walk_book(fly_long, ["expiry", "center"], "qualify_both", loaded["trading_days"], loaded["day_index"], loaded["spot"], "fly"),
        "蝶，远端单边，四档缓冲，每个中间档一只": walk_book(fly_long, ["expiry", "center"], "qualify_wing", loaded["trading_days"], loaded["day_index"], loaded["spot"], "fly"),
    }
    summaries = {name: book_summary(episodes) for name, episodes in books.items()}
    for name, summary in summaries.items():
        summary["kind_is_fly"] = name.startswith("蝶")

    book_rows = [book_row(name, summaries[name]) for name in books]
    notes: list[str] = []
    for name in (
        "盒，近端，高出或低于边界至少 4 元，每月一只",
        "盒，近端，高出或低于边界至少 20 元，每月一只",
        "蝶，两边同时为负至少 4 元，每月一只",
        "蝶，单边，四档缓冲，每月一只",
        "蝶，远端单边，四档缓冲，每个中间档一只",
    ):
        notes.extend(episode_note(name, summaries[name]))

    head_box = summaries["盒，近端，高出或低于边界至少 4 元，每月一只"]
    head_box_20 = summaries["盒，近端，高出或低于边界至少 20 元，每月一只"]
    head_fly = summaries["蝶，两边同时为负至少 4 元，每月一只"]
    if head_box["n"] == 0:
        box_path = "近端盒子没有在已到期月份里开出至少 4 元的越界。"
    else:
        box_path = (
            f"每个已到期月份里，第一笔至少越出边界 4 元的近端盒子有 {head_box['n']} 笔，"
            f"卖出 {head_box['sell_n']} 笔、买入 {head_box['buy_n']} 笔。"
            f"入场越界中位数 {fmt_contract(head_box['breach']['p50'])} 元/张，"
            f"最不利收盘盯市中位数 {fmt_contract(head_box['adverse']['p50'])} 元/张，"
            f"{head_box['inside_n']} 笔在到期前回到界内。"
        )
    book_conclusion = (
        box_path
        + f"把盒子门槛提到 20 元后还有 {head_box_20['n']} 笔。"
        + f"两边同时低于 0 至少 4 元的近端蝶，每月一只有 {head_fly['n']} 笔。"
        + "到期差额的符号在入场时由边界决定。用来看路径的是中途最不利的收盘盯市。"
    )

    parity_rows = build_parity_rows(nearest, loaded["full_year_days"])
    mid_bucket = nearest.loc[nearest["tau"].map(tenor_bucket).eq("6–20")]
    if mid_bucket.empty:
        parity_mid = "—"
        parity_mid_benchmark = "—"
        parity_mid_text = "没有样本"
    else:
        tenor = np.array([
            float(tau) / year_basis(str(expiry), loaded["full_year_days"])
            for tau, expiry in zip(mid_bucket["tau"], mid_bucket["expiry"])
        ])
        benchmark = mid_bucket["K"].to_numpy(dtype=float) * (1 - np.exp(-EXAMPLE_RATE * tenor))
        parity_mid = fmt_contract(float(mid_bucket["raw"].median()))
        parity_mid_benchmark = fmt_contract(float(np.median(benchmark)))
        parity_mid_text = f"{fmt_share(float(mid_bucket['raw'].median()))} 元/份，合 {parity_mid} 元/张；同组 2% 对照中位数是 {parity_mid_benchmark} 元/张"

    expiry_liquid = pair.loc[pair["tau"].eq(0) & pair["liquid"], "raw"]
    expiry_within = fmt_pct(float(np.mean(np.abs(to_ticks(expiry_liquid)) <= BUFFER_TICKS))) if len(expiry_liquid) else "—"

    near_box_mask = liquid & off & box["span"].le(NEAR)
    near_call = fly["vmin_c"].ge(VOL_MIN) & (fly["tau"].isna() | fly["tau"].ge(1)) & fly["span"].le(NEAR)
    near_put = fly["vmin_p"].ge(VOL_MIN) & (fly["tau"].isna() | fly["tau"].ge(1)) & fly["span"].le(NEAR)
    diff_focus = fly.loc[near_liquid_off, "diff_ticks"]
    diff_median = f"{float(diff_focus.median()):.1f}" if len(diff_focus) else "—"
    diff_within = fmt_pct(float(np.mean(np.abs(diff_focus.to_numpy()) <= BUFFER_TICKS))) if len(diff_focus) else "—"

    if reg.empty:
        reg_sentence = "没有足够行权价做截面回归。"
    else:
        long = reg.loc[reg["bucket"].isin(["21–60", "61+"])]
        plausible = long.loc[long["implied_r"].between(0, 0.10, inclusive="neither")]
        reg_sentence = (
            f"截面回归 {len(reg)} 次，每次中位使用 {reg['n'].median():.0f} 个行权价。"
            f"残差 RMSE 的中位数是 {fmt_share(float(reg['rmse'].median()))} 元/份，合 {fmt_contract(float(reg['rmse'].median()))} 元/张。"
            f"剩余交易日不少于 21 天的回归里，斜率年化落在 0 到 10% 之间的有 {len(plausible)} / {len(long)}。"
            "截距和斜率没有被当成已经采集的分红或融资。"
        )
    diff_sentence = (
        f"近端、到期日以外、两边成交量都不少于 100 张时，认购蝶与认沽蝶相差的中位数是 {diff_median} 元/张，"
        f"{diff_within} 的差额不超过四个最小报价单位。"
        "差额大的时候，三档收盘价不在同一条欧式平价上。"
    )

    near_box = box.loc[near_box_mask]
    gap_ticks = near_box["ticks"] - WIDTH_TICKS
    box_below_zero = int((near_box["ticks"] < 0).sum()) if len(near_box) else 0
    focus = fly.loc[near_liquid_off]
    both_neg_n = int(((focus["ticks_c"] < 0) & (focus["ticks_p"] < 0)).sum()) if len(focus) else 0
    both_neg_4_n = int(((focus["ticks_c"] <= -BUFFER_TICKS) & (focus["ticks_p"] <= -BUFFER_TICKS)).sum()) if len(focus) else 0
    both_rich_n = int(((focus["ticks_c"] > WIDTH_TICKS) & (focus["ticks_p"] > WIDTH_TICKS)).sum()) if len(focus) else 0
    opposite_n = int(
        (((focus["ticks_c"] <= -BUFFER_TICKS) & (focus["ticks_p"] > 0)) | ((focus["ticks_p"] <= -BUFFER_TICKS) & (focus["ticks_c"] > 0))).sum()
    ) if len(focus) else 0
    call_rich_n = int((fly.loc[near_call, "ticks_c"] > WIDTH_TICKS).sum()) if near_call.any() else 0
    put_rich_n = int((fly.loc[near_put, "ticks_p"] > WIDTH_TICKS).sum()) if near_put.any() else 0
    long_reg = reg.loc[reg["bucket"].isin(["21–60", "61+"])] if not reg.empty else reg
    implied_bits = []
    for bucket in ("21–60", "61+"):
        subset = long_reg.loc[long_reg["bucket"].eq(bucket), "implied_r"] if len(long_reg) else pd.Series(dtype=float)
        if subset.notna().any():
            label = "61 天以上" if bucket == "61+" else f"{bucket} 天"
            implied_bits.append(f"{label} {float(subset.median()) * 100:.1f}%")
    implied_r_text = "、".join(implied_bits) if implied_bits else "—"
    diff_p05 = f"{float(diff_focus.quantile(0.05)):.0f}" if len(diff_focus) else "—"
    diff_p95 = f"{float(diff_focus.quantile(0.95)):.0f}" if len(diff_focus) else "—"
    expiry_frame = pair.loc[pair["tau"].eq(0) & pair["liquid"]]
    expiry_median = fmt_contract(float(expiry_liquid.median())) if len(expiry_liquid) else "—"
    rmse_text = fmt_contract(float(reg["rmse"].median())) if len(reg) else "—"
    if box_below_zero == 0:
        box_zero_text = f"共 {len(near_box)} 个，没有一笔小于 0"
    else:
        box_zero_text = f"共 {len(near_box)} 个，小于 0 的有 {box_below_zero} 笔"
    box_direction_sentence = (
        f"近端、四腿成交量不少于 100 张、到期日以外的盒子{box_zero_text}。"
        f"相对宽度 0.05 的差额中位数是 {fmt_contract(float((near_box['price'] - WIDTH).median())) if len(near_box) else '—'} 元/张。"
        f"高于 0.05 的占 {fmt_pct(float((gap_ticks > 0).mean())) if len(near_box) else '—'}，至少高出 4 元的占 {fmt_pct(float((gap_ticks >= BUFFER_TICKS).mean())) if len(near_box) else '—'}。"
        f"至少低于宽度 4 元、盒价仍然大于 0 的占 {fmt_pct(float((gap_ticks <= -BUFFER_TICKS).mean())) if len(near_box) else '—'}。"
        "分布中心贴着未折现宽度，所以普通的收盘价起伏就会越过上界。低于宽度的那一截还没有碰到下界 0。"
    )
    fly_side_sentence = (
        f"近端、两边成交量都不少于 100 张、到期日以外的蝶有 {len(focus)} 个。"
        f"认购和认沽同时低于 0 的有 {both_neg_n} 个（{fmt_pct(both_neg_n / len(focus)) if len(focus) else '—'}），"
        f"同时至少低 4 元的有 {both_neg_4_n} 个。"
        f"同时高于 0.05 的有 {both_rich_n} 个。"
        f"单边至少低 4 元、另一边仍大于 0 的有 {opposite_n} 个。"
        f"只看认购时，高于 0.05 的有 {call_rich_n} 个；只看认沽时有 {put_rich_n} 个。"
    )
    expiry_detail = (
        f"认购减内在价值的中位数是 {fmt_contract(float(expiry_frame['gap_c'].median())) if len(expiry_frame) else '—'} 元/张，"
        f"25% 分位是 {fmt_contract(float(expiry_frame['gap_c'].quantile(0.25))) if len(expiry_frame) else '—'}。"
        f"认沽减内在价值的中位数是 {fmt_contract(float(expiry_frame['gap_p'].median())) if len(expiry_frame) else '—'} 元/张，"
        f"75% 分位是 {fmt_contract(float(expiry_frame['gap_p'].quantile(0.75))) if len(expiry_frame) else '—'}。"
        "残差是这两边之差。单边中位数可以停在一个报价单位附近，残差中位数仍然有几十元。"
    )
    if call_rich_n == 0 and put_rich_n == 0:
        rich_text = "近端没有高于 0.05 的蝶。"
    else:
        rich_text = f"近端高于 0.05 的认购蝶有 {call_rich_n} 个，认沽蝶有 {put_rich_n} 个。"

    all_chains = pair.groupby(["日期", "expiry"]).ngroups
    conclusion = conclusion_lines(
        {
            "box_n": f"{len(near_box)}",
            "box_gap_median": fmt_contract(float((near_box["price"] - WIDTH).median())) if len(near_box) else "—",
            "box_above": fmt_pct(float((gap_ticks > 0).mean())) if len(near_box) else "—",
            "box_above_4": fmt_pct(float((gap_ticks >= BUFFER_TICKS).mean())) if len(near_box) else "—",
            "box_below_width_4": fmt_pct(float(((gap_ticks <= -BUFFER_TICKS) & (near_box["ticks"] > 0)).mean())) if len(near_box) else "—",
            "call_near_hard": fmt_pct(float(outside_mask(fly.loc[near_call, "ticks_c"], 0).mean())) if near_call.any() else "—",
            "put_near_hard": fmt_pct(float(outside_mask(fly.loc[near_put, "ticks_p"], 0).mean())) if near_put.any() else "—",
            "both_neg": fmt_pct(both_neg_n / len(focus)) if len(focus) else "—",
            "both_neg_4": fmt_pct(both_neg_4_n / len(focus)) if len(focus) else "—",
            "opposite": str(opposite_n),
            "diff_within": diff_within,
            "diff_median": diff_median,
            "diff_p05": diff_p05,
            "diff_p95": diff_p95,
            "parity_mid": parity_mid,
            "parity_mid_benchmark": parity_mid_benchmark,
            "implied_r_text": implied_r_text,
            "rmse": rmse_text,
            "expiry_median": expiry_median,
            "expiry_within": expiry_within,
            "book_conclusion": book_conclusion,
            "box_zero_text": box_zero_text,
            "rich_text": rich_text,
        }
    )

    expiry_rows = build_expiry_rows(pair)
    expiry_sentence = (
        f"到期日、成交量不少于 100 张的配对有 {len(expiry_liquid)} 个，残差绝对值在 4 元/张以内的比例是 {expiry_within}。"
        + expiry_detail
    )

    text = render(
        {
            "window": loaded["window"],
            "underlying_min": loaded["underlying_min"],
            "underlying_max": loaded["underlying_max"],
            "conclusion": conclusion,
            "expired_contracts": loaded["expired_contracts"],
            "live_contracts": loaded["live_contracts"],
            "expired_expiries": loaded["expired_expiries"],
            "live_expiries": loaded["live_expiries"],
            "wednesday_volume_median": loaded["wednesday_volume_median"],
            "after_expiry": loaded["after_expiry"],
            "pair_counts": loaded["pair_counts"],
            "missing_spot": loaded["missing_spot"],
            "strikes_per_chain": float(chain_sizes.median()),
            "full_year_days": loaded["full_year_days"],
            "nearest": nearest,
            "nearest_coverage": len(nearest) / all_chains if all_chains else np.nan,
            "box": box,
            "fly": fly,
            "reg": reg,
            "parity_rows": parity_rows,
            "parity_mid_text": parity_mid_text,
            "reg_rows": build_reg_rows(reg),
            "reg_sentence": reg_sentence,
            "expiry_rows": expiry_rows,
            "expiry_sentence": expiry_sentence,
            "box_rate_rows": box_rate_rows,
            "box_gap_rows": gap_rows(box_focus, "gap"),
            "fly_rate_rows": fly_rate_rows,
            "fly_diff_rows": diff_rows,
            "fly_diff_sentence": diff_sentence,
            "fly_side_sentence": fly_side_sentence,
            "box_direction_sentence": box_direction_sentence,
            "fly_level_rows": gap_rows(fly_level, "price"),
            "book_rows": book_rows,
            "book_notes": notes,
            "calendar": calendar_check(pair),
        }
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(f"wrote {REPORT}")
    print(f"pairs {len(pair)} boxes {len(box)} flies {len(fly)} regressions {len(reg)}")
    print(f"nearest {len(nearest)} coverage {len(nearest) / all_chains:.3f}")
    for name, summary in summaries.items():
        print(name, summary["n"], "adverse", summary.get("adverse", {}).get("p50"), "locked", summary.get("locked", {}).get("p50"))


if __name__ == "__main__":
    main()
