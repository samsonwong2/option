#!/usr/bin/env python3
"""Close-to-close study of strategy 8.

Interchange: 588000 versus 588080, same expiry month, nearest strikes.
Stacking: hedge ratios from 588000 log returns against 510050, 510300 and
510500, plus the closing implied-vol surfaces of those three.

Rules that need bid-ask quotes, NAV premium, creation status, dividends or
159915 option history are counted as not applied. See docs/08 and docs/09.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/huangtuo/option")
DATA = ROOT / "data/sse_option_daily"
OUT = ROOT / "data/studies"

UNDERLYINGS = ("588000", "588080", "510050", "510300", "510500")
PAIR = ("588000", "588080")
STACKS = ("510050", "510300", "510500")
CODE_RE = r"^(588000|588080|510050|510300|510500)([CP])(\d{4})([MA])(\d+)$"

ANN_DAYS = 242
RATE = 0.02
MULTIPLIER = 10000
PARITY_YUAN = 0.005
MNY_GAP = 0.01
ENTER_SPREAD = 0.03
EXIT_SPREAD = 0.01
HARD_DTE = 5
VEGA_MIN = 0.02
VEGA_RATIO_MAX = 3.0
IV_MAX = 0.8
DELTA_BAND = 0.15
LOT = 100
CORR_WINDOW = 60
STRESS_WINDOW = 250
STRESS_DAYS = 10
STRESS_FLOOR = 0.001
GAP_LIMIT = 0.30
STRESS_JUMP = 0.20
STACK_CAP = 0.5
WING_TARGET = 0.05
WING_TOL = 0.03


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        return round(float(value), 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return value


def fourth_wednesday(year: int, month: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (2 - int(first.weekday())) % 7
    return first + pd.Timedelta(days=offset + 21)


def roll_trading(day: pd.Timestamp, trading_days: pd.DatetimeIndex) -> pd.Timestamp:
    day = pd.Timestamp(day).normalize()
    position = int(trading_days.searchsorted(day, side="left"))
    if position >= len(trading_days):
        return day
    return pd.Timestamp(trading_days[position]).normalize()


def sessions_between(today: pd.Timestamp, expiry: pd.Timestamp, day_index: dict) -> int:
    today = pd.Timestamp(today).normalize()
    expiry = pd.Timestamp(expiry).normalize()
    if today in day_index and expiry in day_index:
        return int(day_index[expiry] - day_index[today])
    return int(np.busday_count(today.date(), expiry.date()))


def max_drawdown(pnl: np.ndarray) -> float:
    if len(pnl) == 0:
        return 0.0
    equity = np.cumsum(pnl)
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min())


def ols_beta(y: np.ndarray, x: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(x)
    y = y[mask]
    x = x[mask]
    if len(y) < 40:
        return np.nan
    x = x - x.mean()
    y = y - y.mean()
    variance = float(np.dot(x, x))
    if variance <= 0:
        return np.nan
    return float(np.dot(x, y) / variance)


def pearson(y: np.ndarray, x: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(x)
    y = y[mask]
    x = x[mask]
    if len(y) < 40:
        return np.nan
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    if denom <= 0:
        return np.nan
    return float(np.dot(x, y) / denom)


def stress_ratio(y: np.ndarray, x: np.ndarray) -> tuple[float, int]:
    order = np.argsort(np.where(np.isfinite(y), y, np.inf))
    ratios = []
    skipped = 0
    for index in order:
        if len(ratios) >= STRESS_DAYS:
            break
        if not np.isfinite(y[index]) or not np.isfinite(x[index]) or abs(x[index]) < STRESS_FLOOR:
            skipped += 1
            continue
        ratios.append(y[index] / x[index])
    if len(ratios) < STRESS_DAYS:
        return np.nan, skipped
    return float(np.mean(ratios)), skipped


def correlation_ok(r12: float, r13: float, r23: float) -> bool:
    if not all(np.isfinite(value) and abs(value) <= 1 for value in (r12, r13, r23)):
        return False
    matrix = np.array([[1.0, r12, r13], [r12, 1.0, r23], [r13, r23, 1.0]])
    return float(np.linalg.eigvalsh(matrix).min()) >= -1e-9


def shrink_alpha(r12: float, r13: float, r23: float) -> float:
    """Largest factor in [0, 1] that keeps the two 588000 correlations legal."""
    if correlation_ok(r12, r13, r23):
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(40):
        mid = (low + high) / 2
        if correlation_ok(r12 * mid, r13 * mid, r23):
            low = mid
        else:
            high = mid
    return low


def larger_abs(left: float, right: float) -> float:
    if not np.isfinite(left):
        return right
    if not np.isfinite(right):
        return left
    return left if abs(left) >= abs(right) else right


def smaller_abs(left: float, right: float) -> float:
    if not np.isfinite(left):
        return right
    if not np.isfinite(right):
        return left
    return left if abs(left) <= abs(right) else right


def lot_shares(shares: float) -> int:
    return int(np.round(shares / LOT) * LOT)


def load_trading_days() -> pd.DatetimeIndex:
    days = pd.to_datetime(pd.read_csv(DATA / "trading_days.csv")["date"])
    return pd.DatetimeIndex(days).sort_values()


def load_spots() -> pd.DataFrame:
    frames = []
    for prefix in UNDERLYINGS:
        frame = pd.read_csv(DATA / prefix / "underlying_daily.csv", parse_dates=["日期"])
        frame = frame[["日期", "收盘"]].rename(columns={"收盘": prefix})
        frames.append(frame)
    spots = frames[0]
    for frame in frames[1:]:
        spots = spots.merge(frame, on="日期", how="outer")
    return spots.sort_values("日期").reset_index(drop=True)


def load_chain(prefix: str, with_bars: bool) -> pd.DataFrame:
    greeks = pd.read_csv(
        DATA / prefix / "greeks.csv",
        dtype={"合约编码": str, "合约交易代码": str},
        parse_dates=["交易日"],
    )
    parts = greeks["合约交易代码"].str.extract(CODE_RE)
    greeks = greeks.loc[parts[0].notna()].copy()
    parts = parts.loc[parts[0].notna()]
    greeks["cp"] = parts[1].to_numpy()
    year_month = parts[2]
    greeks["ym"] = (2000 + year_month.str.slice(0, 2).astype(int)).astype(str) + year_month.str.slice(2, 4)
    greeks["k"] = (parts[4].astype(float) / 1000).round(3)
    greeks["underlying"] = prefix
    greeks = greeks.rename(
        columns={
            "交易日": "date",
            "合约交易代码": "code",
            "Delta": "delta",
            "Gamma": "gamma",
            "Vega": "vega",
            "Theta": "theta",
            "隐含波动率": "iv",
        }
    )
    columns = ["date", "underlying", "code", "cp", "ym", "k", "delta", "gamma", "vega", "theta", "iv"]
    greeks = greeks[columns]
    for name in ("delta", "gamma", "vega", "theta", "iv", "k"):
        greeks[name] = pd.to_numeric(greeks[name], errors="coerce")
    if with_bars:
        bars = pd.read_csv(
            DATA / prefix / "daily_bars.csv",
            dtype={"合约编码": str, "合约交易代码": str},
            parse_dates=["日期"],
            usecols=["合约交易代码", "日期", "收盘", "成交量"],
        )
        bars = bars.rename(columns={"合约交易代码": "code", "日期": "date", "收盘": "px", "成交量": "volume"})
        bars["px"] = pd.to_numeric(bars["px"], errors="coerce")
        bars["volume"] = pd.to_numeric(bars["volume"], errors="coerce")
        greeks = greeks.merge(bars, on=["code", "date"], how="left")
    else:
        greeks["px"] = np.nan
        greeks["volume"] = np.nan
    spots = pd.read_csv(DATA / prefix / "underlying_daily.csv", parse_dates=["日期"], usecols=["日期", "收盘"])
    spots = spots.rename(columns={"日期": "date", "收盘": "S"})
    spots["S"] = pd.to_numeric(spots["S"], errors="coerce")
    greeks = greeks.merge(spots, on="date", how="left")
    greeks["volume"] = greeks["volume"].fillna(0.0)
    return greeks


def contract_expiries(prefix: str, trading_days: pd.DatetimeIndex) -> dict[str, pd.Timestamp]:
    contracts = pd.read_csv(
        DATA / prefix / "contracts.csv",
        dtype={"合约交易代码": str},
        parse_dates=["到期日"],
        usecols=["合约交易代码", "到期日"],
    )
    parts = contracts["合约交易代码"].str.extract(CODE_RE)
    contracts = contracts.loc[parts[0].notna()].copy()
    year_month = parts.loc[parts[0].notna(), 2]
    contracts["ym"] = (2000 + year_month.str.slice(0, 2).astype(int)).astype(str) + year_month.str.slice(2, 4)
    expiries = {}
    for ym, part in contracts.groupby("ym"):
        mode = part["到期日"].mode()
        if mode.empty or pd.isna(mode.iloc[0]):
            continue
        expiries[str(ym)] = roll_trading(pd.Timestamp(mode.iloc[0]), trading_days)
    return expiries


def surface_expiries(chain: pd.DataFrame, trading_days: pd.DatetimeIndex) -> dict[str, pd.Timestamp]:
    sample_end = pd.Timestamp(trading_days[-1])
    last = chain.groupby("ym")["date"].max()
    expiries = {}
    for ym, last_date in last.items():
        year = int(ym[:4])
        month = int(ym[4:6])
        calendar = roll_trading(fourth_wednesday(year, month), trading_days)
        last_date = pd.Timestamp(last_date).normalize()
        if last_date < sample_end:
            expiries[str(ym)] = last_date
        elif calendar >= sample_end:
            expiries[str(ym)] = calendar
        else:
            expiries[str(ym)] = last_date
    return expiries


def nearest_options(chain: pd.DataFrame, cp: str, target: float) -> pd.DataFrame:
    options = chain[(chain["cp"] == cp) & (chain["iv"] > 0) & (chain["iv"] < 1.5) & chain["S"].notna() & chain["k"].notna()].copy()
    options["signed"] = options["k"] / options["S"] - 1.0
    options["dist"] = (options["signed"] - target).abs()
    options = options.sort_values(["dist", "volume"], ascending=[True, False])
    return options.drop_duplicates(["date", "underlying", "ym"])


def attach_dte(frame: pd.DataFrame, expiries: dict[str, dict[str, pd.Timestamp]], day_index: dict) -> pd.DataFrame:
    def one(row, prefix: str) -> float:
        expiry = expiries[prefix].get(row["ym"])
        if expiry is None:
            return np.nan
        return sessions_between(pd.Timestamp(row["date"]), expiry, day_index)

    out = frame.copy()
    out["dte0"] = [one(row, "588000") for row in out.to_dict("records")]
    out["dte8"] = [one(row, "588080") for row in out.to_dict("records")]
    out["dte"] = np.fmin(out["dte0"], out["dte8"])
    return out


def build_pair_candidates(chains: dict[str, pd.DataFrame], expiries: dict, day_index: dict, cp: str) -> pd.DataFrame:
    chosen = []
    other_cp = "P" if cp == "C" else "C"
    for prefix in PAIR:
        side = nearest_options(chains[prefix], cp, 0.0)
        side = side.rename(
            columns={
                "code": "code",
                "k": "k",
                "S": "S",
                "iv": "iv",
                "vega": "vega",
                "delta": "delta",
                "px": "px",
                "volume": "volume",
                "signed": "signed",
            }
        )
        keep = ["date", "ym", "code", "k", "S", "iv", "vega", "delta", "px", "volume", "signed"]
        side = side[keep].copy()
        side["mny"] = side["signed"].abs()
        other = chains[prefix]
        other = other[(other["cp"] == other_cp) & other["px"].notna()]
        other = other.sort_values("volume", ascending=False).drop_duplicates(["date", "ym", "k"])
        other = other[["date", "ym", "k", "px"]].rename(columns={"px": "other_px"})
        side = side.merge(other, on=["date", "ym", "k"], how="left")
        side["underlying"] = prefix
        chosen.append(side)
    left = chosen[0].drop(columns=["underlying"])
    right = chosen[1].drop(columns=["underlying"])
    pair = left.merge(right, on=["date", "ym"], suffixes=("_0", "_8"))
    pair = attach_dte(pair, expiries, day_index)
    pair["mny_diff"] = (pair["mny_0"] - pair["mny_8"]).abs()
    pair["iv_diff"] = pair["iv_0"] - pair["iv_8"]
    pair["T"] = pair["dte"] / ANN_DAYS
    pair["resid_0"] = (pair["px_0"] - pair["other_px_0"]) - (
        pair["S_0"] - pair["k_0"] * np.exp(-RATE * pair["T"])
    )
    # other_px is the opposite option. For a call candidate, px is the call and other_px is the put.
    # Parity is always call minus put. Swap when this candidate is the put.
    if cp == "P":
        pair["resid_0"] = (pair["other_px_0"] - pair["px_0"]) - (
            pair["S_0"] - pair["k_0"] * np.exp(-RATE * pair["T"])
        )
        pair["resid_8"] = (pair["other_px_8"] - pair["px_8"]) - (
            pair["S_8"] - pair["k_8"] * np.exp(-RATE * pair["T"])
        )
    else:
        pair["resid_8"] = (pair["px_8"] - pair["other_px_8"]) - (
            pair["S_8"] - pair["k_8"] * np.exp(-RATE * pair["T"])
        )
    pair["cp"] = cp
    return pair


def finite(value) -> bool:
    try:
        return bool(np.isfinite(value))
    except TypeError:
        return False


def entry_block(row: pd.Series) -> str:
    if not finite(row["dte"]) or row["dte"] <= HARD_DTE:
        return "硬区域"
    if not finite(row["mny_diff"]) or row["mny_diff"] > MNY_GAP:
        return "行权距离"
    if not finite(row["other_px_0"]) or not finite(row["other_px_8"]):
        return "缺对侧价格"
    if not finite(row["resid_0"]) or not finite(row["resid_8"]) or abs(row["resid_0"]) > PARITY_YUAN or abs(row["resid_8"]) > PARITY_YUAN:
        return "平价"
    if not (finite(row["iv_0"]) and finite(row["iv_8"]) and 0 < row["iv_0"] < IV_MAX and 0 < row["iv_8"] < IV_MAX):
        return "波动率异常"
    if not finite(row["volume_0"]) or not finite(row["volume_8"]) or row["volume_0"] <= 0 or row["volume_8"] <= 0:
        return "无成交"
    if not finite(row["px_0"]) or not finite(row["px_8"]) or row["px_0"] <= 0.001 or row["px_8"] <= 0.001:
        return "价格过小"
    if not finite(row["delta_0"]) or not finite(row["delta_8"]):
        return "delta缺失"
    if not finite(row["vega_0"]) or not finite(row["vega_8"]) or row["vega_0"] < VEGA_MIN or row["vega_8"] < VEGA_MIN:
        return "vega过小"
    rich_vega = row["vega_0"] if row["iv_0"] >= row["iv_8"] else row["vega_8"]
    cheap_vega = row["vega_8"] if row["iv_0"] >= row["iv_8"] else row["vega_0"]
    if cheap_vega <= 0 or rich_vega / cheap_vega > VEGA_RATIO_MAX or cheap_vega / rich_vega > VEGA_RATIO_MAX:
        return "vega比例"
    if not finite(row["iv_diff"]) or abs(row["iv_diff"]) <= ENTER_SPREAD:
        return "价差不足"
    return "可开仓"


def waterfall(front: pd.DataFrame) -> dict:
    steps = [("有近月", front)]
    current = front
    filters = [
        ("行权距离不超过1%", lambda frame: frame["mny_diff"] <= MNY_GAP),
        ("两边都有对侧价格", lambda frame: frame["other_px_0"].notna() & frame["other_px_8"].notna()),
        ("平价残差都在0.005元内", lambda frame: frame["resid_0"].abs().le(PARITY_YUAN) & frame["resid_8"].abs().le(PARITY_YUAN)),
        ("隐含波动率低于80%", lambda frame: frame["iv_0"].between(0, IV_MAX, inclusive="neither") & frame["iv_8"].between(0, IV_MAX, inclusive="neither")),
        ("两边当日有成交", lambda frame: (frame["volume_0"] > 0) & (frame["volume_8"] > 0)),
        ("vega可用且比例不超过3", lambda frame: (frame["vega_0"] >= VEGA_MIN) & (frame["vega_8"] >= VEGA_MIN)),
        ("波动率差超过3个点", lambda frame: frame["iv_diff"].abs() > ENTER_SPREAD),
    ]
    # vega ratio needs the rich/cheap split; apply it inside the last vega step more carefully
    counts = {}
    counts["有近月"] = int(len(current))
    for name, predicate in filters[:6]:
        current = current.loc[predicate(current)]
        counts[name] = int(len(current))
    if len(current):
        rich = np.where(current["iv_0"] >= current["iv_8"], current["vega_0"], current["vega_8"])
        cheap = np.where(current["iv_0"] >= current["iv_8"], current["vega_8"], current["vega_0"])
        ratio_ok = (cheap > 0) & (rich / cheap <= VEGA_RATIO_MAX) & (cheap / rich <= VEGA_RATIO_MAX)
        current = current.loc[ratio_ok]
    counts["vega比例不超过3"] = int(len(current))
    current = current.loc[current["iv_diff"].abs() > ENTER_SPREAD]
    counts["波动率差超过3个点"] = int(len(current))
    return counts


def spread_distribution(frame: pd.DataFrame) -> dict:
    values = frame["iv_diff"].dropna() * 100
    absolute = values.abs()
    if absolute.empty:
        return {"n": 0}
    return {
        "n": int(len(absolute)),
        "中位数_点": float(absolute.median()),
        "p75_点": float(absolute.quantile(0.75)),
        "p90_点": float(absolute.quantile(0.90)),
        "p95_点": float(absolute.quantile(0.95)),
        "最大_点": float(absolute.max()),
        "超过1点占比": float((absolute > 1).mean()),
        "超过2点占比": float((absolute > 2).mean()),
        "超过3点占比": float((absolute > 3).mean()),
        "588000更高占比": float((values > 0).mean()),
    }


def quote_map(chain: pd.DataFrame) -> dict:
    quotes = {}
    for row in chain.itertuples(index=False):
        quotes[(pd.Timestamp(row.date).strftime("%Y-%m-%d"), row.code)] = row
    return quotes


def spot_map(spots: pd.DataFrame) -> dict:
    mapping = {}
    dates = pd.to_datetime(spots["日期"])
    arrays = {prefix: spots[prefix].to_numpy(dtype=float) for prefix in UNDERLYINGS}
    for index, day in enumerate(dates):
        key = pd.Timestamp(day).strftime("%Y-%m-%d")
        for prefix in UNDERLYINGS:
            value = arrays[prefix][index]
            if np.isfinite(value):
                mapping[(prefix, key)] = float(value)
    return mapping


def build_position(record: dict, day: str, stamp: pd.Timestamp, day_index: dict, expiries: dict, front: bool) -> dict:
    if record["iv_0"] >= record["iv_8"]:
        rich_prefix, cheap_prefix = "588000", "588080"
        rich_side, cheap_side = "0", "8"
    else:
        rich_prefix, cheap_prefix = "588080", "588000"
        rich_side, cheap_side = "8", "0"
    rich_vega = float(record[f"vega_{rich_side}"])
    cheap_vega = float(record[f"vega_{cheap_side}"])
    n_cheap = rich_vega / cheap_vega
    legs = []
    for prefix, side, direction, n_contracts in (
        (rich_prefix, rich_side, -1.0, 1.0),
        (cheap_prefix, cheap_side, 1.0, n_cheap),
    ):
        delta = float(record[f"delta_{side}"])
        shares = lot_shares(-direction * n_contracts * delta * MULTIPLIER)
        legs.append(
            {
                "underlying": prefix,
                "code": record[f"code_{side}"],
                "k": float(record[f"k_{side}"]),
                "direction": direction,
                "n": float(n_contracts),
                "px": float(record[f"px_{side}"]),
                "iv": float(record[f"iv_{side}"]),
                "vega": float(record[f"vega_{side}"]),
                "delta": delta,
                "spot": float(record[f"S_{side}"]),
                "shares": shares,
            }
        )
    expiry_dates = []
    for prefix in PAIR:
        expiry = expiries[prefix].get(record["ym"])
        if expiry is not None:
            expiry_dates.append(pd.Timestamp(expiry))
    return {
        "cp": record["cp"],
        "entry": day,
        "ym": record["ym"],
        "entry_spread": abs(float(record["iv_diff"])),
        "expiry": min(expiry_dates),
        "day_index": day_index,
        "legs": legs,
        "option_pnl": 0.0,
        "hedge_pnl": 0.0,
        "vega_pnl": 0.0,
        "path": [0.0],
        "front": bool(front),
    }


def run_book_clean(candidates: pd.DataFrame, quotes: dict, spots: dict, trading_days: pd.DatetimeIndex, day_index: dict, expiries: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_date: dict[str, list[dict]] = {}
    for record in candidates.to_dict("records"):
        day = pd.Timestamp(record["date"]).strftime("%Y-%m-%d")
        record["day"] = day
        by_date.setdefault(day, []).append(record)
    for rows in by_date.values():
        rows.sort(key=lambda item: item["dte"] if np.isfinite(item["dte"]) else 1e9)

    position = None
    closed_today = False
    trades = []
    daily_rows = []
    cp = candidates["cp"].iloc[0]
    for stamp in trading_days:
        day = pd.Timestamp(stamp).strftime("%Y-%m-%d")
        option_pnl = 0.0
        hedge_pnl = 0.0
        vega_pnl = 0.0
        exit_reason = ""
        closed_today = False
        if position is not None:
            missing_price = False
            for leg in position["legs"]:
                quote = quotes.get((day, leg["code"]))
                spot = spots.get((leg["underlying"], day))
                if quote is None or not np.isfinite(getattr(quote, "px")) or spot is None:
                    missing_price = True
                    continue
                option_pnl += leg["direction"] * leg["n"] * (float(quote.px) - leg["px"]) * MULTIPLIER
                hedge_pnl += leg["shares"] * (spot - leg["spot"])
                iv_now = float(quote.iv) if np.isfinite(quote.iv) else np.nan
                if np.isfinite(iv_now) and iv_now > 0 and np.isfinite(leg["iv"]) and leg["iv"] > 0:
                    vega_pnl += leg["direction"] * leg["n"] * leg["vega"] * (iv_now - leg["iv"]) * MULTIPLIER
                    leg["iv"] = iv_now
                if np.isfinite(quote.vega) and quote.vega > 0:
                    leg["vega"] = float(quote.vega)
                if np.isfinite(quote.delta):
                    leg["delta"] = float(quote.delta)
                leg["px"] = float(quote.px)
                leg["spot"] = spot
            position["option_pnl"] += option_pnl
            position["hedge_pnl"] += hedge_pnl
            position["vega_pnl"] += vega_pnl
            position["path"].append(position["option_pnl"] + position["hedge_pnl"])
            dte = sessions_between(pd.Timestamp(stamp), position["expiry"], day_index)
            rich, cheap = position["legs"]
            spread = rich["iv"] - cheap["iv"] if np.isfinite(rich["iv"]) and np.isfinite(cheap["iv"]) else np.nan
            if missing_price:
                exit_reason = "缺收盘价"
            elif dte <= HARD_DTE:
                exit_reason = "硬区域"
            elif np.isfinite(spread) and spread <= EXIT_SPREAD:
                exit_reason = "收敛"
            elif np.isfinite(spread) and spread >= 2 * position["entry_spread"]:
                exit_reason = "扩张"
            if exit_reason:
                trades.append(
                    {
                        "类型": cp,
                        "开仓日": position["entry"],
                        "平仓日": day,
                        "持有交易日": int(day_index[pd.Timestamp(stamp)] - day_index[pd.Timestamp(position["entry"])]),
                        "到期月": position["ym"],
                        "卖出标的": rich["underlying"],
                        "买入标的": cheap["underlying"],
                        "卖出行权价": rich["k"],
                        "买入行权价": cheap["k"],
                        "卖出合约": rich["code"],
                        "买入合约": cheap["code"],
                        "开仓波动率差": position["entry_spread"],
                        "平仓波动率差": None if not np.isfinite(spread) else float(spread),
                        "卖出张数": rich["n"],
                        "买入张数": cheap["n"],
                        "出场": exit_reason,
                        "期权盈亏": position["option_pnl"],
                        "对冲盈亏": position["hedge_pnl"],
                        "合计盈亏": position["option_pnl"] + position["hedge_pnl"],
                        "近似vega盈亏": position["vega_pnl"],
                        "持仓最大浮亏": float(min(position["path"])),
                        "来自近月": position["front"],
                    }
                )
                position = None
                closed_today = True
            else:
                for leg in position["legs"]:
                    if not np.isfinite(leg["delta"]):
                        continue
                    target = -leg["direction"] * leg["n"] * leg["delta"] * MULTIPLIER
                    if abs(target - leg["shares"]) > DELTA_BAND * leg["n"] * MULTIPLIER:
                        leg["shares"] = lot_shares(target)
        entered = False
        if position is None and not closed_today:
            rows = by_date.get(day, [])
            for index, record in enumerate(rows):
                if entry_block(pd.Series(record)) != "可开仓":
                    continue
                position = build_position(record, day, pd.Timestamp(stamp), day_index, expiries, index == 0)
                entered = True
                break
        front = by_date.get(day, [None])[0]
        daily_rows.append(
            {
                "日期": day,
                "类型": cp,
                "持仓": position is not None,
                "当日开仓": entered,
                "当日平仓": exit_reason,
                "期权盈亏": option_pnl,
                "对冲盈亏": hedge_pnl,
                "合计盈亏": option_pnl + hedge_pnl,
                "近月到期月": None if front is None else front["ym"],
                "近月波动率差": None if front is None or not np.isfinite(front["iv_diff"]) else float(front["iv_diff"]),
                "近月阻塞": None if front is None else entry_block(pd.Series(front)),
                "近月剩余交易日": None if front is None or not np.isfinite(front["dte"]) else float(front["dte"]),
                "近月平价残差_588000": None if front is None or not np.isfinite(front["resid_0"]) else float(front["resid_0"]),
                "近月平价残差_588080": None if front is None or not np.isfinite(front["resid_8"]) else float(front["resid_8"]),
            }
        )
    if position is not None:
        rich, cheap = position["legs"]
        trades.append(
            {
                "类型": cp,
                "开仓日": position["entry"],
                "平仓日": pd.Timestamp(trading_days[-1]).strftime("%Y-%m-%d"),
                "持有交易日": int(day_index[pd.Timestamp(trading_days[-1])] - day_index[pd.Timestamp(position["entry"])]),
                "到期月": position["ym"],
                "卖出标的": rich["underlying"],
                "买入标的": cheap["underlying"],
                "卖出行权价": rich["k"],
                "买入行权价": cheap["k"],
                "卖出合约": rich["code"],
                "买入合约": cheap["code"],
                "开仓波动率差": position["entry_spread"],
                "平仓波动率差": None,
                "卖出张数": rich["n"],
                "买入张数": cheap["n"],
                "出场": "样本结束仍持仓",
                "期权盈亏": position["option_pnl"],
                "对冲盈亏": position["hedge_pnl"],
                "合计盈亏": position["option_pnl"] + position["hedge_pnl"],
                "近似vega盈亏": position["vega_pnl"],
                "持仓最大浮亏": float(min(position["path"])),
                "来自近月": position["front"],
            }
        )
    return pd.DataFrame(trades), pd.DataFrame(daily_rows)


def book_summary(trades: pd.DataFrame, daily: pd.DataFrame, cp: str) -> dict:
    pnl = daily["合计盈亏"].to_numpy(dtype=float)
    summary = {
        "类型": "认购" if cp == "C" else "认沽",
        "交易数": int(len(trades)),
        "合计盈亏": float(pnl.sum()),
        "期权盈亏": float(daily["期权盈亏"].sum()),
        "对冲盈亏": float(daily["对冲盈亏"].sum()),
        "最大回撤": max_drawdown(pnl),
        "持仓天数": int(daily["持仓"].sum()),
        "盈利交易数": int((trades["合计盈亏"] > 0).sum()) if len(trades) else 0,
        "亏损交易数": int((trades["合计盈亏"] < 0).sum()) if len(trades) else 0,
    }
    if len(trades):
        summary["出场"] = {key: int(value) for key, value in trades["出场"].value_counts().items()}
        summary["持有天数中位数"] = float(trades["持有交易日"].median())
        summary["单笔中位数"] = float(trades["合计盈亏"].median())
        summary["单笔最大"] = float(trades["合计盈亏"].max())
        summary["单笔最小"] = float(trades["合计盈亏"].min())
        summary["来自更远月份"] = int((~trades["来自近月"]).sum())
        summary["近似vega盈亏合计"] = float(trades["近似vega盈亏"].sum())
        best = trades.loc[trades["合计盈亏"].idxmax()]
        worst = trades.loc[trades["合计盈亏"].idxmin()]
        summary["最大一笔占比"] = float(best["合计盈亏"] / trades["合计盈亏"].sum()) if trades["合计盈亏"].sum() else None
        summary["最大一笔"] = {
            "开仓日": best["开仓日"],
            "平仓日": best["平仓日"],
            "合计盈亏": float(best["合计盈亏"]),
            "开仓波动率差": float(best["开仓波动率差"]),
            "出场": best["出场"],
        }
        summary["最小一笔"] = {
            "开仓日": worst["开仓日"],
            "平仓日": worst["平仓日"],
            "合计盈亏": float(worst["合计盈亏"]),
            "开仓波动率差": float(worst["开仓波动率差"]),
            "出场": worst["出场"],
        }
        trades = trades.copy()
        trades["年"] = trades["平仓日"].str.slice(0, 4)
        years = []
        for year, part in trades.groupby("年"):
            years.append(
                {
                    "年": year,
                    "交易数": int(len(part)),
                    "合计盈亏": float(part["合计盈亏"].sum()),
                    "盈利交易数": int((part["合计盈亏"] > 0).sum()),
                }
            )
        summary["分年"] = years
        # Haircut: half a vol point each way, each leg, using entry vega is not on the frame.
        # Use a flat 0.005 * average vega later if needed.
    return summary


def distribution_block(series: pd.Series) -> dict:
    values = series.dropna()
    if values.empty:
        return {"n": 0}
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else None,
        "p05": float(values.quantile(0.05)),
        "p95": float(values.quantile(0.95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def calibrate(chain: pd.DataFrame, expiries: dict[str, pd.Timestamp], day_index: dict, prefix: str) -> dict:
    calls = nearest_options(chain, "C", 0.0)
    calls = calls[(calls["iv"] > 0.05) & (calls["iv"] < IV_MAX) & calls["px"].notna()].copy()
    calls["dte"] = [
        sessions_between(pd.Timestamp(row.date), expiries[row.ym], day_index) if row.ym in expiries else np.nan
        for row in calls.itertuples(index=False)
    ]
    calls = calls[(calls["dte"] > HARD_DTE) & calls["delta"].between(0.25, 0.75)]
    calls = calls.sort_values(["code", "date"])
    calls["prev_code"] = calls.groupby("code")["code"].shift(1)
    for name in ("px", "S", "iv", "delta", "gamma", "vega", "theta"):
        calls[f"prev_{name}"] = calls.groupby("code")[name].shift(1)
    same = calls[calls["code"] == calls["prev_code"]].copy()
    same["dP"] = same["px"] - same["prev_px"]
    same["dS"] = same["S"] - same["prev_S"]
    same["dIV"] = same["iv"] - same["prev_iv"]
    predicted = (
        same["prev_delta"] * same["dS"]
        + 0.5 * same["prev_gamma"] * same["dS"] ** 2
        + same["prev_vega"] * same["dIV"]
        + same["prev_theta"] / ANN_DAYS
    )
    residual = same["dP"] - predicted
    after_delta = same["dP"] - same["prev_delta"] * same["dS"]
    explained = 0.5 * same["prev_gamma"] * same["dS"] ** 2 + same["prev_vega"] * same["dIV"] + same["prev_theta"] / ANN_DAYS
    valid = residual.replace([np.inf, -np.inf], np.nan).dropna()
    after = (after_delta - explained).replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "标的": prefix,
        "样本": int(len(valid)),
        "价格变动绝对误差中位数": float(valid.abs().median()) if len(valid) else None,
        "价格变动绝对误差均值": float(valid.abs().mean()) if len(valid) else None,
        "相关系数": float(np.corrcoef(same.loc[valid.index, "dP"], predicted.loc[valid.index])[0, 1]) if len(valid) > 5 else None,
        "去掉delta后的绝对误差中位数": float(after.abs().median()) if len(after) else None,
    }


def build_surface(chain: pd.DataFrame, expiries: dict[str, pd.Timestamp], day_index: dict) -> pd.DataFrame:
    frames = []
    for cp, target, role in (("C", 0.0, "atm_call"), ("P", 0.0, "atm_put"), ("P", -WING_TARGET, "wing_put"), ("C", WING_TARGET, "wing_call")):
        picked = nearest_options(chain, cp, target)
        if role.startswith("wing"):
            picked = picked[picked["dist"] <= WING_TOL]
        picked = picked.copy()
        picked["role"] = role
        frames.append(picked)
    surface = pd.concat(frames, ignore_index=True)
    surface["expiry"] = surface["ym"].map(expiries)
    surface = surface[surface["expiry"].notna()].copy()
    surface["dte"] = [
        sessions_between(pd.Timestamp(row.date), pd.Timestamp(row.expiry), day_index)
        for row in surface.itertuples(index=False)
    ]
    return surface


def surface_change(surface: pd.DataFrame, role: str) -> pd.DataFrame:
    frame = surface[surface["role"] == role].sort_values(["underlying", "ym", "date"]).copy()
    group = frame.groupby(["underlying", "ym"], sort=False)
    frame["prev_code"] = group["code"].shift(1)
    frame["prev_iv"] = group["iv"].shift(1)
    frame["prev_vega"] = group["vega"].shift(1)
    frame["prev_gamma"] = group["gamma"].shift(1)
    frame["prev_theta"] = group["theta"].shift(1)
    frame["prev_S"] = group["S"].shift(1)
    same = frame["code"] == frame["prev_code"]
    frame["dIV"] = np.where(same, frame["iv"] - frame["prev_iv"], np.nan)
    frame["dS"] = np.where(same, frame["S"] - frame["prev_S"], np.nan)
    frame["greek"] = np.where(
        same,
        0.5 * frame["prev_gamma"] * frame["dS"] ** 2 + frame["prev_vega"] * frame["dIV"] + frame["prev_theta"] / ANN_DAYS,
        np.nan,
    )
    return frame


def run_stack(returns: pd.DataFrame, surface_atm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dates = list(returns.index)
    values = {name: returns[name].to_numpy(dtype=float) for name in returns.columns}
    atm = surface_atm[surface_atm["role"] == "atm_call"].copy()
    front_ym = {}
    for day, part in atm[atm["dte"] > HARD_DTE].groupby("date"):
        chosen = part.sort_values("dte").drop_duplicates("underlying")
        front_ym[pd.Timestamp(day)] = {row.underlying: row.ym for row in chosen.itertuples(index=False)}
    greek_lookup = {}
    for row in atm.itertuples(index=False):
        greek_lookup[(row.underlying, pd.Timestamp(row.date), row.ym)] = row

    rows = []
    for i in range(STRESS_WINDOW, len(dates)):
        today = pd.Timestamp(dates[i])
        window = slice(i - CORR_WINDOW, i)
        stress = slice(i - STRESS_WINDOW, i)
        y = values["588000"]
        record = {"日期": today.strftime("%Y-%m-%d"), "r588000": float(y[i]) if np.isfinite(y[i]) else None}
        correlations = {}
        for left, right, key in (
            ("588000", "510050", "c_588_050"),
            ("588000", "510300", "c_588_300"),
            ("588000", "510500", "c_588_500"),
            ("510050", "510300", "c_050_300"),
            ("510050", "510500", "c_050_500"),
            ("510300", "510500", "c_300_500"),
            ("588000", "588080", "c_588_080"),
        ):
            correlations[key] = pearson(values[left][window], values[right][window])
            record[key] = correlations[key]
        triangles = {
            "510050": ("c_588_050", "c_588_300", "c_050_300"),
            "510300": ("c_588_300", "c_588_050", "c_050_300"),
            "510500": ("c_588_500", "c_588_300", "c_300_500"),
        }
        alphas = {}
        for hedge, keys in triangles.items():
            alphas[hedge] = shrink_alpha(correlations[keys[0]], correlations[keys[1]], correlations[keys[2]])
        # 510050 and 510300 share one triangle. Use one alpha for both of those betas.
        shared = shrink_alpha(correlations["c_588_050"], correlations["c_588_300"], correlations["c_050_300"])
        alphas["510050"] = shared
        alphas["510300"] = shared
        record["三角形_50_300失败"] = shared < 1 - 1e-9
        record["收缩_50_300"] = shared
        record["三角形_500失败"] = alphas["510500"] < 1 - 1e-9
        record["收缩_500"] = alphas["510500"]

        allowed = []
        for hedge in list(STACKS) + ["588080"]:
            beta = ols_beta(y[window], values[hedge][window])
            ratio, skipped = stress_ratio(y[stress], values[hedge][stress])
            alpha = 1.0 if hedge == "588080" else alphas[hedge]
            calm = beta * alpha if np.isfinite(beta) else np.nan
            gap = abs(calm - ratio) if np.isfinite(calm) and np.isfinite(ratio) else np.nan
            ok = bool(np.isfinite(gap) and gap <= GAP_LIMIT)
            h_short = larger_abs(calm, ratio)
            h_long = smaller_abs(calm, ratio)
            move = float(values[hedge][i]) if np.isfinite(values[hedge][i]) else np.nan
            record[f"平静_{hedge}"] = calm
            record[f"压力_{hedge}"] = ratio
            record[f"相差_{hedge}"] = gap
            record[f"允许_{hedge}"] = ok
            record[f"跳过压力日_{hedge}"] = skipped
            record[f"短翼比例_{hedge}"] = h_short
            record[f"长翼比例_{hedge}"] = h_long
            record[f"基差_规则_{hedge}"] = (y[i] - h_short * move) if ok and np.isfinite(h_short) and np.isfinite(move) else (y[i] if np.isfinite(y[i]) else np.nan)
            record[f"基差_平静_{hedge}"] = (y[i] - calm * move) if np.isfinite(calm) and np.isfinite(move) else np.nan
            record[f"基差_压力_{hedge}"] = (y[i] - ratio * move) if np.isfinite(ratio) and np.isfinite(move) else np.nan
            record[f"覆盖_平静_{hedge}"] = (calm * move / y[i]) if np.isfinite(calm) and np.isfinite(move) and np.isfinite(y[i]) and abs(y[i]) >= STRESS_FLOOR else np.nan
            record[f"覆盖_压力_{hedge}"] = (ratio * move / y[i]) if np.isfinite(ratio) and np.isfinite(move) and np.isfinite(y[i]) and abs(y[i]) >= STRESS_FLOOR else np.nan
            if hedge in STACKS and ok:
                allowed.append((gap, hedge, h_short))
        allowed.sort(key=lambda item: (item[0], STACKS.index(item[1]) if item[1] in STACKS else 9))
        if allowed:
            record["选用"] = allowed[0][1]
            record["选用比例"] = allowed[0][2]
            record["规则基差"] = y[i] - allowed[0][2] * values[allowed[0][1]][i]
        else:
            record["选用"] = ""
            record["选用比例"] = np.nan
            record["规则基差"] = y[i]
        record["无对冲基差"] = y[i]

        ym = front_ym.get(today, {}).get("588000")
        record["近月"] = ym
        if ym:
            for prefix in UNDERLYINGS:
                row = greek_lookup.get((prefix, today, ym))
                record[f"iv_{prefix}"] = None if row is None or not np.isfinite(row.iv) else float(row.iv)
                record[f"greek_{prefix}"] = None if row is None or not np.isfinite(row.greek) else float(row.greek)
                record[f"vega_{prefix}"] = None if row is None or not np.isfinite(row.prev_vega) else float(row.prev_vega)
        if record.get("选用") and ym:
            hedge = record["选用"]
            h = record["选用比例"]
            vega_y = record.get("vega_588000")
            vega_h = record.get(f"vega_{hedge}")
            greek_y = record.get("greek_588000")
            greek_h = record.get(f"greek_{hedge}")
            if vega_y and vega_h and greek_y is not None and greek_h is not None and vega_h > VEGA_MIN:
                n_hedge = STACK_CAP * abs(h) * vega_y / vega_h
                record["堆叠张数"] = n_hedge
                record["希腊盈亏"] = (-STACK_CAP * greek_y + n_hedge * greek_h) * MULTIPLIER
            else:
                record["堆叠张数"] = np.nan
                record["希腊盈亏"] = np.nan
        else:
            record["堆叠张数"] = np.nan
            record["希腊盈亏"] = np.nan
        rows.append(record)
    panel = pd.DataFrame(rows)
    if len(panel) > 1:
        for hedge in list(STACKS) + ["588080"]:
            panel[f"压力跳变_{hedge}"] = panel[f"压力_{hedge}"].diff().abs() > STRESS_JUMP
    return panel, {}


def basis_stats(series: pd.Series) -> dict:
    return distribution_block(series)


def worst_rows(panel: pd.DataFrame) -> list[dict]:
    worst = panel.nsmallest(10, "r588000")
    rows = []
    for row in worst.itertuples(index=False):
        item = {"日期": row.日期, "r588000": float(row.r588000)}
        for hedge in STACKS:
            item[f"允许_{hedge}"] = bool(getattr(row, f"允许_{hedge}"))
            item[f"平静_{hedge}"] = getattr(row, f"平静_{hedge}")
            item[f"压力_{hedge}"] = getattr(row, f"压力_{hedge}")
            item[f"覆盖_平静_{hedge}"] = getattr(row, f"覆盖_平静_{hedge}")
            item[f"覆盖_压力_{hedge}"] = getattr(row, f"覆盖_压力_{hedge}")
        item["选用"] = row.选用
        rows.append(item)
    return rows


def surface_summary(surface: pd.DataFrame, changes: pd.DataFrame) -> dict:
    front = surface[(surface["role"] == "atm_call") & (surface["dte"] > HARD_DTE)].sort_values("dte").drop_duplicates(["date", "underlying"])
    far = surface[(surface["role"] == "atm_call") & (surface["dte"] > HARD_DTE)].sort_values("dte").drop_duplicates(["date", "underlying"], keep="last")
    levels = []
    for prefix, part in front.groupby("underlying"):
        levels.append(
            {
                "标的": prefix,
                "近月平值认购隐含波动率中位数": float(part["iv"].median()),
                "天数": int(len(part)),
                "行权距离中位数": float(part["signed"].abs().median()),
            }
        )
    slopes = front[["date", "underlying", "ym", "iv"]].rename(columns={"ym": "ym_front", "iv": "iv_front"}).merge(
        far[["date", "underlying", "ym", "iv"]].rename(columns={"ym": "ym_far", "iv": "iv_far"}),
        on=["date", "underlying"],
    )
    slopes = slopes[slopes["ym_front"] != slopes["ym_far"]]
    slopes["term"] = slopes["iv_far"] - slopes["iv_front"]
    term_rows = []
    for prefix, part in slopes.groupby("underlying"):
        term_rows.append({"标的": prefix, "远月减近月中位数": float(part["term"].median()), "天数": int(len(part))})
    skew_rows = []
    wing_small = surface[surface["role"] == "wing_put"][["date", "underlying", "ym", "iv", "dte", "dist"]].rename(columns={"iv": "wing_iv"})
    front_small = front[["date", "underlying", "ym", "iv"]].rename(columns={"iv": "atm_iv"})
    skew = wing_small.merge(front_small, on=["date", "underlying", "ym"], how="inner")
    skew = skew[skew["dte"] > HARD_DTE]
    skew["skew"] = skew["wing_iv"] - skew["atm_iv"]
    for prefix, part in skew.groupby("underlying"):
        skew_rows.append(
            {
                "标的": prefix,
                "虚值认沽减平值认购_中位数": float(part["skew"].median()),
                "天数": int(len(part)),
            }
        )
    call_wing = surface[surface["role"] == "wing_call"][["date", "underlying", "ym", "iv", "dte"]].rename(columns={"iv": "wing_iv"})
    call_skew = call_wing.merge(front_small, on=["date", "underlying", "ym"], how="inner")
    call_skew = call_skew[call_skew["dte"] > HARD_DTE]
    call_skew["skew"] = call_skew["wing_iv"] - call_skew["atm_iv"]
    call_rows = []
    for prefix, part in call_skew.groupby("underlying"):
        call_rows.append({"标的": prefix, "虚值认购减平值认购_中位数": float(part["skew"].median()), "天数": int(len(part))})

    matched = front[front["underlying"] == "588000"][["date", "ym", "iv"]].rename(columns={"iv": "iv_588000"})
    gaps = []
    for prefix in STACKS:
        other = front[front["underlying"] == prefix][["date", "ym", "iv"]].rename(columns={"iv": "iv_other"})
        joined = matched.merge(other, on=["date", "ym"], how="inner")
        diff = (joined["iv_588000"] - joined["iv_other"]) * 100
        gaps.append(
            {
                "标的": prefix,
                "对齐天数": int(len(joined)),
                "588000减该标的_中位数_点": float(diff.median()) if len(diff) else None,
                "588000减该标的_p90_点": float(diff.abs().quantile(0.9)) if len(diff) else None,
            }
        )
    change = changes[changes["role"] == "atm_call"]
    front_keys = front[["date", "underlying", "ym"]]
    change = change.merge(front_keys, on=["date", "underlying", "ym"], how="inner")
    wide = change.pivot_table(index="date", columns="underlying", values="dIV", aggfunc="mean")
    corr = wide.corr()
    corr_rows = []
    for left in UNDERLYINGS:
        if left not in corr.columns:
            continue
        item = {"标的": left}
        for right in UNDERLYINGS:
            item[right] = None if right not in corr.columns or not np.isfinite(corr.loc[left, right]) else float(corr.loc[left, right])
        corr_rows.append(item)
    front = front.copy()
    front["年"] = pd.to_datetime(front["date"]).dt.year
    by_year = []
    for (year, prefix), part in front.groupby(["年", "underlying"]):
        by_year.append({"年": int(year), "标的": prefix, "近月平值认购中位数": float(part["iv"].median()), "天数": int(len(part))})
    return {
        "近月水平": levels,
        "期限斜度": term_rows,
        "认沽翼": skew_rows,
        "认购翼": call_rows,
        "与588000同月差": gaps,
        "近月隐含波动率日变化相关": corr_rows,
        "分年近月水平": by_year,
        "日变化样本": int(wide.dropna(how="all").shape[0]),
    }


def parity_snapshot(pair: pd.DataFrame) -> dict:
    front = pair[pair["dte"] > HARD_DTE].sort_values("dte").drop_duplicates("date")
    return {
        "近月天数": int(len(front)),
        "588000残差": distribution_block(front["resid_0"]),
        "588080残差": distribution_block(front["resid_8"]),
        "两边都在0.002内占比": float(((front["resid_0"].abs() <= 0.002) & (front["resid_8"].abs() <= 0.002)).mean()),
        "两边都在0.005内占比": float(((front["resid_0"].abs() <= 0.005) & (front["resid_8"].abs() <= 0.005)).mean()),
        "两边都在0.010内占比": float(((front["resid_0"].abs() <= 0.010) & (front["resid_8"].abs() <= 0.010)).mean()),
        "行权距离超过1%占比": float((front["mny_diff"] > MNY_GAP).mean()),
        "行权距离差中位数": float(front["mny_diff"].median()),
    }


def sign_agreement(call_pair: pd.DataFrame, put_pair: pd.DataFrame) -> dict:
    call_front = call_pair[call_pair["dte"] > HARD_DTE].sort_values("dte").drop_duplicates("date")
    put_front = put_pair[put_pair["dte"] > HARD_DTE].sort_values("dte").drop_duplicates("date")
    joined = call_front[["date", "iv_diff", "mny_diff"]].merge(
        put_front[["date", "iv_diff", "mny_diff"]], on="date", suffixes=("_call", "_put")
    )
    same = np.sign(joined["iv_diff_call"]) == np.sign(joined["iv_diff_put"])
    both = joined[(joined["mny_diff_call"] <= MNY_GAP) & (joined["mny_diff_put"] <= MNY_GAP)]
    same_both = np.sign(both["iv_diff_call"]) == np.sign(both["iv_diff_put"])
    return {
        "近月同时有认购和认沽的天数": int(len(joined)),
        "符号相同占比": float(same.mean()) if len(joined) else None,
        "行权距离都通过后的天数": int(len(both)),
        "行权距离都通过后符号相同占比": float(same_both.mean()) if len(both) else None,
        "认购减认沽波动率_588000中位数": float((call_front["iv_0"] - put_front.set_index("date").reindex(call_front["date"])["iv_0"]).median())
        if False
        else None,
    }


def call_put_gap(chains: dict[str, pd.DataFrame]) -> dict:
    rows = {}
    for prefix in PAIR:
        calls = nearest_options(chains[prefix], "C", 0.0)[["date", "ym", "iv", "k"]].rename(columns={"iv": "call_iv", "k": "call_k"})
        puts = nearest_options(chains[prefix], "P", 0.0)[["date", "ym", "iv", "k"]].rename(columns={"iv": "put_iv", "k": "put_k"})
        joined = calls.merge(puts, on=["date", "ym"])
        same_strike = joined[np.isclose(joined["call_k"], joined["put_k"])]
        gap = same_strike["call_iv"] - same_strike["put_iv"]
        rows[prefix] = {
            "同一行权价天数": int(len(same_strike)),
            "认购减认沽中位数": float(gap.median()) if len(gap) else None,
            "绝对差超过2点占比": float((gap.abs() > 0.02).mean()) if len(gap) else None,
        }
    return rows


def hedge_block(panel: pd.DataFrame, hedge: str) -> dict:
    allowed = panel[panel[f"允许_{hedge}"] == True]
    jump = panel[f"压力跳变_{hedge}"] if f"压力跳变_{hedge}" in panel else pd.Series(dtype=bool)
    return {
        "标的": hedge,
        "天数": int(len(panel)),
        "平静比例": distribution_block(panel[f"平静_{hedge}"]),
        "压力比例": distribution_block(panel[f"压力_{hedge}"]),
        "相差": distribution_block(panel[f"相差_{hedge}"]),
        "不允许占比": float((~panel[f"允许_{hedge}"]).mean()),
        "允许天数": int(panel[f"允许_{hedge}"].sum()),
        "压力比例为负占比": float((panel[f"压力_{hedge}"] < 0).mean()),
        "压力比例日变化超过0.20占比": float(jump.mean()) if len(jump) else None,
        "规则基差_允许日": basis_stats(panel.loc[panel[f"允许_{hedge}"], f"基差_规则_{hedge}"]),
        "规则基差_全部用未对冲填不允许日": basis_stats(panel[f"基差_规则_{hedge}"]),
        "总是平静比例的基差": basis_stats(panel[f"基差_平静_{hedge}"]),
        "总是压力比例的基差": basis_stats(panel[f"基差_压力_{hedge}"]),
        "无对冲": basis_stats(panel["r588000"]),
        "允许日规则基差标准差/无对冲标准差": (
            float(panel.loc[panel[f"允许_{hedge}"], f"基差_规则_{hedge}"].std(ddof=1) / panel["r588000"].std(ddof=1))
            if panel[f"允许_{hedge}"].sum() > 5
            else None
        ),
    }


def crash_coverage(panel: pd.DataFrame) -> dict:
    worst = panel.nsmallest(10, "r588000")
    out = {"天数": int(len(worst)), "588000对数收益均值": float(worst["r588000"].mean())}
    for hedge in STACKS:
        out[hedge] = {
            "允许天数": int(worst[f"允许_{hedge}"].sum()),
            "平静比例中位数": float(worst[f"平静_{hedge}"].median()),
            "压力比例中位数": float(worst[f"压力_{hedge}"].median()),
            "平静覆盖率均值": float(worst[f"覆盖_平静_{hedge}"].mean()),
            "压力覆盖率均值": float(worst[f"覆盖_压力_{hedge}"].mean()),
            "平静基差均值": float((worst["r588000"] - worst[f"平静_{hedge}"] * np.nan).mean()) if False else float(
                panel.loc[worst.index, f"基差_平静_{hedge}"].mean()
            ),
            "压力基差均值": float(panel.loc[worst.index, f"基差_压力_{hedge}"].mean()),
        }
    out["这些日子规则选用了堆叠的天数"] = int((worst["选用"] != "").sum())
    return out


def expiry_check(contract_map: dict, chain: pd.DataFrame, prefix: str) -> dict:
    last = chain.groupby("ym")["date"].max()
    compared = 0
    differ = 0
    examples = []
    for ym, expiry in contract_map.items():
        if ym not in last.index:
            continue
        compared += 1
        last_date = pd.Timestamp(last.loc[ym])
        if abs((pd.Timestamp(expiry) - last_date).days) > 3 and last_date < chain["date"].max():
            differ += 1
            if len(examples) < 5:
                examples.append({"到期月": ym, "合约表": pd.Timestamp(expiry).strftime("%Y-%m-%d"), "最后风险指标": last_date.strftime("%Y-%m-%d")})
    return {"标的": prefix, "比较月份": compared, "相差超过3天": differ, "例子": examples}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trading_days = load_trading_days()
    day_index = {pd.Timestamp(day).normalize(): index for index, day in enumerate(trading_days)}
    spots = load_spots()
    chains = {prefix: load_chain(prefix, with_bars=prefix in PAIR) for prefix in UNDERLYINGS}
    expiries = {
        "588000": contract_expiries("588000", trading_days),
        "588080": contract_expiries("588080", trading_days),
    }
    for prefix in STACKS:
        expiries[prefix] = surface_expiries(chains[prefix], trading_days)
    quotes = {}
    quotes.update(quote_map(chains["588000"]))
    quotes.update(quote_map(chains["588080"]))
    spots_lookup = spot_map(spots)

    call_pair = build_pair_candidates(chains, expiries, day_index, "C")
    put_pair = build_pair_candidates(chains, expiries, day_index, "P")
    call_trades, call_daily = run_book_clean(call_pair, quotes, spots_lookup, trading_days, day_index, expiries)
    put_trades, put_daily = run_book_clean(put_pair, quotes, spots_lookup, trading_days, day_index, expiries)

    call_front = call_pair[call_pair["dte"] > HARD_DTE].sort_values(["date", "dte"]).drop_duplicates("date")
    put_front = put_pair[put_pair["dte"] > HARD_DTE].sort_values(["date", "dte"]).drop_duplicates("date")
    mny_ok = call_front[call_front["mny_diff"] <= MNY_GAP]
    parity_ok = mny_ok[mny_ok["resid_0"].abs().le(PARITY_YUAN) & mny_ok["resid_8"].abs().le(PARITY_YUAN)]

    returns = np.log(spots.set_index("日期")[list(UNDERLYINGS)]).diff()
    returns = returns.dropna(how="any")
    surfaces = []
    calibrations = []
    for prefix in UNDERLYINGS:
        surface = build_surface(chains[prefix], expiries[prefix], day_index)
        pieces = [surface_change(surface, role) for role in ("atm_call", "atm_put", "wing_put", "wing_call")]
        changed = pd.concat(pieces, ignore_index=True)
        surfaces.append(changed)
        if prefix in PAIR:
            calibrations.append(calibrate(chains[prefix], expiries[prefix], day_index, prefix))
    surface = pd.concat(surfaces, ignore_index=True)
    stack_panel, _ = run_stack(returns, surface)
    surface_info = surface_summary(surface, surface)

    stack_summary = {
        "预热后天数": int(len(stack_panel)),
        "起点": stack_panel["日期"].iloc[0] if len(stack_panel) else None,
        "终点": stack_panel["日期"].iloc[-1] if len(stack_panel) else None,
        "无对冲": basis_stats(stack_panel["r588000"]),
        "三角形50与300失败占比": float(stack_panel["三角形_50_300失败"].mean()) if len(stack_panel) else None,
        "三角形含510500失败占比": float(stack_panel["三角形_500失败"].mean()) if len(stack_panel) else None,
        "规则下有堆叠的天数": int((stack_panel["选用"] != "").sum()) if len(stack_panel) else 0,
        "选用次数": {key: int(value) for key, value in stack_panel.loc[stack_panel["选用"] != "", "选用"].value_counts().items()},
        "规则基差": basis_stats(stack_panel["规则基差"]),
        "各对冲": [hedge_block(stack_panel, hedge) for hedge in list(STACKS) + ["588080"]],
        "样本内跌幅最大的10天": crash_coverage(stack_panel),
        "跌幅最大10天明细": worst_rows(stack_panel),
        "希腊字母近似": {
            "有数值的天数": int(stack_panel["希腊盈亏"].notna().sum()),
            "合计": float(stack_panel["希腊盈亏"].sum(min_count=1)) if stack_panel["希腊盈亏"].notna().any() else None,
            "中位数": float(stack_panel["希腊盈亏"].median()) if stack_panel["希腊盈亏"].notna().any() else None,
            "均值": float(stack_panel["希腊盈亏"].mean()) if stack_panel["希腊盈亏"].notna().any() else None,
        },
        "相关中位数": {
            key: float(stack_panel[key].median())
            for key in ("c_588_050", "c_588_300", "c_588_500", "c_050_300", "c_300_500", "c_588_080")
        },
    }

    summary = {
        "窗口": {
            "起点": pd.Timestamp(trading_days[0]).strftime("%Y-%m-%d"),
            "终点": pd.Timestamp(trading_days[-1]).strftime("%Y-%m-%d"),
            "交易日": int(len(trading_days)),
            "五只ETF都有收盘价的交易日": int(spots[list(UNDERLYINGS)].dropna().shape[0]),
        },
        "口径": {
            "融资利率": RATE,
            "分红现值": 0,
            "年化交易日": ANN_DAYS,
            "平价门_元每份": PARITY_YUAN,
            "开仓波动率差": ENTER_SPREAD,
            "收敛平仓": EXIT_SPREAD,
            "扩张平仓": "开仓差的两倍",
            "硬区域": f"剩余交易日不超过{HARD_DTE}",
            "行权距离差": MNY_GAP,
            "delta带宽": DELTA_BAND,
            "相关窗口": CORR_WINDOW,
            "压力窗口": STRESS_WINDOW,
            "压力天数": STRESS_DAYS,
            "两比例相差上限": GAP_LIMIT,
            "堆叠上限": STACK_CAP,
            "盈亏单位": "元，按卖出1张较贵合约、买入vega配比的较便宜合约",
            "未执行": [
                "买卖价差折成的波动率",
                "折溢价和申赎开关",
                "分红公告",
                "先平较薄一侧",
                "159915",
                "510050、510300、510500的合约成交价",
            ],
        },
        "认购认沽指标差": call_put_gap(chains),
        "符号是否一致": sign_agreement(call_pair, put_pair),
        "平价": {"认购近月": parity_snapshot(call_pair), "认沽近月": parity_snapshot(put_pair)},
        "认购近月漏斗": waterfall(call_front),
        "认沽近月漏斗": waterfall(put_front),
        "认购波动率差": {
            "近月全部": spread_distribution(call_front),
            "通过行权距离": spread_distribution(mny_ok),
            "通过行权距离和平价": spread_distribution(parity_ok),
        },
        "认沽波动率差": {
            "近月全部": spread_distribution(put_front),
            "通过行权距离和平价": spread_distribution(
                put_front[
                    (put_front["mny_diff"] <= MNY_GAP)
                    & put_front["resid_0"].abs().le(PARITY_YUAN)
                    & put_front["resid_8"].abs().le(PARITY_YUAN)
                ]
            ),
        },
        "认购账": book_summary(call_trades, call_daily, "C"),
        "认沽账": book_summary(put_trades, put_daily, "P"),
        "希腊字母校准": calibrations,
        "到期日核对": [
            expiry_check(expiries["588000"], chains["588000"], "588000"),
            expiry_check(expiries["588080"], chains["588080"], "588080"),
        ],
        "堆叠": stack_summary,
        "曲面": surface_info,
    }

    call_trades.to_csv(OUT / "s8_call_trades.csv", index=False, encoding="utf-8-sig")
    put_trades.to_csv(OUT / "s8_put_trades.csv", index=False, encoding="utf-8-sig")
    call_daily.to_csv(OUT / "s8_call_daily.csv", index=False, encoding="utf-8-sig")
    put_daily.to_csv(OUT / "s8_put_daily.csv", index=False, encoding="utf-8-sig")
    stack_panel.to_csv(OUT / "s8_stack_daily.csv", index=False, encoding="utf-8-sig")
    keep_surface = surface[surface["role"].isin(["atm_call", "wing_put", "wing_call"])][
        ["date", "underlying", "ym", "role", "k", "S", "iv", "delta", "vega", "dte", "dIV", "greek"]
    ]
    keep_surface.to_csv(OUT / "s8_surface_daily.csv", index=False, encoding="utf-8-sig")
    (OUT / "s8_summary.json").write_text(json.dumps(clean(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(clean({
        "认购漏斗": summary["认购近月漏斗"],
        "认购账": summary["认购账"],
        "认沽账": summary["认沽账"],
        "认购波动率差_平价后": summary["认购波动率差"]["通过行权距离和平价"],
        "堆叠允许": {item["标的"]: item["允许天数"] for item in summary["堆叠"]["各对冲"]},
        "不允许占比": {item["标的"]: item["不允许占比"] for item in summary["堆叠"]["各对冲"]},
        "跌幅10天": summary["堆叠"]["样本内跌幅最大的10天"],
        "曲面差": summary["曲面"]["与588000同月差"],
        "校准": summary["希腊字母校准"],
    }), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
