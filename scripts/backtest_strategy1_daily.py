#!/usr/bin/env python3
"""Strategy 1 on 588000, hedged once at the close.

The intraday band (delta 0.15, half an expected move, 11:20 and 14:50)
is not applied. Daily bars cannot show whether that band was touched.
See docs/01 and docs/09.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/huangtuo/option")
UNDERLYING = ROOT / "data/sse_option_daily/588000/underlying_daily.csv"
GREEKS = ROOT / "data/sse_option_daily/588000/greeks.csv"
BARS = ROOT / "data/sse_option_daily/588000/daily_bars.csv"
CONTRACTS = ROOT / "data/sse_option_daily/588000/contracts.csv"
S7_DAILY = ROOT / "data/studies/s7_barrier_daily.csv"
OUT_DAILY = ROOT / "data/studies/s1_discrete_daily.csv"
OUT_TRADES = ROOT / "data/studies/s1_discrete_trades.csv"
OUT_JSON = ROOT / "data/studies/s1_discrete_summary.json"

ANNUAL_DAYS = 242
MULT = 10_000
TICK = 0.001
HALF_SPREAD = TICK / 2.0
IMPACT = 0.001
UNIT_COST = HALF_SPREAD + IMPACT
HV_WINDOW = 20
GAP_WINDOW = 120
DTE_MIN = 5
DTE_MAX = 20
LONG_MARGIN = 0.02
TREND_MARGIN = 0.02
VR_TREND = 1.15
VR_RANGE = 0.85
JUMP = 0.08
ESTIMATOR_GAP = 0.03
IV_MAX = 1.0
EXPECTED_ABS = math.sqrt(2.0 / math.pi)
CODE_RE = re.compile(r"^588000([CP])\d{4}M(\d+)$")


def round_tick(price: float) -> float:
    from decimal import Decimal, ROUND_HALF_UP

    return float(Decimal(str(price)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def sample_std(values: np.ndarray) -> float:
    if len(values) < 2:
        return np.nan
    return float(np.std(values, ddof=1))


def ann_pair(values: np.ndarray) -> tuple[float, float]:
    """Demeaned and zero-mean annualized vol, as decimals."""
    if len(values) < 2 or not np.isfinite(values).all():
        return np.nan, np.nan
    demeaned = sample_std(values) * math.sqrt(ANNUAL_DAYS)
    zero_mean = float(np.sqrt(np.mean(values**2)) * math.sqrt(ANNUAL_DAYS))
    return demeaned, zero_mean


def variance_ratio(daily_log: np.ndarray) -> float:
    """var(overlapping 5-day sums) / (5 * var(1-day)), same 20-day window."""
    if len(daily_log) < 5 or not np.isfinite(daily_log).all():
        return np.nan
    var1 = float(np.var(daily_log, ddof=1))
    if not np.isfinite(var1) or var1 <= 0:
        return np.nan
    fives = np.array([daily_log[i : i + 5].sum() for i in range(len(daily_log) - 4)])
    var5 = float(np.var(fives, ddof=1))
    return var5 / (5.0 * var1)


def finite(value: float) -> bool:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    return obj


def load_market() -> pd.DataFrame:
    df = pd.read_csv(UNDERLYING, parse_dates=["日期"])
    for col in ("开盘", "收盘", "最高", "最低"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("日期").reset_index(drop=True)
    df["日期"] = df["日期"].dt.normalize()
    df["前收"] = df["收盘"].shift(1)
    df["收盘对数"] = np.log(df["收盘"] / df["前收"])
    df["日内对数"] = np.log(df["收盘"] / df["开盘"])
    df["隔夜对数"] = np.log(df["开盘"] / df["前收"])
    df["隔夜绝对"] = (df["开盘"] / df["前收"] - 1.0).abs()
    return df


def load_options(dates: pd.DatetimeIndex) -> tuple[dict, dict, dict]:
    day_arr = dates.to_numpy(dtype="datetime64[ns]")
    contracts = pd.read_csv(CONTRACTS, parse_dates=["到期日"])
    contracts["合约编码"] = contracts["合约编码"].astype(str)
    exp_by_id = (
        contracts.drop_duplicates("合约编码").set_index("合约编码")["到期日"].dt.normalize()
    )

    g = pd.read_csv(GREEKS)
    g["合约编码"] = g["合约编码"].astype(str)
    g["交易日"] = pd.to_datetime(g["交易日"]).dt.normalize()
    g["到期日"] = g["合约编码"].map(exp_by_id)
    parsed = g["合约交易代码"].astype(str).str.extract(CODE_RE)
    g["cp"] = parsed[0]
    g["k"] = pd.to_numeric(parsed[1], errors="coerce") / 1000.0
    for col in ("Delta", "Theta", "Gamma", "Vega", "隐含波动率"):
        g[col] = pd.to_numeric(g[col], errors="coerce")

    bars = pd.read_csv(BARS, usecols=["合约交易代码", "日期", "开盘", "收盘"])
    bars["日期"] = pd.to_datetime(bars["日期"]).dt.normalize()
    bars["开盘"] = pd.to_numeric(bars["开盘"], errors="coerce")
    bars["收盘"] = pd.to_numeric(bars["收盘"], errors="coerce")
    bar_map: dict[tuple[str, pd.Timestamp], tuple[float, float]] = {}
    for code, day, opn, cls in zip(
        bars["合约交易代码"].astype(str), bars["日期"], bars["开盘"], bars["收盘"]
    ):
        if finite(opn) and finite(cls) and opn > 0 and cls > 0:
            bar_map[(code, pd.Timestamp(day))] = (float(opn), float(cls))

    greek_map: dict[tuple[str, pd.Timestamp], tuple] = {}
    by_day: dict[pd.Timestamp, list] = {}
    for row in g.itertuples(index=False):
        code = str(row.合约交易代码)
        day = pd.Timestamp(row.交易日)
        delta = float(row.Delta) if finite(row.Delta) else np.nan
        theta = float(row.Theta) if finite(row.Theta) else np.nan
        gamma = float(row.Gamma) if finite(row.Gamma) else np.nan
        vega = float(row.Vega) if finite(row.Vega) else np.nan
        iv = float(row.隐含波动率) if finite(row.隐含波动率) else np.nan
        greek_map[(code, day)] = (delta, theta, gamma, vega, iv)
        if not finite(row.k) or row.cp not in ("C", "P") or pd.isna(row.到期日):
            continue
        exp = np.datetime64(pd.Timestamp(row.到期日).to_datetime64())
        exp_i = int(np.searchsorted(day_arr, exp, side="right") - 1)
        if exp_i < 0:
            continue
        by_day.setdefault(day, []).append(
            {
                "code": code,
                "cp": row.cp,
                "k": float(row.k),
                "exp_i": exp_i,
                "delta": delta,
                "theta": theta,
                "gamma": gamma,
                "vega": vega,
                "iv": iv,
            }
        )
    return greek_map, bar_map, by_day


def select_structure(
    rows: list[dict],
    bar_map: dict,
    day: pd.Timestamp,
    today_i: int,
    spot: float,
) -> dict | None:
    usable = []
    for row in rows:
        dte = row["exp_i"] - today_i
        if dte < DTE_MIN or dte > DTE_MAX:
            continue
        if not (0 < row["iv"] <= IV_MAX):
            continue
        if not finite(row["delta"]) or not (-1.05 <= row["delta"] <= 1.05):
            continue
        if not finite(row["gamma"]) or row["gamma"] <= 0:
            continue
        if not finite(row["vega"]) or row["vega"] <= 0:
            continue
        if not finite(row["theta"]):
            continue
        px = bar_map.get((row["code"], day))
        if px is None:
            continue
        usable.append({**row, "dte": dte, "open": px[0], "close": px[1]})
    if not usable:
        return None

    front = min(row["dte"] for row in usable)
    legs = [row for row in usable if row["dte"] == front]
    by_expiry: dict[int, dict[float, dict]] = {}
    for row in legs:
        bucket = by_expiry.setdefault(row["exp_i"], {}).setdefault(round(row["k"], 3), {})
        bucket[row["cp"]] = row
    # One expiry can share a DTE count with another only if both land on the same day.
    exp_i = min(by_expiry)
    pairs = by_expiry[exp_i]
    complete = []
    for strike, bucket in pairs.items():
        call = bucket.get("C")
        put = bucket.get("P")
        if call is None or put is None:
            continue
        if call["delta"] <= 0 or put["delta"] >= 0:
            continue
        complete.append((strike, call, put))
    if not complete:
        return None
    complete.sort(key=lambda item: (abs(item[0] - spot), item[0]))
    k0, c0, p0 = complete[0]
    kind = "straddle"
    call, put = c0, p0
    if len(complete) >= 2:
        k1, c1, p1 = complete[1]
        d0 = abs(k0 - spot)
        d1 = abs(k1 - spot)
        if abs(d0 - d1) <= 0.001 and min(d0, d1) >= 0.020:
            lo, hi = (k0, c0, p0), (k1, c1, p1)
            if lo[0] > hi[0]:
                lo, hi = hi, lo
            kind = "strangle"
            call, put = hi[1], lo[2]
    gamma = call["gamma"] + put["gamma"]
    vega = call["vega"] + put["vega"]
    theta = call["theta"] + put["theta"]
    delta = call["delta"] + put["delta"]
    iv = (call["iv"] + put["iv"]) / 2.0
    return {
        "kind": kind,
        "dte": int(call["dte"]),
        "exp_i": int(call["exp_i"]),
        "call_code": call["code"],
        "put_code": put["code"],
        "k_call": call["k"],
        "k_put": put["k"],
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "iv": iv,
        "call_iv": call["iv"],
        "put_iv": put["iv"],
        "call_open": call["open"],
        "call_close": call["close"],
        "put_open": put["open"],
        "put_close": put["close"],
        "call_delta": call["delta"],
        "put_delta": put["delta"],
        "call_vega": call["vega"],
        "put_vega": put["vega"],
        "call_theta": call["theta"],
        "put_theta": put["theta"],
    }


def build_panel(market: pd.DataFrame, greek_map, bar_map, by_day) -> list[dict]:
    dates = market["日期"]
    close = market["收盘"].to_numpy(float)
    open_ = market["开盘"].to_numpy(float)
    high = market["最高"].to_numpy(float)
    low = market["最低"].to_numpy(float)
    cc = market["收盘对数"].to_numpy(float)
    sess = market["日内对数"].to_numpy(float)
    overnight = market["隔夜对数"].to_numpy(float)
    gap_abs = market["隔夜绝对"].to_numpy(float)
    n = len(market)
    s7 = None
    if S7_DAILY.exists():
        s7 = pd.read_csv(S7_DAILY, parse_dates=["日期"])
        s7["日期"] = s7["日期"].dt.normalize()
        s7 = s7.set_index("日期")

    panel = []
    for i in range(n):
        day = pd.Timestamp(dates.iloc[i])
        spot = float(close[i])
        prev_close = float(close[i - 1]) if i else np.nan
        next_gap = int((dates.iloc[i + 1] - day).days) if i + 1 < n else 99
        prev_gap = int((day - dates.iloc[i - 1]).days) if i else 99
        row = {
            "date": day,
            "i": i,
            "spot": spot,
            "spot_open": float(open_[i]),
            "spot_high": float(high[i]),
            "spot_low": float(low[i]),
            "prev_close": prev_close,
            "cc": float(cc[i]) if finite(cc[i]) else np.nan,
            "sess": float(sess[i]) if finite(sess[i]) else np.nan,
            "overnight": float(overnight[i]) if finite(overnight[i]) else np.nan,
            "gap_abs": float(gap_abs[i]) if finite(gap_abs[i]) else np.nan,
            "next_gap_days": next_gap,
            "prev_gap_days": prev_gap,
            "can_enter": i < n - 1,
            "structure": None,
            "hv_cc_demean": np.nan,
            "hv_cc_zero": np.nan,
            "hv_sess_demean": np.nan,
            "hv_sess_zero": np.nan,
            "low_hv": np.nan,
            "high_hv": np.nan,
            "estimator_gap": np.nan,
            "half": False,
            "jump_window": False,
            "vr": np.nan,
            "q95": np.nan,
            "pk": np.nan,
            "cost_vol": np.nan,
            "literal_vol": np.nan,
            "threshold": np.nan,
            "spread": np.nan,
            "gap_error": np.nan,
            "excess": np.nan,
            "limit_room": np.nan,
            "at_limit": False,
            "long_signal": False,
            "short_signal": False,
            "s7_open_warn": False,
        }
        if i >= HV_WINDOW and np.isfinite(cc[i - HV_WINDOW + 1 : i + 1]).all():
            cc_win = cc[i - HV_WINDOW + 1 : i + 1]
            sess_win = sess[i - HV_WINDOW + 1 : i + 1]
            row["hv_cc_demean"], row["hv_cc_zero"] = ann_pair(cc_win)
            row["hv_sess_demean"], row["hv_sess_zero"] = ann_pair(sess_win)
            estimates = [row["hv_sess_demean"], row["hv_sess_zero"]]
            jump = np.abs(cc_win) > JUMP
            row["jump_window"] = bool(jump.any())
            if jump.any() and int((~jump).sum()) >= 10:
                filt_d, filt_z = ann_pair(sess_win[~jump])
                estimates.extend([filt_d, filt_z])
            estimates = [v for v in estimates if finite(v)]
            if estimates:
                row["low_hv"] = float(min(estimates))
                row["high_hv"] = float(max(estimates))
            if finite(row["hv_sess_demean"]) and finite(row["hv_sess_zero"]):
                row["estimator_gap"] = abs(row["hv_sess_zero"] - row["hv_sess_demean"])
                row["half"] = row["estimator_gap"] > ESTIMATOR_GAP
            row["vr"] = variance_ratio(cc_win)
            pk_win = (np.log(high[i - HV_WINDOW + 1 : i + 1] / low[i - HV_WINDOW + 1 : i + 1]) ** 2) / (
                4.0 * math.log(2.0)
            )
            if np.isfinite(pk_win).all():
                row["pk"] = float(np.sqrt(np.mean(pk_win) * ANNUAL_DAYS))
        if i >= GAP_WINDOW and np.isfinite(gap_abs[i - GAP_WINDOW + 1 : i + 1]).all():
            row["q95"] = float(np.quantile(gap_abs[i - GAP_WINDOW + 1 : i + 1], 0.95))
        if i and finite(prev_close) and prev_close > 0:
            up = round_tick(prev_close * 1.20)
            down = round_tick(prev_close * 0.80)
            row["limit_room"] = min(up - spot, spot - down) / prev_close
            row["at_limit"] = spot >= up - 1e-9 or spot <= down + 1e-9
        structure = select_structure(by_day.get(day, []), bar_map, day, i, spot)
        row["structure"] = structure
        if structure is not None and finite(row["low_hv"]):
            spread = row["low_hv"] - structure["iv"]
            row["spread"] = spread
            sigma = row["hv_sess_demean"]
            if finite(sigma) and sigma > 0 and structure["vega"] > 0:
                expected_ds = spot * (sigma / math.sqrt(ANNUAL_DAYS)) * EXPECTED_ABS
                shares = structure["gamma"] * expected_ds * MULT
                planned = max(structure["dte"] - 4, 1)
                row["cost_vol"] = (shares * UNIT_COST * planned) / (structure["vega"] * MULT)
                row["literal_vol"] = planned * UNIT_COST / structure["vega"]
                trend = TREND_MARGIN if finite(row["vr"]) and row["vr"] > VR_TREND else 0.0
                row["threshold"] = LONG_MARGIN + row["cost_vol"] + trend
                row["long_signal"] = bool(row["can_enter"] and spread >= row["threshold"])
            if (
                finite(row["high_hv"])
                and finite(row["q95"])
                and structure["iv"] > row["high_hv"]
                and structure["vega"] > 0
                and structure["gamma"] > 0
            ):
                excess = (structure["iv"] - row["high_hv"]) * structure["vega"] * MULT
                gap_px = spot * row["q95"]
                gap_error = 0.5 * structure["gamma"] * gap_px**2 * MULT
                gap_error += abs(structure["gamma"] * gap_px) * MULT * UNIT_COST
                row["excess"] = excess
                row["gap_error"] = gap_error
                room_ok = finite(row["limit_room"]) and row["limit_room"] >= 0.03 and not row["at_limit"]
                holiday = next_gap >= 4 or prev_gap >= 4
                row["short_signal"] = bool(
                    row["can_enter"] and excess > gap_error and room_ok and not holiday
                )
        if s7 is not None and day in s7.index:
            row["s7_open_warn"] = bool(s7.at[day, "开盘警告"])
        panel.append(row)
    return panel


def new_position(row: dict, direction: int, use_half: bool) -> dict:
    structure = row["structure"]
    size = 0.5 if use_half and row["half"] else 1.0
    hedge = -direction * structure["delta"] * MULT * size
    edge = 0.0
    if direction > 0 and finite(row["spread"]):
        edge = row["spread"] * structure["vega"] * MULT * size
    return {
        "direction": direction,
        "size": size,
        "kind": structure["kind"],
        "exp_i": structure["exp_i"],
        "call_code": structure["call_code"],
        "put_code": structure["put_code"],
        "k_call": structure["k_call"],
        "k_put": structure["k_put"],
        "entry_date": row["date"],
        "entry_spot": row["spot"],
        "entry_iv": structure["iv"],
        "entry_hv": row["low_hv"] if direction > 0 else row["high_hv"],
        "entry_spread": row["spread"] if direction > 0 else structure["iv"] - row["high_hv"],
        "entry_vr": row["vr"],
        "entry_edge": edge,
        "entry_gap_error": (row["gap_error"] if finite(row["gap_error"]) else 0.0) * size,
        "hedge": hedge,
        "call_prev": structure["call_close"],
        "put_prev": structure["put_close"],
        "theta": structure["theta"],
        "call_vega": structure["call_vega"],
        "put_vega": structure["put_vega"],
        "call_iv": structure["call_iv"],
        "put_iv": structure["put_iv"],
        "iv_ok": True,
        "entry_call": structure["call_close"],
        "entry_put": structure["put_close"],
        "opt_pnl": 0.0,
        "pnl": -abs(hedge) * UNIT_COST,
        "cost": abs(hedge) * UNIT_COST,
        "gap": 0.0,
        "theta_pnl": 0.0,
        "vega_pnl": 0.0,
        "resid": -abs(hedge) * UNIT_COST,
        "hold_days": 0,
        "missing": False,
    }


def close_trade(pos: dict, day: pd.Timestamp, reason: str, exit_spot: float) -> dict:
    return {
        "entry": pos["entry_date"],
        "exit": day,
        "direction": pos["direction"],
        "size": pos["size"],
        "kind": pos["kind"],
        "call_code": pos["call_code"],
        "put_code": pos["put_code"],
        "k_call": pos["k_call"],
        "k_put": pos["k_put"],
        "entry_spot": pos["entry_spot"],
        "exit_spot": exit_spot,
        "entry_iv": pos["entry_iv"],
        "entry_hv": pos["entry_hv"],
        "entry_spread": pos["entry_spread"],
        "entry_vr": pos["entry_vr"],
        "pnl": pos["pnl"],
        "cost": pos["cost"],
        "gap": pos["gap"],
        "theta": pos["theta_pnl"],
        "vega": pos["vega_pnl"],
        "resid": pos["resid"],
        "opt_pnl": pos["opt_pnl"],
        "hold_days": pos["hold_days"],
        "reason": reason,
        "entry_call": pos["entry_call"],
        "entry_put": pos["entry_put"],
        "exit_call": pos["call_prev"],
        "exit_put": pos["put_prev"],
    }


def mark_position(pos: dict, row: dict, greek_map, bar_map, rules: bool, last_day: bool) -> tuple[dict, str | None]:
    """Mark yesterday's close to today's close. Return components and an exit reason."""
    day = row["date"]
    call_px = bar_map.get((pos["call_code"], day))
    put_px = bar_map.get((pos["put_code"], day))
    call_g = greek_map.get((pos["call_code"], day))
    put_g = greek_map.get((pos["put_code"], day))
    missing = call_px is None or put_px is None
    if missing:
        call_open = max(row["spot_open"] - pos["k_call"], 0.0)
        call_close = max(row["spot"] - pos["k_call"], 0.0)
        put_open = max(pos["k_put"] - row["spot_open"], 0.0)
        put_close = max(pos["k_put"] - row["spot"], 0.0)
        pos["missing"] = True
    else:
        call_open, call_close = call_px
        put_open, put_close = put_px
    direction = pos["direction"]
    size = pos["size"]
    gap_opt = direction * ((call_open - pos["call_prev"]) + (put_open - pos["put_prev"])) * MULT * size
    sess_opt = direction * ((call_close - call_open) + (put_close - put_open)) * MULT * size
    gap_hedge = pos["hedge"] * (row["spot_open"] - row["prev_close"])
    sess_hedge = pos["hedge"] * (row["spot"] - row["spot_open"])
    theta_pnl = 0.0
    if finite(pos["theta"]) and abs(pos["theta"]) <= 2:
        theta_pnl = direction * pos["theta"] / ANNUAL_DAYS * MULT * size
    vega_pnl = 0.0
    today_iv_ok = False
    if call_g is not None and put_g is not None:
        call_iv, put_iv = call_g[4], put_g[4]
        today_iv_ok = finite(call_iv) and finite(put_iv) and 0 < call_iv <= IV_MAX and 0 < put_iv <= IV_MAX
        if today_iv_ok and pos["iv_ok"]:
            vega_pnl = direction * (
                pos["call_vega"] * (call_iv - pos["call_iv"]) + pos["put_vega"] * (put_iv - pos["put_iv"])
            ) * MULT * size
        if today_iv_ok:
            pos["call_iv"] = call_iv
            pos["put_iv"] = put_iv
            pos["call_vega"] = call_g[3]
            pos["put_vega"] = put_g[3]
            pos["iv_ok"] = True
        else:
            pos["iv_ok"] = False
        if finite(call_g[1]) and finite(put_g[1]) and abs(call_g[1] + put_g[1]) <= 2:
            pos["theta"] = call_g[1] + put_g[1]
    else:
        pos["iv_ok"] = False
    pos["call_prev"] = call_close
    pos["put_prev"] = put_close
    pos["hold_days"] += 1
    opt = gap_opt + sess_opt
    pos["opt_pnl"] += opt

    reason = None
    dte = pos["exp_i"] - row["i"]
    deltas_ok = (
        call_g is not None
        and put_g is not None
        and finite(call_g[0])
        and finite(put_g[0])
    )
    if missing or not deltas_ok:
        reason = "行情中断"
        target = 0.0
    elif dte < DTE_MIN:
        reason = "剩余期限短于5日"
        target = 0.0
    else:
        target = -direction * (call_g[0] + put_g[0]) * MULT * size
        if rules and direction < 0 and (row["at_limit"] or (finite(row["limit_room"]) and row["limit_room"] < 0.01)):
            reason = "涨跌停"
            target = 0.0
        elif rules and direction < 0 and row["next_gap_days"] >= 4:
            reason = "长假前"
            target = 0.0
        elif rules and direction < 0 and (gap_opt + sess_opt + gap_hedge + sess_hedge) <= -pos["entry_gap_error"]:
            reason = "单日亏损达到跳空备抵"
            target = 0.0
        elif rules and direction < 0 and finite(row["high_hv"]) and row["structure"] is not None:
            if row["structure"]["iv"] <= row["high_hv"]:
                reason = "隐含波动率回到历史波动率以下"
                target = 0.0
        elif rules and direction > 0 and pos["entry_edge"] > 0 and (
            pos["cost"] + abs(target - pos["hedge"]) * UNIT_COST >= pos["entry_edge"]
        ):
            reason = "成本吃掉价差"
            target = 0.0
        elif rules and direction > 0 and finite(row["low_hv"]) and row["structure"] is not None:
            if row["low_hv"] < row["structure"]["iv"]:
                reason = "波动率差消失"
                target = 0.0
    if last_day and reason is None:
        reason = "样本结束"
        target = 0.0
    cost = abs(target - pos["hedge"]) * UNIT_COST
    gap = gap_opt + gap_hedge
    resid = sess_opt + sess_hedge - theta_pnl - vega_pnl - cost
    total = gap + theta_pnl + vega_pnl + resid
    pos["hedge"] = target
    pos["pnl"] += total
    pos["cost"] += cost
    pos["gap"] += gap
    pos["theta_pnl"] += theta_pnl
    pos["vega_pnl"] += vega_pnl
    pos["resid"] += resid
    parts = {
        "gap": gap,
        "theta": theta_pnl,
        "vega": vega_pnl,
        "resid": resid,
        "cost": cost,
        "total": total,
        "opt": opt,
    }
    return parts, reason


def run_book(panel: list[dict], greek_map, bar_map, mode: str) -> tuple[list[dict], list[dict]]:
    pos = None
    daily = []
    trades = []
    last_i = len(panel) - 1
    rules = mode == "signal"
    for row in panel:
        parts = {"gap": 0.0, "theta": 0.0, "vega": 0.0, "resid": 0.0, "cost": 0.0, "total": 0.0}
        held_today = pos is not None
        direction = 0
        # A stop means flat into the next open. Rolling because DTE left the
        # window can still open the next expiry at this same close.
        blocked = False
        if pos is not None:
            direction = pos["direction"]
            marked, reason = mark_position(pos, row, greek_map, bar_map, rules, row["i"] == last_i)
            for key in parts:
                parts[key] += marked[key]
            if reason is not None:
                trades.append(close_trade(pos, row["date"], reason, row["spot"]))
                pos = None
                direction = 0
                blocked = reason != "剩余期限短于5日"
        if pos is None and not blocked and row["can_enter"] and row["structure"] is not None:
            enter = None
            if mode == "always_long":
                enter = 1
            elif mode == "always_short":
                enter = -1
            elif mode == "signal":
                if row["long_signal"]:
                    enter = 1
                elif row["short_signal"]:
                    enter = -1
            if enter is not None:
                pos = new_position(row, enter, use_half=rules)
                parts["cost"] += pos["cost"]
                parts["resid"] += pos["resid"]
                parts["total"] += pos["pnl"]
                direction = enter
        daily.append(
            {
                "date": row["date"],
                "direction": direction if pos is not None else 0,
                "in_market": held_today or pos is not None,
                **parts,
            }
        )
    if pos is not None:
        trades.append(close_trade(pos, panel[-1]["date"], "样本结束", panel[-1]["spot"]))
    return daily, trades


def max_drawdown(pnl: np.ndarray) -> float:
    if len(pnl) == 0:
        return 0.0
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(cum)
    return float((cum - peak).min())


def frac_positive(pnl: np.ndarray) -> float:
    if len(pnl) == 0 or np.all(pnl == 0):
        return np.nan
    cum = np.cumsum(pnl)
    active = np.nonzero(pnl)[0]
    if len(active) == 0:
        return np.nan
    window = cum[active[0] :]
    return float(np.mean(window > 0))


def book_stats(panel: list[dict], daily: list[dict], trades: list[dict], market: pd.DataFrame) -> dict:
    frame = pd.DataFrame(daily)
    total = float(frame["total"].sum())
    cost = float(frame["cost"].sum())
    trade_pnl = [t["pnl"] for t in trades]
    wins = sum(1 for value in trade_pnl if value > 0)
    yearly = (
        frame.assign(year=frame["date"].dt.year)
        .groupby("year")["total"]
        .sum()
        .round(2)
        .to_dict()
    )
    reasons: dict[str, int] = {}
    for trade in trades:
        reasons[trade["reason"]] = reasons.get(trade["reason"], 0) + 1
    worst_idx = frame["total"].nsmallest(5).index
    best_idx = frame["total"].nlargest(5).index
    by_date = {row["date"]: row for row in panel}

    def snap(idx) -> list[dict]:
        out = []
        for i in idx:
            item = frame.loc[i]
            src = by_date[item["date"]]
            out.append(
                {
                    "date": item["date"],
                    "total": float(item["total"]),
                    "gap": float(item["gap"]),
                    "theta": float(item["theta"]),
                    "vega": float(item["vega"]),
                    "resid": float(item["resid"]),
                    "cost": float(item["cost"]),
                    "overnight": src["overnight"],
                    "gap_abs": src["gap_abs"],
                    "direction": int(item["direction"]),
                }
            )
        return out

    sess = market.set_index("日期")["日内对数"]
    realized = []
    for trade in trades:
        if trade["direction"] <= 0:
            continue
        sl = sess.loc[(sess.index > trade["entry"]) & (sess.index <= trade["exit"])].dropna()
        if len(sl) < 5:
            continue
        realized_vol = float(np.std(sl.to_numpy(), ddof=1) * math.sqrt(ANNUAL_DAYS))
        realized.append(
            {
                "pnl": trade["pnl"],
                "edge": realized_vol - trade["entry_iv"],
                "above": realized_vol > trade["entry_iv"],
            }
        )
    above = [item["pnl"] for item in realized if item["above"]]
    below = [item["pnl"] for item in realized if not item["above"]]
    def side_spearman(direction: int) -> float:
        subset = [t for t in trades if t["direction"] == direction]
        if len(subset) < 8:
            return np.nan
        spreads = pd.Series([t["entry_spread"] for t in subset], dtype=float)
        pnls = pd.Series([t["pnl"] for t in subset], dtype=float)
        if spreads.nunique() <= 1 or pnls.nunique() <= 1:
            return np.nan
        return float(spreads.corr(pnls, method="spearman"))
    long_total = sum(t["pnl"] for t in trades if t["direction"] > 0)
    short_total = sum(t["pnl"] for t in trades if t["direction"] < 0)
    holds = [t["hold_days"] for t in trades]
    ident_errors = []
    for trade in trades:
        telescoping = trade["direction"] * (
            (trade["exit_call"] - trade["entry_call"]) + (trade["exit_put"] - trade["entry_put"])
        ) * MULT * trade["size"]
        ident_errors.append(abs(telescoping - trade["opt_pnl"]))
    return {
        "total": total,
        "cost": cost,
        "gross": total + cost,
        "n_trades": len(trades),
        "n_long": sum(1 for t in trades if t["direction"] > 0),
        "n_short": sum(1 for t in trades if t["direction"] < 0),
        "days_in_market": int(frame["in_market"].sum()),
        "win_trades": wins,
        "median_trade": float(np.median(trade_pnl)) if trade_pnl else None,
        "mean_trade": float(np.mean(trade_pnl)) if trade_pnl else None,
        "median_hold": float(np.median(holds)) if holds else None,
        "max_dd": max_drawdown(frame["total"].to_numpy()),
        "frac_days_cum_positive": frac_positive(frame["total"].to_numpy()),
        "columns": {
            "gap": float(frame["gap"].sum()),
            "theta": float(frame["theta"].sum()),
            "vega": float(frame["vega"].sum()),
            "resid": float(frame["resid"].sum()),
        },
        "yearly": yearly,
        "reasons": reasons,
        "worst": snap(worst_idx),
        "best": snap(best_idx),
        "spearman_long": side_spearman(1),
        "spearman_short": side_spearman(-1),
        "long_total": long_total,
        "short_total": short_total,
        "realized_n": len(realized),
        "realized_above_n": len(above),
        "realized_above_mean": float(np.mean(above)) if above else None,
        "realized_below_mean": float(np.mean(below)) if below else None,
        "option_identity_max": float(max(ident_errors)) if ident_errors else 0.0,
        "column_error_max": float(
            (frame["gap"] + frame["theta"] + frame["vega"] + frame["resid"] - frame["total"]).abs().max()
        ),
    }


def distribution(series: pd.Series) -> dict:
    s = series.dropna()
    if s.empty:
        return {"n": 0}
    return {
        "n": int(s.shape[0]),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "p25": float(s.quantile(0.25)),
        "p75": float(s.quantile(0.75)),
    }


def diagnostics(panel: list[dict], market: pd.DataFrame) -> dict:
    frame = pd.DataFrame([{k: v for k, v in row.items() if k != "structure"} | {
        "has_structure": row["structure"] is not None,
        "kind": None if row["structure"] is None else row["structure"]["kind"],
        "iv": np.nan if row["structure"] is None else row["structure"]["iv"],
        "dte": np.nan if row["structure"] is None else row["structure"]["dte"],
        "gamma": np.nan if row["structure"] is None else row["structure"]["gamma"],
        "vega": np.nan if row["structure"] is None else row["structure"]["vega"],
    } for row in panel])
    ready = frame[frame["hv_sess_demean"].notna()]
    structured = ready[ready["has_structure"]]
    cc = market["收盘对数"].dropna()
    sess = market["日内对数"].dropna()
    night = market["隔夜对数"].dropna()
    var_night = float(night.var(ddof=1))
    var_sess = float(sess.var(ddof=1))
    pk = (np.log(market["最高"] / market["最低"]) ** 2) / (4.0 * math.log(2.0))
    long_days = structured[structured["long_signal"]]
    short_days = structured[structured["short_signal"]]
    short_blocked = int(short_days["s7_open_warn"].sum()) if len(short_days) else 0
    return {
        "n_days": int(len(frame)),
        "start": frame["date"].iloc[0],
        "end": frame["date"].iloc[-1],
        "structure_days": int(frame["has_structure"].sum()),
        "straddle_days": int((frame["kind"] == "straddle").sum()),
        "strangle_days": int((frame["kind"] == "strangle").sum()),
        "hv_ready_days": int(len(ready)),
        "cc_hv": distribution(ready["hv_cc_demean"]),
        "cc_hv_zero": distribution(ready["hv_cc_zero"]),
        "sess_hv": distribution(ready["hv_sess_demean"]),
        "sess_hv_zero": distribution(ready["hv_sess_zero"]),
        "cc_estimator_gap_gt_3pts": float((ready["hv_cc_zero"] - ready["hv_cc_demean"]).abs().gt(0.03).mean()),
        "sess_estimator_gap_gt_3pts": float(ready["estimator_gap"].gt(0.03).mean()),
        "jump_windows": int(ready["jump_window"].sum()),
        "iv": distribution(structured["iv"]),
        "spread": distribution(structured["spread"]),
        "spread_gt_0": float((structured["spread"] > 0).mean()) if len(structured) else None,
        "spread_gt_2pts": float((structured["spread"] > 0.02).mean()) if len(structured) else None,
        "spread_gt_5pts": float((structured["spread"] > 0.05).mean()) if len(structured) else None,
        "vr": distribution(ready["vr"]),
        "vr_below": float((ready["vr"] < VR_RANGE).mean()),
        "vr_above": float((ready["vr"] > VR_TREND).mean()),
        "q95": distribution(frame["q95"]),
        "cost_vol": distribution(structured["cost_vol"]),
        "literal_vol": distribution(structured["literal_vol"]),
        "threshold": distribution(structured["threshold"]),
        "full_cc": float(cc.std(ddof=1) * math.sqrt(ANNUAL_DAYS)),
        "full_cc_zero": float(np.sqrt(np.mean(cc.to_numpy() ** 2)) * math.sqrt(ANNUAL_DAYS)),
        "full_sess": float(sess.std(ddof=1) * math.sqrt(ANNUAL_DAYS)),
        "full_night": float(night.std(ddof=1) * math.sqrt(ANNUAL_DAYS)),
        "overnight_var_share": var_night / (var_night + var_sess),
        "full_pk": float(np.sqrt(pk.mean() * ANNUAL_DAYS)),
        "pk_above_sess_5pts": float(
            (ready["pk"] > ready["hv_sess_demean"] + 0.05).mean()
        ),
        "long_signal_days": int(structured["long_signal"].sum()),
        "short_signal_days": int(structured["short_signal"].sum()),
        "short_signal_s7_warn": short_blocked,
        "half_days": int(structured["half"].sum()) if len(structured) else 0,
        "holiday_eve": int((frame["next_gap_days"] >= 4).sum()),
        "limit_room_lt_3pct": int(((frame["limit_room"] < 0.03) | frame["at_limit"]).sum()),
        "both_signals": int((structured["long_signal"] & structured["short_signal"]).sum()),
    }


def export_daily(panel, books: dict[str, list[dict]]) -> None:
    rows = []
    for row, *book_rows in zip(panel, *(books[name] for name in ("always_long", "always_short", "signal"))):
        structure = row["structure"] or {}
        item = {
            "日期": row["date"].strftime("%Y-%m-%d"),
            "收盘": row["spot"],
            "开盘": row["spot_open"],
            "结构": structure.get("kind"),
            "剩余交易日": structure.get("dte"),
            "认购行权价": structure.get("k_call"),
            "认沽行权价": structure.get("k_put"),
            "平值隐含波动率": structure.get("iv"),
            "历史波动_收盘去均值": row["hv_cc_demean"],
            "历史波动_收盘零均值": row["hv_cc_zero"],
            "历史波动_日内去均值": row["hv_sess_demean"],
            "历史波动_日内零均值": row["hv_sess_zero"],
            "偏低历史波动": row["low_hv"],
            "偏高历史波动": row["high_hv"],
            "波动率价差": row["spread"],
            "方差比": row["vr"],
            "跳空95": row["q95"],
            "成本波动率": row["cost_vol"],
            "字面成本波动率": row["literal_vol"],
            "Parkinson": row["pk"],
            "半仓": row["half"],
            "多信号": row["long_signal"],
            "空信号": row["short_signal"],
            "隔夜绝对收益": row["gap_abs"],
        }
        for name, book in zip(("对照多", "对照空", "规则"), book_rows):
            item[f"{name}_方向"] = book["direction"]
            item[f"{name}_盈亏"] = book["total"]
            item[f"{name}_隔夜"] = book["gap"]
            item[f"{name}_时间"] = book["theta"]
            item[f"{name}_波动率"] = book["vega"]
            item[f"{name}_残差"] = book["resid"]
            item[f"{name}_成本"] = book["cost"]
        rows.append(item)
    pd.DataFrame(rows).to_csv(OUT_DAILY, index=False)


def export_trades(trades_by_book: dict[str, list[dict]]) -> None:
    rows = []
    for name, trades in trades_by_book.items():
        for trade in trades:
            rows.append(
                {
                    "账本": name,
                    "开仓": trade["entry"].strftime("%Y-%m-%d"),
                    "平仓": trade["exit"].strftime("%Y-%m-%d"),
                    "方向": trade["direction"],
                    "张数": trade["size"],
                    "结构": trade["kind"],
                    "认购": trade["call_code"],
                    "认沽": trade["put_code"],
                    "认购行权价": trade["k_call"],
                    "认沽行权价": trade["k_put"],
                    "开仓现货": trade["entry_spot"],
                    "平仓现货": trade["exit_spot"],
                    "开仓隐含波动率": trade["entry_iv"],
                    "开仓历史波动": trade["entry_hv"],
                    "开仓价差": trade["entry_spread"],
                    "开仓方差比": trade["entry_vr"],
                    "持有交易日": trade["hold_days"],
                    "盈亏": trade["pnl"],
                    "成本": trade["cost"],
                    "隔夜": trade["gap"],
                    "时间": trade["theta"],
                    "波动率": trade["vega"],
                    "残差": trade["resid"],
                    "权利金盯市": trade["opt_pnl"],
                    "出场": trade["reason"],
                }
            )
    pd.DataFrame(rows).to_csv(OUT_TRADES, index=False)


def main() -> None:
    market = load_market()
    greek_map, bar_map, by_day = load_options(market["日期"])
    panel = build_panel(market, greek_map, bar_map, by_day)
    modes = ("always_long", "always_short", "signal")
    daily_by = {}
    trades_by = {}
    for mode in modes:
        daily_by[mode], trades_by[mode] = run_book(panel, greek_map, bar_map, mode)
    stats = {mode: book_stats(panel, daily_by[mode], trades_by[mode], market) for mode in modes}
    summary = {
        "label": "日频一次",
        "annual_days": ANNUAL_DAYS,
        "unit_cost": UNIT_COST,
        "diagnostics": diagnostics(panel, market),
        "books": stats,
        "symmetry_gross": stats["always_long"]["gross"] + stats["always_short"]["gross"],
    }
    OUT_DAILY.parent.mkdir(parents=True, exist_ok=True)
    export_daily(panel, daily_by)
    export_trades(
        {"对照多": trades_by["always_long"], "对照空": trades_by["always_short"], "规则": trades_by["signal"]}
    )
    OUT_JSON.write_text(json.dumps(clean(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    for mode in modes:
        book = stats[mode]
        print(
            mode,
            "total",
            round(book["total"], 1),
            "cost",
            round(book["cost"], 1),
            "trades",
            book["n_trades"],
            "ident",
            round(book["option_identity_max"], 4),
            "col",
            round(book["column_error_max"], 6),
        )
    print("symmetry", round(summary["symmetry_gross"], 4))
    diag = summary["diagnostics"]
    print(
        "signals",
        diag["long_signal_days"],
        diag["short_signal_days"],
        "structure",
        diag["structure_days"],
        "spread_median",
        None if diag["spread"].get("median") is None else round(diag["spread"]["median"], 4),
    )


if __name__ == "__main__":
    main()
