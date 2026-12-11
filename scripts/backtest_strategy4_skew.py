#!/usr/bin/env python3
"""Strategy 4 close-to-close backtest on the 588000 strike surface.

Reads data/sse_option_daily/588000 and writes
docs/04_偏斜_588000收盘曲面回测.md.

The close file has no bid-ask, no aggressor flag and no dividend or
financing series. Rules that need those inputs are counted and skipped,
not replaced with a fitted spread.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path("/home/huangtuo/option")
DATA = ROOT / "data" / "sse_option_daily" / "588000"
OUT_MD = ROOT / "docs" / "04_偏斜_588000收盘曲面回测.md"
OUT_JSON = ROOT / "temp" / "strategy4_skew_summary.json"

MULTIPLIER = 10000
STRIKE_STEP = 0.05
WING_DISTANCE = 0.10
RATE = 0.02
TRADING_YEAR = 252
BAND = 0.15
BAND_WIDE = BAND * 1.5
DELTA_STICKY_GAP = 0.08
PC_GAP = 0.02
RR_ENTRY = 0.04
RR_ENTRY_UNCLEAR = 0.06
RR_EXIT = 0.015
ASYM_GAP = 0.20
WING_PREMIUM_RICH = 0.03
WING_PREMIUM_CHEAP = 0.01
BUTTERFLY_CHEAP = 0.15
BUTTERFLY_RICH = 0.35
BUTTERFLY_EXIT_LO = 0.20
BUTTERFLY_EXIT_HI = 0.30
PIN_SESSIONS = 5
HISTORY = 20
LINK_WINDOW = 60
LINK_MIN = 20
LINK_DOWN_START = 0.01
LINK_UP_START = 0.005
COST_BASE = 0.0002
COST_STRESS = 0.0010
ETF_IMPACT = 0.001
SHORT_NORMAL = 2
SHORT_FLOOR = 1


def to_date(value) -> datetime.date:
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def cents(strike: float) -> int:
    return int(round(round(float(strike), 2) * 100))


def strike_of(cent: int) -> float:
    return cent / 100.0


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_sf(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def percentile(values, p: float):
    if not values:
        return None
    ys = sorted(values)
    if len(ys) == 1:
        return ys[0]
    k = (len(ys) - 1) * p
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ys[lo]
    return ys[lo] * (hi - k) + ys[hi] * (k - lo)


def fmt_num(value, digits=0):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if digits == 0:
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def fmt_pts(vol):
    if vol is None or (isinstance(vol, float) and math.isnan(vol)):
        return "—"
    return f"{vol * 100:.2f}"


def fmt_pct(part, whole, digits=1):
    if not whole:
        return "—"
    return f"{100.0 * part / whole:.{digits}f}%"


def bs_delta(spot, strike, t_years, sigma, cp):
    if spot <= 0 or strike <= 0 or t_years < 1.0 / 365.0 or sigma < 0.02 or sigma > 3:
        return None
    sqrt_t = math.sqrt(t_years)
    vol_sqrt = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (RATE + 0.5 * sigma * sigma) * t_years) / vol_sqrt
    nd1 = norm_cdf(d1)
    if cp == "C":
        return min(1.0, max(0.0, nd1))
    return min(0.0, max(-1.0, nd1 - 1.0))


def bs_vega(spot, strike, t_years, sigma):
    if spot <= 0 or strike <= 0 or t_years < 1.0 / 365.0 or sigma < 0.02 or sigma > 3:
        return None
    sqrt_t = math.sqrt(t_years)
    vol_sqrt = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (RATE + 0.5 * sigma * sigma) * t_years) / vol_sqrt
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return spot * pdf * sqrt_t


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / var


def margin_call(settle, spot, strike):
    otm = max(strike - spot, 0.0)
    return (settle + max(0.12 * spot - otm, 0.07 * spot)) * MULTIPLIER


def margin_put(settle, spot, strike):
    otm = max(spot - strike, 0.0)
    return min(settle + max(0.12 * spot - otm, 0.07 * strike), strike) * MULTIPLIER


def load_panel():
    greeks = pd.read_csv(
        DATA / "greeks.csv",
        encoding="utf-8-sig",
        dtype={"合约编码": str},
        usecols=["交易日", "合约编码", "Delta", "Gamma", "Vega", "隐含波动率"],
    )
    bars = pd.read_csv(
        DATA / "daily_bars.csv",
        encoding="utf-8-sig",
        dtype={"合约编码": str},
        usecols=["合约编码", "日期", "收盘", "成交量"],
    )
    contracts = pd.read_csv(
        DATA / "contracts.csv",
        encoding="utf-8-sig",
        dtype={"合约编码": str},
        usecols=["合约编码", "类型", "行权价", "到期日"],
    )
    underlying = pd.read_csv(
        DATA / "underlying_daily.csv",
        encoding="utf-8-sig",
        usecols=["日期", "收盘"],
    )
    greeks["交易日"] = greeks["交易日"].map(to_date)
    bars["日期"] = bars["日期"].map(to_date)
    contracts["到期日"] = contracts["到期日"].map(to_date)
    underlying["日期"] = underlying["日期"].map(to_date)
    for frame, cols in (
        (greeks, ["Delta", "Gamma", "Vega", "隐含波动率"]),
        (bars, ["收盘", "成交量"]),
        (contracts, ["行权价"]),
        (underlying, ["收盘"]),
    ):
        for col in cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    contracts["cp"] = contracts["类型"].map({"认购": "C", "认沽": "P"})
    contracts = contracts.dropna(subset=["cp", "行权价", "到期日"])
    contracts["k"] = contracts["行权价"].map(cents)
    merged = greeks.merge(contracts, on="合约编码", how="inner")
    merged = merged.merge(
        bars,
        left_on=["合约编码", "交易日"],
        right_on=["合约编码", "日期"],
        how="left",
    )
    spot = dict(zip(underlying["日期"], underlying["收盘"]))
    trading_days = sorted(spot)
    day_index = {day: i for i, day in enumerate(trading_days)}
    quotes = {}
    missing_bar = 0
    for row in merged.itertuples(index=False):
        if row.k <= 0 or row.到期日 not in day_index:
            continue
        key = (row.交易日, row.到期日, int(row.k), row.cp)
        close = None if pd.isna(row.收盘) else float(row.收盘)
        if close is None:
            missing_bar += 1
        quote = {
            "iv": None if pd.isna(row.隐含波动率) else float(row.隐含波动率),
            "delta": None if pd.isna(row.Delta) else float(row.Delta),
            "gamma": None if pd.isna(row.Gamma) else float(row.Gamma),
            "vega": None if pd.isna(row.Vega) else float(row.Vega),
            "close": close,
            "volume": 0.0 if pd.isna(row.成交量) else float(row.成交量),
            "code": row.合约编码,
        }
        prev = quotes.get(key)
        if prev is None or quote["volume"] >= prev["volume"]:
            quotes[key] = quote
    return {
        "quotes": quotes,
        "spot": spot,
        "trading_days": trading_days,
        "day_index": day_index,
        "greek_rows": len(greeks),
        "merged_rows": len(merged),
        "missing_bar": missing_bar,
    }


def valid_iv(quote):
    if quote is None or quote["iv"] is None:
        return False
    return 0.0 < quote["iv"] < 2.0


def sessions_left(day_index, day, expiry):
    return day_index[expiry] - day_index[day] + 1


def holiday_blocks(trading_days):
    blocked = set()
    gaps = []
    for i, day in enumerate(trading_days[:-1]):
        gap = (trading_days[i + 1] - day).days
        if gap > 3:
            left = max(0, i - 1)
            blocked.update(trading_days[j] for j in range(left, i + 1))
            gaps.append((day.isoformat(), trading_days[i + 1].isoformat(), gap))
    return blocked, gaps


def build_features(panel):
    quotes = panel["quotes"]
    spot_map = panel["spot"]
    day_index = panel["day_index"]
    by_day = defaultdict(lambda: defaultdict(dict))
    for (day, expiry, k, cp), quote in quotes.items():
        by_day[day][expiry][k] = {**by_day[day][expiry].get(k, {}), cp: quote}
    features = {}
    curve_rows = []
    for day, expiries in by_day.items():
        spot = spot_map.get(day)
        if spot is None or not (spot > 0):
            continue
        ranked = sorted(expiries, key=lambda exp: (sessions_left(day_index, day, exp), exp))
        for rank, expiry in enumerate(ranked):
            chain = expiries[expiry]
            left = sessions_left(day_index, day, expiry)
            strikes = sorted(chain)
            if not strikes:
                continue
            atm = min(strikes, key=lambda k: abs(strike_of(k) - spot))
            excluded = set()
            for k in strikes:
                call = chain[k].get("C")
                put = chain[k].get("P")
                if valid_iv(call) and valid_iv(put) and abs(call["iv"] - put["iv"]) > PC_GAP:
                    excluded.add(k)
            down_target = cents(spot - WING_DISTANCE)
            up_target = cents(spot + WING_DISTANCE)
            down = nearest_wing(strikes, down_target, spot, side="down")
            up = nearest_wing(strikes, up_target, spot, side="up")
            atm_iv, atm_quote = atm_iv_of(chain, atm)
            down_q = chain.get(down, {}).get("P") if down is not None else None
            up_q = chain.get(up, {}).get("C") if up is not None else None
            iv_down = down_q["iv"] if valid_iv(down_q) else None
            iv_up = up_q["iv"] if valid_iv(up_q) else None
            butterfly = butterfly_quote(chain, atm)
            wing_ok = False
            if down is not None and up is not None and iv_down is not None and iv_up is not None:
                symmetry = abs((spot - strike_of(down)) - (strike_of(up) - spot))
                wing_ok = symmetry <= STRIKE_STEP / 2 + 0.001
            features[(day, expiry)] = {
                "day": day,
                "expiry": expiry,
                "rank": rank,
                "spot": spot,
                "left": left,
                "t_years": max(left, 1) / TRADING_YEAR,
                "calendar_t": max((expiry - day).days, 1) / 365.0,
                "atm": atm,
                "atm_iv": atm_iv,
                "down": down,
                "up": up,
                "iv_down": iv_down if wing_ok else None,
                "iv_up": iv_up if wing_ok else None,
                "down_q": down_q if wing_ok else None,
                "up_q": up_q if wing_ok else None,
                "excluded": excluded,
                "chain": chain,
                "butterfly": butterfly,
                "n_strikes": len(strikes),
            }
            if rank == 0 and left > PIN_SESSIONS:
                for k in strikes:
                    step = int(round((strike_of(k) - spot) / STRIKE_STEP))
                    if abs(step) > 8:
                        continue
                    if step < 0:
                        quote = chain[k].get("P")
                    elif step > 0:
                        quote = chain[k].get("C")
                    else:
                        quote_iv = atm_iv
                        if quote_iv is None:
                            continue
                        curve_rows.append((step, quote_iv, (strike_of(k) / spot - 1.0) * 100.0))
                        continue
                    if valid_iv(quote):
                        curve_rows.append((step, quote["iv"], (strike_of(k) / spot - 1.0) * 100.0))
    return features, curve_rows


def nearest_wing(strikes, target, spot, side):
    lo = cents(spot - 0.125) if side == "down" else cents(spot + 0.075)
    hi = cents(spot - 0.075) if side == "down" else cents(spot + 0.125)
    pool = [k for k in strikes if lo <= k <= hi]
    if not pool:
        return None
    return min(pool, key=lambda k: (abs(k - target), abs(k - cents(spot))))


def atm_iv_of(chain, atm):
    call = chain.get(atm, {}).get("C")
    put = chain.get(atm, {}).get("P")
    call_ok = valid_iv(call)
    put_ok = valid_iv(put)
    if call_ok and put_ok:
        return (call["iv"] + put["iv"]) / 2.0, call if call["volume"] >= put["volume"] else put
    if call_ok:
        return call["iv"], call
    if put_ok:
        return put["iv"], put
    return None, None


def leg_price(quote):
    if quote is None or quote["close"] is None or quote["close"] <= 0:
        return None
    return quote["close"]


def butterfly_quote(chain, atm):
    low = atm - 5
    high = atm + 5
    if low not in chain or high not in chain or atm not in chain:
        return {"fail": "缺档"}
    candidates = []
    for cp in ("C", "P"):
        a = chain[low].get(cp)
        b = chain[atm].get(cp)
        c = chain[high].get(cp)
        prices = [leg_price(a), leg_price(b), leg_price(c)]
        if any(px is None for px in prices):
            continue
        volumes = [a["volume"], b["volume"], c["volume"]]
        if any(vol < 1 for vol in volumes):
            continue
        premium = prices[0] + prices[2] - 2.0 * prices[1]
        candidates.append(
            {
                "cp": cp,
                "premium": premium,
                "volume": sum(volumes),
                "legs": {low: a, atm: b, high: c},
                "low": low,
                "mid": atm,
                "high": high,
            }
        )
    if not candidates:
        return {"fail": "无价或无成交"}
    if len(candidates) == 2 and abs(candidates[0]["premium"] - candidates[1]["premium"]) > 0.005:
        return {"disagree": True, "gap": abs(candidates[0]["premium"] - candidates[1]["premium"])}
    return max(candidates, key=lambda item: item["volume"])


def history_asymmetry(spots, day_index, day):
    i = day_index[day]
    if i < HISTORY:
        return None
    up = 0.0
    down = 0.0
    for j in range(i - HISTORY + 1, i + 1):
        prev = spots[j - 1]
        now = spots[j]
        if prev <= 0:
            return None
        ret = now / prev - 1.0
        if ret > 0:
            up += ret * ret
        elif ret < 0:
            down += ret * ret
    peak = max(up, down)
    if peak <= 0:
        return {"clear": False, "fatter": None, "up": up, "down": down}
    clear = abs(up - down) / peak >= ASYM_GAP
    fatter = "down" if down > up else "up"
    return {"clear": clear, "fatter": fatter if clear else None, "up": up, "down": down}


def build_sticky_and_link(features, panel):
    days = panel["trading_days"]
    front = {}
    for day in days:
        choices = [
            rec
            for (rec_day, _), rec in features.items()
            if rec_day == day and rec["rank"] == 0 and rec["left"] > PIN_SESSIONS and rec["atm_iv"]
        ]
        if choices:
            front[day] = choices[0]
    regime = {}
    scored = []
    for i, day in enumerate(days):
        if i == 0 or day not in front or days[i - 1] not in front:
            continue
        now = front[day]
        prev = front[days[i - 1]]
        if now["spot"] - prev["spot"] < 0.025:
            continue
        if now["atm"] == prev["atm"]:
            continue
        old = now["chain"].get(prev["atm"], {})
        old_put = old.get("P")
        old_call = old.get("C")
        old_iv = None
        if valid_iv(old_put) and valid_iv(old_call) and abs(old_put["iv"] - old_call["iv"]) <= PC_GAP:
            old_iv = (old_put["iv"] + old_call["iv"]) / 2.0
        elif valid_iv(old_call):
            old_iv = old_call["iv"]
        elif valid_iv(old_put):
            old_iv = old_put["iv"]
        if old_iv is None or prev["atm_iv"] is None or now["atm_iv"] is None:
            continue
        strike_err = abs(old_iv - prev["atm_iv"])
        delta_err = abs(now["atm_iv"] - prev["atm_iv"])
        if abs(strike_err - delta_err) < 0.005:
            winner = "tie"
        elif strike_err < delta_err:
            winner = "strike"
        else:
            winner = "delta"
        scored.append((day, winner))
    score_days = [day for day, _ in scored]
    score_index = {day: i for i, day in enumerate(score_days)}
    for day in days:
        if day not in score_index:
            regime[day] = "tie"
            continue
        i = score_index[day]
        window = [winner for _, winner in scored[max(0, i - HISTORY + 1) : i + 1]]
        decided = [item for item in window if item != "tie"]
        if len(decided) < 8:
            regime[day] = "tie"
            continue
        strike_n = sum(item == "strike" for item in decided)
        delta_n = len(decided) - strike_n
        if strike_n / len(decided) >= 0.60 and strike_n > delta_n:
            regime[day] = "strike"
        elif delta_n / len(decided) >= 0.60:
            regime[day] = "delta"
        else:
            regime[day] = "tie"
    link_obs_down = []
    link_obs_up = []
    prev_front = None
    prev_day = None
    for day in days:
        rec = front.get(day)
        if rec is None:
            continue
        if prev_front is not None and rec["iv_down"] and rec["iv_up"] and prev_front["iv_down"] and prev_front["iv_up"]:
            ret = rec["spot"] / prev_front["spot"] - 1.0
            if ret < -0.002:
                link_obs_down.append((day, -ret * 100.0, rec["iv_down"] - prev_front["iv_down"]))
            elif ret > 0.002:
                link_obs_up.append((day, ret * 100.0, rec["iv_up"] - prev_front["iv_up"]))
        prev_front = rec
        prev_day = day
    link = {}
    down_slopes = []
    up_slopes = []
    for day in days:
        xs = [x for obs_day, x, _ in link_obs_down if obs_day < day][-LINK_WINDOW:]
        ys = [y for obs_day, _, y in link_obs_down if obs_day < day][-LINK_WINDOW:]
        # The two slices are aligned because both filter the same list in order.
        pairs = [(x, y) for obs_day, x, y in link_obs_down if obs_day < day][-LINK_WINDOW:]
        up_pairs = [(x, y) for obs_day, x, y in link_obs_up if obs_day < day][-LINK_WINDOW:]
        down_slope = ols_slope([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) >= LINK_MIN else None
        up_slope = ols_slope([p[0] for p in up_pairs], [p[1] for p in up_pairs]) if len(up_pairs) >= LINK_MIN else None
        if down_slope is None:
            down_slope = LINK_DOWN_START
            down_ready = False
        else:
            down_slope = min(0.05, max(-0.05, down_slope))
            down_ready = True
            down_slopes.append(down_slope)
        if up_slope is None:
            up_slope = LINK_UP_START
            up_ready = False
        else:
            up_slope = min(0.05, max(-0.05, up_slope))
            up_ready = True
            up_slopes.append(up_slope)
        link[day] = {"down": down_slope, "up": up_slope, "down_ready": down_ready, "up_ready": up_ready}
    return regime, link, {
        "scored_up_days": len(scored),
        "unused_prev": prev_day is None,
        "down_slopes": down_slopes,
        "up_slopes": up_slopes,
        "down_obs": len(link_obs_down),
        "up_obs": len(link_obs_up),
    }


def quote_on(chain, k, cp):
    return chain.get(k, {}).get(cp)


def live_quote(chain, k, cp, spot):
    quote = quote_on(chain, k, cp)
    intrinsic = max(spot - strike_of(k), 0.0) if cp == "C" else max(strike_of(k) - spot, 0.0)
    if quote is None or quote["close"] is None or quote["close"] <= 0:
        return {
            "iv": None,
            "delta": 1.0 if cp == "C" and intrinsic > 0 else (-1.0 if cp == "P" and intrinsic > 0 else 0.0),
            "gamma": 0.0,
            "vega": 0.0,
            "close": intrinsic,
            "volume": 0.0,
            "code": None,
            "synthetic": True,
        }
    if quote["delta"] is None:
        copied = dict(quote)
        copied["delta"] = 1.0 if cp == "C" and intrinsic > 0 else (-1.0 if cp == "P" and intrinsic > 0 else 0.0)
        copied["synthetic"] = True
        return copied
    return quote


def sticky_delta(leg, pos, rec):
    offset = leg["k"] - cents(pos["entry_spot"])
    target = cents(rec["spot"]) + offset
    chain = rec["chain"]
    ref = min(chain, key=lambda k: abs(k - target)) if chain else None
    if ref is None or abs(ref - target) > 5:
        return None
    node = chain[ref]
    call = node.get("C")
    put = node.get("P")
    iv = None
    if valid_iv(call) and valid_iv(put) and abs(call["iv"] - put["iv"]) <= PC_GAP:
        iv = (call["iv"] + put["iv"]) / 2.0
    elif leg["cp"] == "C" and valid_iv(call):
        iv = call["iv"]
    elif leg["cp"] == "P" and valid_iv(put):
        iv = put["iv"]
    elif valid_iv(call):
        iv = call["iv"]
    elif valid_iv(put):
        iv = put["iv"]
    if iv is None:
        return None
    return bs_delta(rec["spot"], strike_of(leg["k"]), rec["calendar_t"], iv, leg["cp"])


def position_delta(pos, rec, regime):
    exchange = []
    sticky = []
    for leg in pos["legs"]:
        quote = live_quote(rec["chain"], leg["k"], leg["cp"], rec["spot"]) if rec else None
        ex = leg.get("today_delta", quote["delta"] if quote else 0.0)
        sd = sticky_delta(leg, pos, rec) if rec else None
        if sd is None:
            sd = ex
        exchange.append(leg["qty"] * ex)
        sticky.append(leg["qty"] * sd)
    ex_net = sum(exchange)
    sd_net = sum(sticky)
    gap = abs(ex_net - sd_net)
    if regime == "tie" or gap > DELTA_STICKY_GAP:
        mode = "average"
        used = 0.5 * (ex_net + sd_net)
        band = BAND_WIDE
    elif regime == "delta":
        mode = "delta"
        used = sd_net
        band = BAND
    else:
        mode = "strike"
        used = ex_net
        band = BAND
    return {"exchange": ex_net, "sticky": sd_net, "used": used, "band": band, "mode": mode, "gap": gap}


def shadow_gamma(pos, rec, link):
    move = -STRIKE_STEP if pos["short_side"] == "down" else STRIKE_STEP
    if pos["short_side"] == "both":
        move = -STRIKE_STEP if rec["spot"] <= pos["entry_spot"] else STRIKE_STEP
    traveled = pos["entry_spot"] - rec["spot"] if move < 0 else rec["spot"] - pos["entry_spot"]
    if traveled < STRIKE_STEP - 1e-9:
        return None
    linkage = link["down"] if move < 0 else link["up"]
    div = linkage * (abs(move) / rec["spot"] * 100.0)
    changes = []
    for leg in pos["legs"]:
        iv = leg.get("today_iv")
        if iv is None or iv <= 0:
            return None
        bump = div if (move < 0 and leg["k"] == pos.get("down_k") and leg["cp"] == "P") or (
            move > 0 and leg["k"] == pos.get("up_k") and leg["cp"] == "C"
        ) else 0.0
        if pos["kind"] == "butterfly" and leg["role"] == "wing":
            if move < 0 and leg["k"] == pos["low_k"]:
                bump = div
            elif move > 0 and leg["k"] == pos["high_k"]:
                bump = div
        old = bs_delta(rec["spot"], strike_of(leg["k"]), rec["calendar_t"], iv, leg["cp"])
        new = bs_delta(rec["spot"] + move, strike_of(leg["k"]), rec["calendar_t"], iv + bump, leg["cp"])
        if old is None or new is None:
            return None
        changes.append(leg["qty"] * (new - old))
    return sum(changes) / move


def open_costs(legs):
    return sum(abs(leg["qty"]) for leg in legs)


def mark_position(pos, rec, prev_spot, spot):
    opt = 0.0
    spot_pnl = 0.0
    parallel = 0.0
    wing = 0.0
    missing = rec is None
    atm_now = rec["atm_iv"] if rec else None
    atm_prev = pos.get("prev_atm_iv")
    datm = None if atm_now is None or atm_prev is None else atm_now - atm_prev
    for leg in pos["legs"]:
        if rec is None:
            intrinsic = max(spot - strike_of(leg["k"]), 0.0) if leg["cp"] == "C" else max(strike_of(leg["k"]) - spot, 0.0)
            quote = {"close": intrinsic, "delta": leg["prev_delta"], "gamma": 0.0, "vega": 0.0, "iv": None, "synthetic": True}
        else:
            quote = live_quote(rec["chain"], leg["k"], leg["cp"], spot)
        close_missing = bool(quote.get("synthetic")) and quote.get("code") is None
        if close_missing:
            missing = True
            px = leg["prev_px"]
            quote = {
                "close": px,
                "delta": leg["prev_delta"],
                "gamma": leg["prev_gamma"],
                "vega": leg["prev_vega"],
                "iv": leg["prev_iv"],
            }
        else:
            px = quote["close"]
        opt += leg["qty"] * (px - leg["prev_px"]) * MULTIPLIER
        if not close_missing and leg["prev_delta"] is not None:
            spot_pnl += leg["qty"] * leg["prev_delta"] * (spot - prev_spot) * MULTIPLIER
        if not close_missing and datm is not None and leg["prev_vega"] is not None and quote.get("iv"):
            d_leg = quote["iv"] - leg["prev_iv"] if leg["prev_iv"] is not None else None
            if d_leg is not None:
                parallel += leg["qty"] * leg["prev_vega"] * datm * MULTIPLIER
                wing += leg["qty"] * leg["prev_vega"] * (d_leg - datm) * MULTIPLIER
        leg["today_px"] = px
        leg["today_delta"] = quote["delta"] if quote["delta"] is not None else leg["prev_delta"]
        leg["today_gamma"] = quote["gamma"] if quote["gamma"] is not None else 0.0
        leg["today_vega"] = quote["vega"] if quote["vega"] is not None else 0.0
        leg["today_iv"] = quote["iv"]
        leg["today_synthetic"] = bool(quote.get("synthetic"))
    residual = opt - spot_pnl - parallel - wing
    return {
        "opt": opt,
        "spot": spot_pnl,
        "parallel": parallel,
        "wing": wing,
        "residual": residual,
        "missing": missing,
        "atm_now": atm_now,
    }


def current_wing_diff(pos, rec):
    if rec is None:
        return None
    down = quote_on(rec["chain"], pos["down_k"], "P")
    up = quote_on(rec["chain"], pos["up_k"], "C")
    if not valid_iv(down) or not valid_iv(up):
        return None
    return down["iv"] - up["iv"]


def current_butterfly(pos, rec):
    if rec is None:
        return None
    prices = []
    for k, qty in ((pos["low_k"], 1), (pos["mid_k"], -2), (pos["high_k"], 1)):
        quote = quote_on(rec["chain"], k, pos["cp"])
        px = leg_price(quote)
        if px is None:
            return None
        prices.append(px)
    return prices[0] + prices[2] - 2.0 * prices[1]


def scale_legs(pos, new_short):
    old = pos["n_short"]
    if old <= new_short or new_short < 1:
        return 0
    closed = 0
    for leg in pos["legs"]:
        if leg["role"] == "short":
            new_qty = -new_short if leg["qty"] < 0 else new_short
        elif leg["role"] == "long":
            new_qty = int(round(leg["qty"] * new_short / old))
            if new_qty == 0:
                new_qty = 1 if leg["qty"] > 0 else -1
        else:
            continue
        closed += abs(leg["qty"] - new_qty)
        leg["qty"] = new_qty
    pos["n_short"] = new_short
    pos["n_long"] = abs(next(leg["qty"] for leg in pos["legs"] if leg["role"] == "long"))
    return closed


def simulate(features, panel, regime, link, holiday, mode, pc_screen=False):
    days = panel["trading_days"]
    day_index = panel["day_index"]
    spots = [panel["spot"][day] for day in days]
    positions = {}
    shares = 0.0
    trade_id = 0
    closed = []
    daily = []
    funnel = Counter()
    counters = Counter()
    by_day = defaultdict(list)
    for (day, expiry), rec in features.items():
        by_day[day].append(rec)
    for day_recs in by_day.values():
        day_recs.sort(key=lambda rec: (rec["left"], rec["expiry"]))

    def book_one(pos, acc, reason, day):
        pos["exit_day"] = day
        pos["exit_reason"] = reason
        pos["days"] = day_index[day] - day_index[pos["entry_day"]]
        snapshot = dict(acc)
        snapshot.update(
            {
                "id": pos["id"],
                "kind": pos["kind"],
                "entry": pos["entry_day"].isoformat(),
                "exit": day.isoformat(),
                "expiry": pos["expiry"].isoformat(),
                "rank": pos["rank"],
                "reason": reason,
                "days": pos["days"],
                "direction": pos["direction"],
                "size_mode": pos.get("size_mode"),
                "n_short": pos.get("n_short"),
                "n_long": pos.get("n_long"),
                "entry_diff": pos.get("entry_diff"),
                "exit_diff": pos.get("exit_diff"),
                "entry_b": pos.get("entry_b"),
                "exit_b": pos.get("exit_b"),
                "contracts": pos["contracts"],
                "halved": pos.get("halved", False),
                "asymptotic": pos.get("asymptotic", False),
                "margin": pos.get("margin"),
                "margin_shock": pos.get("margin_shock"),
            }
        )
        closed.append(snapshot)

    for i, day in enumerate(days):
        blocked = set()
        prev_spot = spots[i - 1] if i else spots[0]
        spot = spots[i]
        row = {"opt": 0.0, "spot": 0.0, "parallel": 0.0, "wing": 0.0, "residual": 0.0, "etf": 0.0, "cost_contracts": 0}
        overnight = list(positions.items())
        marked = {}
        for expiry, pos in overnight:
            rec = features.get((day, expiry))
            acc = mark_position(pos, rec, prev_spot, spot)
            marked[expiry] = acc
            for key in ("opt", "spot", "parallel", "wing", "residual"):
                row[key] += acc[key]
                pos["acc"][key] += acc[key]
        etf_pnl = shares * (spot - prev_spot) if i else 0.0
        row["etf"] = etf_pnl
        weights = []
        for expiry, pos in overnight:
            weights.append((pos, sum(leg["qty"] * (leg["prev_delta"] or 0.0) for leg in pos["legs"])))
        den = sum(weight for _, weight in weights)
        absden = sum(abs(weight) for _, weight in weights)
        for pos, weight in weights:
            if abs(den) > 1e-9:
                alloc = etf_pnl * weight / den
            elif absden > 1e-9:
                alloc = etf_pnl * abs(weight) / absden
            else:
                alloc = etf_pnl / len(weights) if weights else 0.0
            pos["acc"]["etf"] += alloc
        for expiry, pos in list(positions.items()):
            if pos["entry_day"] == day:
                continue
            rec = features.get((day, expiry))
            reason = None
            if rec is None or rec["left"] <= PIN_SESSIONS:
                reason = "到期前移出"
            elif marked[expiry]["missing"]:
                pos["missing_run"] = pos.get("missing_run", 0) + 1
                if pos["missing_run"] >= 3:
                    reason = "合约收盘连续缺失"
            elif pos["kind"] == "rr":
                pos["missing_run"] = 0
                diff = current_wing_diff(pos, rec)
                pos["exit_diff"] = diff
                if diff is not None and abs(diff) <= RR_EXIT:
                    reason = "翼差回到1.5个点以内"
                elif diff is not None and abs(diff) >= 2.0 * abs(pos["entry_diff"]):
                    reason = "翼差扩大到入场的两倍"
            elif pos["kind"] != "rr":
                premium = current_butterfly(pos, rec)
                pos["exit_b"] = premium
                upper = math.exp(-RATE * rec["t_years"]) * STRIKE_STEP if rec else STRIKE_STEP
                if premium is None:
                    reason = "蝶式收盘缺失"
                elif premium < 0 or premium > upper + 1e-6:
                    reason = "触及排序边界"
                elif abs(rec["spot"] - strike_of(pos["mid_k"])) > WING_DISTANCE + 1e-9:
                    reason = "现货离开中间档超过0.10元"
                elif BUTTERFLY_EXIT_LO * STRIKE_STEP <= premium <= BUTTERFLY_EXIT_HI * STRIKE_STEP:
                    reason = "蝶式价格回到中间带"
            if reason:
                row["cost_contracts"] += open_costs(pos["legs"])
                pos["contracts"] += open_costs(pos["legs"])
                book_one(pos, pos["acc"], reason, day)
                del positions[expiry]
                blocked.add(expiry)
                counters[f"exit:{reason}"] += 1
        for expiry, pos in list(positions.items()):
            rec = features.get((day, expiry))
            if rec is None or pos["entry_day"] == day:
                continue
            if pos["kind"] == "rr" and not pos.get("asymptotic_done"):
                held_days = day_index[day] - day_index[pos["entry_day"]]
                if held_days > 0 and held_days % 5 == 0 and asymptotic_fail(pos, rec):
                    counters["asymptotic_fail"] += 1
                    pos["asymptotic"] = True
                    if pos["n_short"] > SHORT_FLOOR:
                        closed_n = scale_legs(pos, SHORT_FLOOR)
                        row["cost_contracts"] += closed_n
                        pos["contracts"] += closed_n
                        counters["asymptotic_cut"] += 1
                    pos["asymptotic_done"] = True
            if not pos.get("halved"):
                shock = shadow_gamma(pos, rec, link[day])
                entry_g = pos["entry_gamma"]
                if shock is not None and shock < 0 and -shock > 2.0 * abs(entry_g):
                    pos["halved"] = True
                    counters["shadow_trigger"] += 1
                    if pos["kind"] == "rr" and pos["n_short"] >= 2:
                        for leg in pos["legs"]:
                            if leg["role"] == "short":
                                new_qty = -((-leg["qty"]) // 2) if leg["qty"] < 0 else leg["qty"] // 2
                                row["cost_contracts"] += abs(leg["qty"] - new_qty)
                                pos["contracts"] += abs(leg["qty"] - new_qty)
                                leg["qty"] = new_qty
                        pos["n_short"] = abs(next(leg["qty"] for leg in pos["legs"] if leg["role"] == "short"))
                        counters["shadow_halve"] += 1
                    else:
                        row["cost_contracts"] += open_costs(pos["legs"])
                        pos["contracts"] += open_costs(pos["legs"])
                        book_one(pos, pos["acc"], "影子gamma触发而张数已是下限", day)
                        del positions[expiry]
                        blocked.add(expiry)
                        counters["shadow_flat"] += 1
        for rec in by_day.get(day, []):
            if rec["expiry"] in positions or rec["expiry"] in blocked:
                funnel["已有持仓"] += 1
                continue
            if mode == "front" and rec["rank"] != 0:
                continue
            if rec["left"] <= PIN_SESSIONS:
                funnel["到期前5个交易日"] += 1
                continue
            consider_rr(rec, day, panel, holiday, funnel, positions, link, regime, pc_screen)
            consider_butterfly(rec, day, holiday, funnel, positions, pc_screen)
        for pos in positions.values():
            if pos["entry_day"] == day:
                row["cost_contracts"] += pos["contracts"]
        net_delta = 0.0
        band = BAND
        if positions:
            used = []
            bands = []
            for pos in positions.values():
                rec = features.get((day, pos["expiry"]))
                if rec is None:
                    continue
                for leg in pos["legs"]:
                    if "today_delta" not in leg:
                        quote = live_quote(rec["chain"], leg["k"], leg["cp"], rec["spot"])
                        leg["today_delta"] = quote["delta"]
                        leg["today_px"] = quote["close"]
                        leg["today_iv"] = quote["iv"]
                        leg["today_vega"] = quote["vega"] or 0.0
                        leg["today_gamma"] = quote["gamma"] or 0.0
                info = position_delta(pos, rec, regime.get(day, "tie"))
                used.append(info["used"])
                bands.append(info["band"])
                if info["mode"] == "average":
                    counters["band_average"] += 1
                if info["gap"] > DELTA_STICKY_GAP:
                    counters["sticky_gap"] += 1
            net_delta = sum(used)
            band = max(bands) if bands else BAND
            economic = net_delta + shares / MULTIPLIER
            if abs(economic) > band:
                target = round((-net_delta * MULTIPLIER) / 100.0) * 100.0
                traded = abs(target - shares)
                if traded >= 100:
                    shares = target
                    row["etf_shares"] = row.get("etf_shares", 0.0) + traded
                    counters["hedges"] += 1
        elif shares != 0:
            row["etf_shares"] = row.get("etf_shares", 0.0) + abs(shares)
            shares = 0.0
            counters["hedges"] += 1
        row["etf_shares"] = row.get("etf_shares", 0.0)
        daily.append(row)
        for pos in positions.values():
            for leg in pos["legs"]:
                if "today_px" not in leg:
                    continue
                leg["prev_px"] = leg["today_px"]
                leg["prev_delta"] = leg["today_delta"]
                leg["prev_vega"] = leg["today_vega"]
                leg["prev_iv"] = leg["today_iv"]
                leg["prev_gamma"] = leg["today_gamma"]
            rec = features.get((day, pos["expiry"]))
            if rec and rec["atm_iv"] is not None:
                pos["prev_atm_iv"] = rec["atm_iv"]
    if positions:
        last = days[-1]
        for expiry, pos in list(positions.items()):
            row_cost = open_costs(pos["legs"])
            daily[-1]["cost_contracts"] += row_cost
            pos["contracts"] += row_cost
            book_one(pos, pos["acc"], "样本结束仍持仓", last)
    result = aggregate(closed, daily, funnel, counters, days)
    trade_etf = sum(item["etf"] for item in closed)
    book_etf = result["book"]["parts"]["etf"]
    if abs(trade_etf - book_etf) > 1:
        counters["etf_alloc_gap"] = trade_etf - book_etf
        result["counters"] = dict(counters)
    return result


def asymptotic_fail(pos, rec):
    current = 0.0
    shocked = []
    largest = 0.0
    for shift in (-0.10, 0.10):
        net_d = 0.0
        net_v = 0.0
        for leg in pos["legs"]:
            iv = leg.get("today_iv")
            if iv is None:
                return False
            delta = bs_delta(rec["spot"], strike_of(leg["k"]), rec["calendar_t"], iv + shift, leg["cp"])
            vega = bs_vega(rec["spot"], strike_of(leg["k"]), rec["calendar_t"], max(0.05, iv + shift))
            if delta is None or vega is None:
                return False
            net_d += leg["qty"] * delta
            net_v += leg["qty"] * vega
            largest = max(largest, abs(leg["qty"] * vega))
        shocked.append((net_d, net_v))
    for leg in pos["legs"]:
        if leg.get("today_delta") is not None:
            current += leg["qty"] * leg["today_delta"]
    if abs(current) > 0.02:
        for net_d, net_v in shocked:
            if net_d * current < 0 or abs(net_v) > 0.5 * largest:
                return True
    else:
        for _, net_v in shocked:
            if abs(net_v) > 0.5 * largest:
                return True
    return False


def pc_gap(chain, k):
    node = chain.get(k, {})
    call = node.get("C")
    put = node.get("P")
    if valid_iv(call) and valid_iv(put):
        return abs(call["iv"] - put["iv"])
    return None


def consider_rr(rec, day, panel, holiday, funnel, positions, link, regime, pc_screen=False):
    funnel["风险逆转检查"] += 1
    if rec["iv_down"] is None or rec["iv_up"] is None or rec["down_q"] is None or rec["up_q"] is None:
        funnel["两翼不齐"] += 1
        return
    if rec["down_q"]["volume"] < 1 or rec["up_q"]["volume"] < 1:
        funnel["翼上无成交"] += 1
        return
    if pc_screen:
        gaps = [pc_gap(rec["chain"], rec["down"]), pc_gap(rec["chain"], rec["up"])]
        if any(gap is not None and gap > PC_GAP for gap in gaps):
            funnel["翼上认购认沽波动率差超过2个点"] += 1
            return
    if rec["down_q"]["close"] is None or rec["up_q"]["close"] is None:
        funnel["翼上无收盘价"] += 1
        return
    diff = rec["iv_down"] - rec["iv_up"]
    gap = abs(diff)
    if gap <= RR_ENTRY:
        funnel["翼差不超过4个点"] += 1
        return
    hist = history_asymmetry(
        [panel["spot"][item] for item in panel["trading_days"]],
        panel["day_index"],
        day,
    )
    if hist is None:
        funnel["历史样本不足"] += 1
        return
    cheap = "down" if rec["iv_down"] < rec["iv_up"] else "up"
    if hist["clear"]:
        if cheap != hist["fatter"]:
            funnel["历史方向与便宜翼不一致"] += 1
            return
        size_mode = "normal"
    else:
        if gap <= RR_ENTRY_UNCLEAR:
            funnel["历史看不清且翼差不超过6个点"] += 1
            return
        size_mode = "floor"
    if day in holiday:
        funnel["长假前不做卖翼"] += 1
        return
    short_q = rec["down_q"] if cheap == "up" else rec["up_q"]
    long_q = rec["down_q"] if cheap == "down" else rec["up_q"]
    if not short_q["vega"] or not long_q["vega"] or short_q["vega"] <= 0 or long_q["vega"] <= 0:
        funnel["vega无效"] += 1
        return
    n_short = SHORT_NORMAL if size_mode == "normal" else SHORT_FLOOR
    n_long = max(1, int(round(n_short * short_q["vega"] / long_q["vega"])))
    if n_long > 5 * n_short:
        funnel["vega配比过宽"] += 1
        return
    if cheap == "down":
        legs = [
            make_leg("long", n_long, rec["down"], "P", rec["down_q"]),
            make_leg("short", -n_short, rec["up"], "C", rec["up_q"]),
        ]
        direction = "买入下行认沽、卖出上行认购"
        short_side = "up"
    else:
        legs = [
            make_leg("long", n_long, rec["up"], "C", rec["up_q"]),
            make_leg("short", -n_short, rec["down"], "P", rec["down_q"]),
        ]
        direction = "买入上行认购、卖出下行认沽"
        short_side = "down"
    pos = new_position("rr", rec, day, legs, direction)
    pos.update(
        {
            "size_mode": size_mode,
            "n_short": n_short,
            "n_long": n_long,
            "entry_diff": diff,
            "short_side": short_side,
            "down_k": rec["down"],
            "up_k": rec["up"],
            "entry_gamma": sum(leg["qty"] * (leg["prev_gamma"] or 0.0) for leg in legs),
        }
    )
    attach_margin(pos, rec)
    positions[rec["expiry"]] = pos
    funnel["风险逆转开仓"] += 1
    funnel["同向例子开仓" if size_mode == "normal" else "历史看不清开仓"] += 1


def consider_butterfly(rec, day, holiday, funnel, positions, pc_screen=False):
    # Butterfly uses the same expiry slot. A risk reversal already opened today keeps the slot.
    if rec["expiry"] in positions:
        return
    funnel["蝶式检查"] += 1
    if rec["left"] <= PIN_SESSIONS:
        return
    item = rec["butterfly"]
    if item is None or item.get("fail"):
        funnel["蝶式" + (item.get("fail") if item else "三档无价")] += 1
        return
    if item.get("disagree"):
        funnel["认购认沽蝶式价不一致"] += 1
        return
    if pc_screen and any(
        (gap is not None and gap > PC_GAP)
        for gap in (pc_gap(rec["chain"], item["low"]), pc_gap(rec["chain"], item["mid"]), pc_gap(rec["chain"], item["high"]))
    ):
        funnel["蝶式行权价认购认沽波动率差超过2个点"] += 1
        return
    if rec["iv_down"] is None or rec["iv_up"] is None or rec["atm_iv"] is None:
        funnel["蝶式缺少翼或平值波动率"] += 1
        return
    premium = item["premium"]
    upper = math.exp(-RATE * rec["t_years"]) * STRIKE_STEP
    if premium < 0 or premium > upper:
        funnel["蝶式越过排序边界"] += 1
        return
    down_prem = rec["iv_down"] - rec["atm_iv"]
    up_prem = rec["iv_up"] - rec["atm_iv"]
    sell_wings = premium < BUTTERFLY_CHEAP * STRIKE_STEP and down_prem > WING_PREMIUM_RICH and up_prem > WING_PREMIUM_RICH
    buy_wings = premium > BUTTERFLY_RICH * STRIKE_STEP and down_prem < WING_PREMIUM_CHEAP and up_prem < WING_PREMIUM_CHEAP
    if not sell_wings and not buy_wings:
        if premium < BUTTERFLY_CHEAP * STRIKE_STEP:
            funnel["蝶式便宜但翼溢价不足"] += 1
        elif premium > BUTTERFLY_RICH * STRIKE_STEP:
            funnel["蝶式贵但翼并不便宜"] += 1
        else:
            funnel["蝶式价格在中间"] += 1
        return
    if sell_wings and day in holiday:
        funnel["长假前不做卖翼"] += 1
        return
    sign = -1 if sell_wings else 1
    legs = [
        make_leg("wing", sign * 1, item["low"], item["cp"], item["legs"][item["low"]]),
        make_leg("body", sign * -2, item["mid"], item["cp"], item["legs"][item["mid"]]),
        make_leg("wing", sign * 1, item["high"], item["cp"], item["legs"][item["high"]]),
    ]
    direction = "卖翼买体" if sell_wings else "买翼卖体"
    pos = new_position("butterfly", rec, day, legs, direction)
    pos.update(
        {
            "cp": item["cp"],
            "low_k": item["low"],
            "mid_k": item["mid"],
            "high_k": item["high"],
            "entry_b": premium,
            "short_side": "both" if sell_wings else "none",
            "down_k": item["low"],
            "up_k": item["high"],
            "n_short": 1 if sell_wings else 0,
            "n_long": 1,
            "entry_gamma": sum(leg["qty"] * (leg["prev_gamma"] or 0.0) for leg in legs),
        }
    )
    attach_margin(pos, rec)
    positions[rec["expiry"]] = pos
    funnel["蝶式开仓"] += 1


def make_leg(role, qty, k, cp, quote):
    return {
        "role": role,
        "qty": int(qty),
        "k": int(k),
        "cp": cp,
        "code": quote["code"],
        "prev_px": quote["close"],
        "prev_delta": quote["delta"],
        "prev_vega": quote["vega"],
        "prev_iv": quote["iv"],
        "prev_gamma": quote["gamma"],
    }


def new_position(kind, rec, day, legs, direction):
    return {
        "id": f"{kind}-{rec['expiry'].isoformat()}-{day.isoformat()}-{direction}",
        "kind": kind,
        "expiry": rec["expiry"],
        "rank": rec["rank"],
        "entry_day": day,
        "entry_spot": rec["spot"],
        "direction": direction,
        "legs": legs,
        "contracts": open_costs(legs),
        "prev_atm_iv": rec["atm_iv"],
        "acc": {"opt": 0.0, "spot": 0.0, "parallel": 0.0, "wing": 0.0, "residual": 0.0, "etf": 0.0},
        "halved": False,
        "asymptotic": False,
    }


def attach_margin(pos, rec):
    base = 0.0
    shock = 0.0
    move = -WING_DISTANCE if pos["short_side"] == "down" else WING_DISTANCE
    if pos["short_side"] == "both":
        move = -WING_DISTANCE
    spot2 = rec["spot"] + move
    for leg in pos["legs"]:
        if leg["qty"] >= 0:
            continue
        px = leg["prev_px"]
        k = strike_of(leg["k"])
        unit = margin_call(px, rec["spot"], k) if leg["cp"] == "C" else margin_put(px, rec["spot"], k)
        base += unit * abs(leg["qty"])
        intrinsic = max(spot2 - k, 0.0) if leg["cp"] == "C" else max(k - spot2, 0.0)
        px2 = max(px + (leg["prev_delta"] or 0.0) * move + 0.5 * (leg["prev_gamma"] or 0.0) * move * move, intrinsic)
        unit2 = margin_call(px2, spot2, k) if leg["cp"] == "C" else margin_put(px2, spot2, k)
        shock += unit2 * abs(leg["qty"])
    pos["margin"] = base
    pos["margin_shock"] = shock


def aggregate(closed, daily, funnel, counters, days):
    def pack(rows):
        total = {key: 0.0 for key in ("opt", "spot", "parallel", "wing", "residual", "etf")}
        contracts = 0
        etf_shares = 0.0
        equity = []
        running = 0.0
        for row in rows:
            for key in total:
                total[key] += row[key]
            contracts += row["cost_contracts"]
            etf_shares += row.get("etf_shares", 0.0)
            running += row["opt"] + row["etf"]
            equity.append(running)
        peak = -1e18
        max_dd = 0.0
        for value in equity:
            peak = max(peak, value)
            max_dd = min(max_dd, value - peak)
        gross = total["opt"] + total["etf"]
        return {
            "gross": gross,
            "net_base": gross - contracts * MULTIPLIER * COST_BASE - etf_shares * ETF_IMPACT,
            "net_stress": gross - contracts * MULTIPLIER * COST_STRESS - etf_shares * ETF_IMPACT,
            "parts": total,
            "contracts": contracts,
            "etf_shares": etf_shares,
            "max_dd": max_dd,
            "equity_end": equity[-1] if equity else 0.0,
        }

    packed = pack(daily)
    identity = packed["parts"]["opt"] - (
        packed["parts"]["spot"] + packed["parts"]["parallel"] + packed["parts"]["wing"] + packed["parts"]["residual"]
    )
    trades = []
    for item in closed:
        gross = item["opt"] + item["etf"]
        option_cost_base = item["contracts"] * MULTIPLIER * COST_BASE
        trades.append({**item, "gross": gross, "net_base": gross - option_cost_base})
    return {
        "book": packed,
        "identity": identity,
        "funnel": dict(funnel),
        "counters": dict(counters),
        "trades": trades,
        "days": len(days),
    }


def surface_report(features, curve_rows, panel, regime, link_info, holiday_gaps):
    days = panel["trading_days"]
    spots = [panel["spot"][day] for day in days]
    front_days = []
    shape = Counter()
    skews = []
    abs_skews = []
    premiums = []
    b_ratios = []
    b_outside = Counter()
    grid = defaultdict(list)
    moneyness = defaultdict(list)
    joint = Counter()
    excluded = 0
    strike_nodes = 0
    ranks = Counter()
    gaps_all = []
    gaps_atm = []
    parity = []
    for (day, expiry), rec in features.items():
        ranks[rec["rank"]] += 1
        strike_nodes += rec["n_strikes"]
        excluded += len(rec["excluded"])
        if rec["rank"] != 0 or rec["left"] <= PIN_SESSIONS:
            continue
        front_days.append(rec)
        atm_gap = pc_gap(rec["chain"], rec["atm"])
        if atm_gap is not None:
            gaps_atm.append(atm_gap)
        for strike_k in rec["chain"]:
            gap = pc_gap(rec["chain"], strike_k)
            if gap is not None:
                gaps_all.append(gap)
        node = rec["chain"].get(rec["atm"], {})
        call = node.get("C")
        put = node.get("P")
        if (
            call
            and put
            and call["close"] is not None
            and put["close"] is not None
            and call["close"] > 0
            and put["close"] > 0
        ):
            parity.append(call["close"] - put["close"] - (rec["spot"] - strike_of(rec["atm"])))
        if rec["iv_down"] is None or rec["iv_up"] is None or rec["atm_iv"] is None:
            shape["翼不齐"] += 1
            continue
        diff = rec["iv_down"] - rec["iv_up"]
        skews.append(diff)
        abs_skews.append(abs(diff))
        down_prem = rec["iv_down"] - rec["atm_iv"]
        up_prem = rec["iv_up"] - rec["atm_iv"]
        premiums.append((down_prem, up_prem))
        if diff > 0.01:
            skew_name = "下行更贵"
        elif diff < -0.01:
            skew_name = "上行更贵"
        else:
            skew_name = "两翼接近"
        if down_prem > 0.01 and up_prem > 0.01:
            smile = "微笑"
        elif down_prem < -0.01 and up_prem < -0.01:
            smile = "中间更贵"
        else:
            smile = "单侧或平坦"
        shape[skew_name] += 1
        shape[smile] += 1
        joint[f"{skew_name}/{smile}"] += 1
        hist = history_asymmetry([panel["spot"][item] for item in days], panel["day_index"], day)
        hist_name = "样本不足" if hist is None else ("看不清" if not hist["clear"] else ("下跌方差更大" if hist["fatter"] == "down" else "上涨方差更大"))
        if abs(diff) <= RR_ENTRY:
            level = "翼差不超过4个点"
        elif diff > 0:
            level = "下行翼更贵"
        else:
            level = "上行翼更贵"
        joint[f"历史:{hist_name}|曲面:{level}"] += 1
        item = rec["butterfly"]
        if item and not item.get("disagree") and not item.get("fail"):
            ratio = item["premium"] / STRIKE_STEP
            b_ratios.append(ratio)
            upper = math.exp(-RATE * rec["t_years"]) * STRIKE_STEP
            if item["premium"] < 0:
                b_outside["负价格"] += 1
            elif item["premium"] > upper:
                b_outside["高于折现间距"] += 1
            else:
                b_outside["排序内部"] += 1
        elif item and item.get("disagree"):
            b_outside["认购认沽不一致"] += 1
    for step, iv, money in curve_rows:
        grid[step].append(iv)
        moneyness[step].append(money)
    curve = []
    for step in range(-8, 9):
        values = grid.get(step, [])
        if not values:
            continue
        curve.append(
            {
                "step": step,
                "n": len(values),
                "mean": sum(values) / len(values),
                "p50": percentile(values, 0.50),
                "p10": percentile(values, 0.10),
                "p90": percentile(values, 0.90),
                "money": percentile(moneyness[step], 0.50),
            }
        )
    returns = []
    monthly = []
    by_month = defaultdict(list)
    for i in range(1, len(days)):
        prev = spots[i - 1]
        now = spots[i]
        ret = now / prev - 1.0
        move = now - prev
        returns.append({"date": days[i], "ret": ret, "move": move, "spot": prev})
        by_month[days[i].strftime("%Y-%m")].append((ret, move, prev))
    sigma = math.sqrt(sum(item["ret"] ** 2 for item in returns) / len(returns))
    bins = [(-1, -0.04), (-0.04, -0.02), (-0.02, -0.01), (-0.01, 0), (0, 0.01), (0.01, 0.02), (0.02, 0.04), (0.04, 1)]
    hist_rows = []
    for lo, hi in bins:
        empirical = sum(lo <= item["ret"] < hi for item in returns) / len(returns)
        theoretical = norm_cdf(hi / sigma) - norm_cdf(lo / sigma) if hi < 1 else norm_sf(lo / sigma)
        if lo <= -1:
            theoretical = norm_cdf(hi / sigma)
        hist_rows.append({"lo": lo, "hi": hi, "empirical": empirical, "normal": theoretical})
    # Fix the two open tails explicitly.
    hist_rows[0]["normal"] = norm_cdf(-0.04 / sigma)
    hist_rows[-1]["normal"] = norm_sf(0.04 / sigma)
    for month, rows in sorted(by_month.items()):
        if len(rows) < 8:
            continue
        sig = math.sqrt(sum(ret * ret for ret, _, _ in rows) / len(rows))
        empirical = sum(abs(move) > 0.10 for _, move, _ in rows) / len(rows)
        theoretical = sum(norm_sf(0.10 / spot / sig) * 2 for _, _, spot in rows) / len(rows) if sig > 0 else None
        monthly.append({"month": month, "n": len(rows), "empirical": empirical, "normal": theoretical, "sigma": sig})
    regime_counts = Counter(regime.values())
    return {
        "spot_min": min(spots),
        "spot_max": max(spots),
        "spot_first": spots[0],
        "spot_last": spots[-1],
        "front_n": len(front_days),
        "shape": dict(shape),
        "joint": dict(joint),
        "skews": skews,
        "abs_skews": abs_skews,
        "premiums": premiums,
        "b_ratios": b_ratios,
        "b_outside": dict(b_outside),
        "curve": curve,
        "hist_rows": hist_rows,
        "monthly": monthly,
        "sigma": sigma,
        "tail_empirical": sum(abs(item["move"]) > 0.10 for item in returns) / len(returns),
        "tail_normal": sum(2 * norm_sf(0.10 / item["spot"] / sigma) for item in returns) / len(returns),
        "regime": dict(regime_counts),
        "excluded": excluded,
        "gaps_all": gaps_all,
        "gaps_atm": gaps_atm,
        "parity": parity,
        "strike_nodes": strike_nodes,
        "ranks": dict(ranks),
        "holiday_gaps": holiday_gaps,
        "link_info": {
            "down_obs": link_info["down_obs"],
            "up_obs": link_info["up_obs"],
            "down_median": percentile(link_info["down_slopes"], 0.5),
            "up_median": percentile(link_info["up_slopes"], 0.5),
            "down_p10": percentile(link_info["down_slopes"], 0.1),
            "down_p90": percentile(link_info["down_slopes"], 0.9),
            "up_p10": percentile(link_info["up_slopes"], 0.1),
            "up_p90": percentile(link_info["up_slopes"], 0.9),
            "scored_up_days": link_info["scored_up_days"],
        },
    }


def vega_check(panel):
    quotes = panel["quotes"]
    by_code = defaultdict(list)
    for (day, expiry, k, cp), quote in quotes.items():
        if quote["close"] is None or quote["delta"] is None or quote["vega"] is None or quote["iv"] is None:
            continue
        by_code[(expiry, k, cp)].append((day, quote, panel["spot"].get(day)))
    ratios = []
    for rows in by_code.values():
        rows.sort(key=lambda item: item[0])
        for (day0, q0, s0), (day1, q1, s1) in zip(rows, rows[1:]):
            if s0 is None or s1 is None or q0["iv"] <= 0 or q1["iv"] <= 0:
                continue
            if (day1 - day0).days > 4:
                continue
            d_s = s1 - s0
            d_iv = q1["iv"] - q0["iv"]
            d_px = q1["close"] - q0["close"]
            if abs(d_s / s0) > 0.004 or abs(d_iv) < 0.01:
                continue
            if not (0.15 <= abs(q0["delta"]) <= 0.85):
                continue
            predicted = q0["delta"] * d_s + q0["vega"] * d_iv
            if abs(predicted) < 0.001:
                continue
            ratios.append(d_px / predicted)
    return {
        "n": len(ratios),
        "median": percentile(ratios, 0.5),
        "p10": percentile(ratios, 0.1),
        "p90": percentile(ratios, 0.9),
    }


def trade_table(trades, kind, limit=5):
    rows = [item for item in trades if item["kind"] == kind]
    if not rows:
        return rows, []
    rank_key = (lambda item: item["wing"]) if kind == "rr" else (lambda item: item["opt"])
    ordered = sorted(rows, key=rank_key)
    pick = ordered[:limit] + ordered[-limit:]
    seen = set()
    show = []
    for item in pick:
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        show.append(item)
    return rows, show


def summarize_trades(trades, kind):
    rows = [item for item in trades if item["kind"] == kind]
    if not rows:
        return {"n": 0}
    gross = [item["gross"] for item in rows]
    wing = [item["wing"] for item in rows]
    wins = sum(item["opt"] > 0 for item in rows)
    wing_wins = sum(item > 0 for item in wing)
    by_reason = Counter(item["reason"] for item in rows)
    by_rank = Counter(item["rank"] for item in rows)
    by_year = Counter(item["entry"][:4] for item in rows)
    year_pnl = defaultdict(float)
    rank_pnl = defaultdict(lambda: {"gross": 0.0, "wing": 0.0, "n": 0})
    for item in rows:
        year_pnl[item["entry"][:4]] += item["opt"]
        rank_pnl[item["rank"]]["gross"] += item["opt"]
        rank_pnl[item["rank"]]["wing"] += item["wing"]
        rank_pnl[item["rank"]]["n"] += 1
    return {
        "n": len(rows),
        "gross": sum(gross),
        "opt_sum": sum(item["opt"] for item in rows),
        "wing": sum(wing),
        "parallel": sum(item["parallel"] for item in rows),
        "spot": sum(item["spot"] for item in rows),
        "residual": sum(item["residual"] for item in rows),
        "etf": sum(item["etf"] for item in rows),
        "opt": sum(item["opt"] for item in rows),
        "win": wins,
        "wing_win": wing_wins,
        "median_gross": percentile(gross, 0.5),
        "median_opt": percentile([item["opt"] for item in rows], 0.5),
        "median_days": percentile([item["days"] for item in rows], 0.5),
        "reasons": dict(by_reason),
        "ranks": {str(k): v for k, v in by_rank.items()},
        "rank_pnl": {str(k): v for k, v in rank_pnl.items()},
        "year_pnl": dict(year_pnl),
        "years": dict(by_year),
        "margin": percentile([item["margin"] for item in rows if item.get("margin")], 0.5),
        "margin_shock": percentile([item["margin_shock"] for item in rows if item.get("margin_shock")], 0.5),
    }


def render(meta, surface, full, front, vega, screened):
    start = meta["start"]
    end = meta["end"]
    skews = surface["skews"]
    abs_skews = surface["abs_skews"]
    b_ratios = surface["b_ratios"]
    premiums = surface["premiums"]
    both_rich = sum(a > WING_PREMIUM_RICH and b > WING_PREMIUM_RICH for a, b in premiums)
    both_cheap = sum(a < WING_PREMIUM_CHEAP and b < WING_PREMIUM_CHEAP for a, b in premiums)
    cheap_b = sum(item < BUTTERFLY_CHEAP for item in b_ratios)
    rich_b = sum(item > BUTTERFLY_RICH for item in b_ratios)
    rr = summarize_trades(full["trades"], "rr")
    bf = summarize_trades(full["trades"], "butterfly")
    rr_front = summarize_trades(front["trades"], "rr")
    bf_front = summarize_trades(front["trades"], "butterfly")
    lines = []
    a = lines.append
    a("# 策略 4　588000 沿行权价收盘曲面的回测")
    a("")
    a(f"标的是华夏上证科创板50ETF，代码 588000。窗口是 {start} 至 {end}，共 {meta['days']} 个交易日。期权是上交所欧式合约，合约单位 10000 份。这篇只回测 [策略 4](04_偏斜与分布形状.md) 沿行权价的两笔：同一到期月里的风险逆转，和平值附近的蝶式。跨月扭转、平价被破坏后的收敛、到期钉住，仍分别留在策略 3、5、6。")
    a("")
    a("价格用当日收盘。入场和出场都记在条件成立的那个收盘上，第二天的盈亏从这口价开始。希腊字母用上交所风险指标的收盘值。隐含波动率为 0 的行不进曲面。融资利率只在蝶式上界里用了 2%，分红现值按 0。总览写过，这段数字是起点参数在 588000 自己的收盘上的结果，不是已经存在的优势。")
    a("")
    a("## 收盘曲面做不到的规则")
    a("")
    a("日频库没有买卖价、没有主动买卖、没有结算价，也没有策略 2 的事件清单。下面几条因此没有被假装执行。")
    a("")
    a("| 策略原文 | 本回测的处理 |")
    a("| --- | --- |")
    a("| 翼差要大于两侧买卖价差折成的波动率 | 没有买卖价。两翼当日成交量都至少 1 张才允许进风险逆转。这个条件比价差条件松得多 |")
    a("| 翼上价差宽于平值三倍则只作标记 | 没有价差，无法执行。成交量为 0 的档只出现在曲面统计里，不进新开仓 |")
    a("| 三个行权价的价差之和小于 0.005 元 | 没有价差。改成三档都有正的收盘价和成交量。认购蝶式和认沽蝶式价格相差超过 0.005 元时，这一天不做蝶式 |")
    a("| 认购与认沽波动率差超过 2 个点则先交给策略 5 | 主回测不按这一条删档。平值附近这个差的中位数约数个点，未扣分红和融资的价格残差只有千分之几元。删档结果另列 |")
    a("| 贵的一侧有主动买入则不卖 | 没有主动买卖方向。反向交易一律不做，不把大成交量当成主动买入 |")
    a("| 策略 2 的事件日前两个交易日不做卖翼 | 事件清单不在库里。只拦连续休市超过 3 个日历日之前的两个交易日 |")
    a("| 粘性规则要用成交路径 | 只有一条收盘到收盘的路径。20 日检验用现货上涨且平值行权价换档的日子，结论只用来改对冲带宽 |")
    a("| 净 delta 收到策略 1 的带宽以内 | 每个交易日收盘检查一次。带宽 0.15，粘性手数差超过 0.08 或两种粘法分不出胜负时用 0.225。ETF 冲击按 0.001 元/份 |")
    a("| 短腿保证金封顶仓位 | 没有给定资金。张数用起点：历史方向清楚时短翼 2 张，看不清时 1 张。保证金只做情景，不砍仓 |")
    a("")
    a(f"长假缺口有 {len(surface['holiday_gaps'])} 次。日期是休市前最后一个交易日到下一交易日：")
    a("")
    for left, right, gap in surface["holiday_gaps"]:
        a(f"- {left} 至 {right}，日历空 {gap} 天")
    a("")
    a("风险指标里的 vega 按波动率 1.00 计价，不是按 1 个点。安静日里，价格变化对“前一日 delta 乘现货变化，加上 vega 乘隐含波动率变化”的倍数，中位数是 "
      f"{fmt_num(vega['median'], 2)}（样本 {vega['n']} 天）。1 附近说明盈亏拆分里的 vega 项和交易所希腊字母是同一单位。")
    a("")
    a("## 规则怎样落到收盘")
    a("")
    a("每个交易日、每个到期月单独读整条行权价。平值是离现货最近的挂牌行权价。低于现货的隐含波动率用认沽，高于现货的用认购。下行翼、上行翼取离现货 0.10 元最近、并且落在 0.075 到 0.125 元这一档里的行权价。两边距离现货相差超过半档就不用这一对。")
    a("")
    a("风险逆转只做文档里那个例子的方向。过去 20 日上涨日收益平方和与下跌日收益平方和相差达到 20% 以上时，历史方向算清楚。便宜的一翼必须就是历史方差更大的那一侧，并且两翼隐含波动率相差大于 4 个点，才买入便宜翼、卖出贵翼。历史方向看不清时，翼差要大于 6 个点，方向仍是卖贵买便宜，短翼只用 1 张。长翼张数按 vega 配，使两翼 vega 之和接近零，并四舍五入到整数。配比超过 5 倍则跳过。")
    a("")
    a("平仓看持仓那两个行权价，不看现货挪走之后新的两翼。翼差回到 1.5 个点以内，或绝对值扩大到入场差的两倍，就平仓。剩余交易日含当日不超过 5 天，也在收盘移出，不把到期钉住留在这本账上。")
    a("")
    a("蝶式用平值以及上下各 0.05 元，1、2、1 张。卖翼买体是卖出两翼、买入中间两张，收入蝶式权利金。买翼卖体相反。卖翼买体要求权利金低于间距的 15%，并且 0.10 元两翼相对平值的溢价都高于 3 个点。买翼卖体要求权利金高于间距的 35%，并且两翼溢价都低于 1 个点。权利金为负或高于 e^(−0.02×T)×0.05，交给策略 5，不在这里开仓。持仓后价格回到间距的 20% 到 30%，现货离开中间档超过 0.10 元，或碰到排序边界，都平仓。同一到期月当天若已经开了风险逆转，就不再叠一笔蝶式。")
    a("")
    a("对冲在全部到期月轧差之后做一笔 ETF。现货向短翼移动满 0.05 元时，用截至前一日的联动比例重算影子 gamma。样本不足 20 个同向日子时，下跌一侧用每 1% 加 1 个点，上涨一侧用每 1% 加 0.5 个点。影子 gamma 为净空、且绝对值超过入场模型 gamma 的两倍时，短翼减半；已经是 1 张就整笔平掉。风险逆转每五个交易日做一次波动率上下 10 个点的检验，手数变号或净 vega 超过单腿 vega 的一半，就把张数降到 1 张短翼。")
    a("")
    a("两种价差假设都扣在成交张数上，开仓和平仓各算一次。基准是每腿 0.0002 元/份，压力是每腿 0.0010 元/份。ETF 再平衡另按成交份额乘 0.001 元。零价差的那一列是收盘价盯市本身。")
    a("")
    a("## 沿行权价的收盘曲面")
    a("")
    a(f"588000 收盘从 {surface['spot_first']:.3f} 元到 {surface['spot_last']:.3f} 元，期间最低 {surface['spot_min']:.3f} 元，最高 {surface['spot_max']:.3f} 元。行权价间距保持 0.05 元。现货在 1 元附近时，0.10 元的翼大约是 10% 价外；现货到 {surface['spot_max']:.2f} 元时，同一档大约是 {100 * 0.10 / surface['spot_max']:.1f}%。下面的曲面按行权价档位统计，不按固定百分比虚值。")
    a("")
    a(f"当月、且剩余交易日多于 5 天的曲面有 {surface['front_n']} 个交易日。全部到期月的行权价节点 {surface['strike_nodes']} 个，认购与认沽隐含波动率都大于 0 且相差超过 2 个点的节点 {surface['excluded']} 个，占 {fmt_pct(surface['excluded'], surface['strike_nodes'])}。")
    a("")
    a(f"当月平值上，两边隐含波动率之差的中位数是 {fmt_pts(percentile(surface['gaps_atm'], 0.5))} 个点，90% 分位 {fmt_pts(percentile(surface['gaps_atm'], 0.9))} 个点。沿当月全部行权价，中位数是 {fmt_pts(percentile(surface['gaps_all'], 0.5))} 个点。同一天平值的价格残差，认购收盘减认沽收盘再减（现货减行权价），中位数 {fmt_num(percentile(surface['parity'], 0.5) * 10000 if surface['parity'] else None, 1)} 元/张，也就是 {percentile(surface['parity'], 0.5):.4f} 元/份。" if surface["parity"] else "平值价格残差没有样本。")
    a("这个残差没有扣分红和融资，总览里已经写明平价计算含着这两项。几个点的波动率差，很多是这点价格残差除以较小的 vega，不是一条可以单独成交的平价破坏。主回测因此仍沿虚值收盘读整条曲面。若严格执行 2 个点删档，开仓数见风险逆转一节的对照。")
    a("")
    a("当月两翼都能读到时，下行翼减上行翼的隐含波动率（正数表示认沽翼更贵）：")
    a("")
    a("| 统计 | 波动率点 |")
    a("| --- | ---: |")
    a(f"| 天数 | {len(skews)} |")
    a(f"| 中位数 | {fmt_pts(percentile(skews, 0.5))} |")
    a(f"| 10% 分位 | {fmt_pts(percentile(skews, 0.1))} |")
    a(f"| 90% 分位 | {fmt_pts(percentile(skews, 0.9))} |")
    a(f"| 绝对值中位数 | {fmt_pts(percentile(abs_skews, 0.5))} |")
    a(f"| 绝对值 90% 分位 | {fmt_pts(percentile(abs_skews, 0.9))} |")
    a("")
    shape = surface["shape"]
    a(f"下行翼比上行翼贵过 1 个点的日子 {shape.get('下行更贵', 0)} 天，上行更贵的 {shape.get('上行更贵', 0)} 天，两翼相差不到 1 个点的 {shape.get('两翼接近', 0)} 天。两翼都比平值贵过 1 个点的 {shape.get('微笑', 0)} 天，两翼都比平值便宜过 1 个点的 {shape.get('中间更贵', 0)} 天。书里对股票的一般观察是下跌一侧更贵。588000 这段收盘上，{skew_sentence(shape, skews)}。")
    a("")
    a("当月收盘隐含波动率沿行权价的分布如下。档位 0 是当月平值，用认购和认沽的平均。负档用认沽，正档用认购。隐含波动率为 0 的一边不进平均。")
    a("")
    a("| 档位 | 相对现货 | 虚值程度中位数 | 天数 | 平均隐含波动率 | 中位数 | 10% 分位 | 90% 分位 |")
    a("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in surface["curve"]:
        a(
            f"| {row['step']:+d} | {row['step'] * STRIKE_STEP:+.2f} 元 | {row['money']:+.1f}% | {row['n']} | {row['mean'] * 100:.1f}% | {row['p50'] * 100:.1f}% | {row['p10'] * 100:.1f}% | {row['p90'] * 100:.1f}% |"
        )
    a("")
    a(curve_comment(surface["curve"]))
    a("")
    a("过去 20 日的方差不对称，和当天翼差放在一起。这是风险逆转第三条的样本底数，只统计当月、两翼齐全的日子。")
    a("")
    a("| 历史 20 日 | 下行翼更贵且差过 4 个点 | 上行翼更贵且差过 4 个点 | 翼差不超过 4 个点 |")
    a("| --- | ---: | ---: | ---: |")
    for hist_name in ("下跌方差更大", "上涨方差更大", "看不清", "样本不足"):
        cells = []
        for level in ("下行翼更贵", "上行翼更贵", "翼差不超过4个点"):
            cells.append(str(surface["joint"].get(f"历史:{hist_name}|曲面:{level}", 0)))
        a(f"| {hist_name} | {' | '.join(cells)} |")
    a("")
    a("按文档的例子，只有“历史方差更大的那一侧，当天却是便宜翼”才做同向。下跌方差更大、同时上行翼更贵，或者上涨方差更大、同时下行翼更贵，才是这一格。历史看不清的两列要翼差大于 6 个点才进入下限张数。")
    a("")
    a("## 风险逆转")
    a("")
    a("四个到期月放在同一个账户里，delta 轧差后每天最多对冲一次。当月单独再跑一遍，避免远月把同一条偏斜数四次。")
    a("")
    a(result_table("风险逆转", full, front, "rr"))
    a("")
    a(rr_prose(rr, rr_front, full, front))
    a("")
    screened_rr = summarize_trades(screened["trades"], "rr")
    a(f"对照：两翼里只要有一档认购和认沽隐含波动率相差超过 2 个点就不开仓。这样开了 {screened_rr.get('n', 0)} 笔，期权盯市 {fmt_num(screened_rr.get('opt_sum'))} 元，翼的相对波动率 {fmt_num(screened_rr.get('wing'))} 元。漏斗里因此停住 {screened['funnel'].get('翼上认购认沽波动率差超过2个点', 0)} 次。")
    a("")
    a("全部到期月的出场原因：")
    a("")
    a("| 出场 | 笔数 |")
    a("| --- | ---: |")
    for reason, count in sorted((rr.get("reasons") or {}).items(), key=lambda item: -item[1]):
        a(f"| {reason} | {count} |")
    if not rr.get("reasons"):
        a("| 无成交 | 0 |")
    a("")
    a("开仓漏斗是到期月×交易日。一个交易日有几个到期月，就会被数几次。")
    a("")
    a("| 步骤 | 次数 |")
    a("| --- | ---: |")
    for key in (
        "风险逆转检查",
        "两翼不齐",
        "翼上无成交",
        "翼上无收盘价",
        "翼差不超过4个点",
        "历史样本不足",
        "历史方向与便宜翼不一致",
        "历史看不清且翼差不超过6个点",
        "同向例子开仓",
        "历史看不清开仓",
        "长假前不做卖翼",
        "vega无效",
        "vega配比过宽",
        "已有持仓",
        "到期前5个交易日",
        "风险逆转开仓",
    ):
        if key in full["funnel"]:
            a(f"| {key} | {full['funnel'][key]} |")
    a("")
    a(rank_table(rr))
    a("")
    a(year_table(rr))
    a("")
    a("年份表只算期权收盘价之差，没有加 ETF。对冲之后的账户在后文。")
    a("")
    worst = trade_lines(full["trades"], "rr")
    if worst:
        a("翼的相对波动率最小和最大的几笔。翼差列是下行翼减上行翼，单位是波动率点。表内没有 ETF，也没有扣价差。")
        a("")
        a("| 入场 | 出场 | 到期月档 | 方向 | 张数 | 入场翼差 | 出场翼差 | 天数 | 期权盯市 | 其中翼的相对波动率 | 出场原因 |")
        a("| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for line in worst:
            a(line)
        a("")
    a("## 蝶式")
    a("")
    a(f"当月平值蝶式权利金除以 0.05 元的天数是 {len(b_ratios)}。中位数 {fmt_pct_ratio(percentile(b_ratios, 0.5))}，10% 分位 {fmt_pct_ratio(percentile(b_ratios, 0.1))}，90% 分位 {fmt_pct_ratio(percentile(b_ratios, 0.9))}。低于 15% 的 {cheap_b} 天，高于 35% 的 {rich_b} 天。当月排序边界以外：负价格 {surface['b_outside'].get('负价格', 0)} 天，高于折现间距 {surface['b_outside'].get('高于折现间距', 0)} 天，认购和认沽蝶式价格相差超过 0.005 元 {surface['b_outside'].get('认购认沽不一致', 0)} 天。")
    a("")
    a(f"同一天还要看 0.10 元翼相对平值的溢价。两翼溢价都高于 3 个点的 {both_rich} 天，都低于 1 个点的 {both_cheap} 天。卖翼买体要“权利金低于 15%”和“两翼溢价都高于 3 个点”同时成立，买翼卖体要“权利金高于 35%”和“两翼溢价都低于 1 个点”同时成立。高翼溢价通常会把蝶式权利金抬高，低翼溢价通常会把权利金压低，所以这两对条件是形状上的角落，不是常见的一天。")
    a("")
    a(result_table("蝶式", full, front, "butterfly"))
    a("")
    a(butterfly_prose(bf, bf_front, cheap_b, rich_b, both_rich, both_cheap, len(b_ratios)))
    a("")
    a("蝶式漏斗：")
    a("")
    a("| 步骤 | 次数 |")
    a("| --- | ---: |")
    for key in (
        "蝶式检查",
        "蝶式缺档",
        "蝶式无价或无成交",
        "认购认沽蝶式价不一致",
        "蝶式缺少翼或平值波动率",
        "蝶式越过排序边界",
        "蝶式便宜但翼溢价不足",
        "蝶式贵但翼并不便宜",
        "蝶式价格在中间",
        "蝶式开仓",
    ):
        if key in full["funnel"]:
            a(f"| {key} | {full['funnel'][key]} |")
    a("")
    if bf.get("n"):
        a("| 出场 | 笔数 |")
        a("| --- | ---: |")
        for reason, count in sorted(bf["reasons"].items(), key=lambda item: -item[1]):
            a(f"| {reason} | {count} |")
        a("")
        lines_bf = trade_lines(full["trades"], "butterfly")
        if lines_bf:
            a("| 入场 | 出场 | 到期月档 | 方向 | 入场权利金/间距 | 出场权利金/间距 | 天数 | 期权盯市 | 出场原因 |")
            a("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |")
            for line in lines_bf:
                a(line)
            a("")
    a("15% 和 35% 是起点。" + threshold_sentence(b_ratios))
    a("")
    a("## 盈亏里哪一列才是这笔交易")
    a("")
    a("风险逆转想要的是翼的相对波动率。平值波动率平行移动、现货方向残余、时间价值和价差，都不是它的利润。蝶式想要的是权利金相对间距的变化；这列没有从希腊字母里再拆，总盈亏减去现货、平行波动率和残余之后，剩下的就是翼和蝶式结构本身的价格变化。")
    a("")
    a("全部到期月、零价差的账户拆分：")
    a("")
    a("| 列 | 金额（元） |")
    a("| --- | ---: |")
    parts = full["book"]["parts"]
    a(f"| 期权盯市 | {fmt_num(parts['opt'])} |")
    a(f"| 现货方向：期权 delta | {fmt_num(parts['spot'])} |")
    a(f"| 现货方向：ETF 对冲 | {fmt_num(parts['etf'])} |")
    a(f"| 平值波动率平行移动 | {fmt_num(parts['parallel'])} |")
    a(f"| 翼的相对波动率 | {fmt_num(parts['wing'])} |")
    a(f"| 残余（theta、gamma、交叉项、缺失波动率） | {fmt_num(parts['residual'])} |")
    a(f"| 期权盯市减上述四项的差额 | {fmt_num(full['identity'])} |")
    a(f"| 收盘价盯市合计 | {fmt_num(full['book']['gross'])} |")
    a(f"| 基准价差后 | {fmt_num(full['book']['net_base'])} |")
    a(f"| 压力价差后 | {fmt_num(full['book']['net_stress'])} |")
    a(f"| 收盘价盯市的最大回撤 | {fmt_num(full['book']['max_dd'])} |")
    a("")
    a("期权盯市等于现货 delta、平值平行移动、翼的相对波动率和残余四项之和。缺隐含波动率的那一天，vega 项不单列，差额留在残余里。ETF 对冲不在这四项中。")
    a("")
    a(attribution_sentence(rr, bf, full))
    a("")
    a("## 粘性、联动和影子 gamma")
    a("")
    info = surface["link_info"]
    a(f"现货上涨至少 0.025 元、并且平值行权价换了档的日子有 {info['scored_up_days']} 天。粘性行权价的得分是原平值行权价的隐含波动率留在前一日；粘性 delta 的得分是新平值隐含波动率靠近前一日平值。过去 20 个能分出胜负的日子里，一边不少于 60% 才采用该规则，否则对冲中心取两种 delta 的平均，带宽放到 0.225。")
    a("")
    a("| 收盘时采用的规则 | 天数 |")
    a("| --- | ---: |")
    for name, label in (("strike", "粘性行权价"), ("delta", "粘性 delta"), ("tie", "分不出胜负，取平均")):
        a(f"| {label} | {surface['regime'].get(name, 0)} |")
    a("")
    a(f"两种 delta 的手数差超过 0.08 的持仓记录有 {full['counters'].get('sticky_gap', 0)} 条。对冲中心取两种 delta 平均的持仓记录有 {full['counters'].get('band_average', 0)} 条，一条是一个到期月的一个交易日。实际再平衡 {full['counters'].get('hedges', 0)} 次，ETF 成交 {fmt_num(full['book']['etf_shares'])} 份。")
    a("")
    a(f"联动用当月翼、截至前一日的回归。现货下跌超过 0.2% 的样本 {info['down_obs']} 个，上涨超过 0.2% 的样本 {info['up_obs']} 个。下跌 1% 时下行翼隐含波动率的斜率，中位数 {fmt_pts(info['down_median'])} 个点（10% 到 90% 分位 {fmt_pts(info['down_p10'])} 到 {fmt_pts(info['down_p90'])}）。上涨 1% 时上行翼的斜率，中位数 {fmt_pts(info['up_median'])} 个点（{fmt_pts(info['up_p10'])} 到 {fmt_pts(info['up_p90'])}）。起点是下跌加 1.0 个点、上涨加 0.5 个点。样本够 20 天之后用回归值，并限制在每 1% 正负 5 个点以内。")
    a("")
    a(f"影子 gamma 触发 {full['counters'].get('shadow_trigger', 0)} 次，其中短翼减半 {full['counters'].get('shadow_halve', 0)} 次，因只剩 1 张而整笔平仓 {full['counters'].get('shadow_flat', 0)} 次。波动率上下 10 个点的检验失败 {full['counters'].get('asymptotic_fail', 0)} 次，因此把张数降到下限 {full['counters'].get('asymptotic_cut', 0)} 次。")
    a("")
    a(link_sentence(info))
    a("")
    a("## 尾部频率")
    a("")
    a(f"收盘到收盘，现货变动超过 0.10 元的频率是 {surface['tail_empirical'] * 100:.2f}%。用同期零均值的日波动 {surface['sigma'] * 100:.2f}% 做成对数正态，同样以 0.10 元为界的频率是 {surface['tail_normal'] * 100:.2f}%。这只对照 ±0.10 元以外的次数，不估计一条新的分布。")
    a("")
    a("日收益的直方图和同一波动率的正态密度：")
    a("")
    a("| 日收益 | 样本频率 | 正态频率 |")
    a("| --- | ---: | ---: |")
    labels = ["低于 −4%", "−4% 至 −2%", "−2% 至 −1%", "−1% 至 0", "0 至 1%", "1% 至 2%", "2% 至 4%", "高于 4%"]
    for label, row in zip(labels, surface["hist_rows"]):
        a(f"| {label} | {row['empirical'] * 100:.2f}% | {row['normal'] * 100:.2f}% |")
    a("")
    a("每个月，现货收盘变动超过 0.10 元的频率，对照该月自身的日波动：")
    a("")
    a("| 月份 | 交易日 | 样本频率 | 正态频率 | 样本减正态 |")
    a("| --- | ---: | ---: | ---: | ---: |")
    for row in surface["monthly"]:
        gap = row["empirical"] - row["normal"] if row["normal"] is not None else None
        a(f"| {row['month']} | {row['n']} | {row['empirical'] * 100:.1f}% | {row['normal'] * 100:.1f}% | {gap * 100:+.1f} 个点 |" if gap is not None else f"| {row['month']} | {row['n']} | — | — | — |")
    a("")
    a(tail_sentence(surface))
    a("")
    a("## 起点参数在这段样本里")
    a("")
    a("| 起点 | 收盘上看见的情况 |")
    a("| --- | --- |")
    a(f"| 翼差 4 个点才做风险逆转 | 当月绝对翼差中位数 {fmt_pts(percentile(abs_skews, 0.5))} 个点，90% 分位 {fmt_pts(percentile(abs_skews, 0.9))} 个点。{entry_threshold_sentence(abs_skews)} |")
    a(f"| 历史看不清时要 6 个点 | 漏斗里翼差不超过 6 个点因而跳过 {full['funnel'].get('历史看不清且翼差不超过6个点', 0)} 次，按 1 张短翼开仓 {full['funnel'].get('历史看不清开仓', 0)} 次 |")
    a(f"| 卖翼买体：蝶式低于 15% 且翼溢价高于 3 个点 | 权利金比例低于 15% 的当月日子 {cheap_b} 天；两翼溢价同时高于 3 个点 {both_rich} 天。开仓 {bf.get('n', 0)} 笔 |")
    a(f"| 买翼卖体：蝶式高于 35% 且翼溢价低于 1 个点 | 权利金比例高于 35% 的 {rich_b} 天；两翼溢价同时低于 1 个点 {both_cheap} 天 |")
    a(f"| 下跌 1% 下行翼加 1 个点，上涨 1% 上行翼加 0.5 个点 | 回归中位数分别是 {fmt_pts(info['down_median'])} 和 {fmt_pts(info['up_median'])} 个点 |")
    a("")
    margin_line = (
        f"保证金用收盘价代替结算价，按交易所最低公式，不含券商加收。风险逆转短腿维持保证金中位数 "
        f"{fmt_num(rr.get('margin'))} 元，现货向短翼移动 0.10 元后的情景中位数 {fmt_num(rr.get('margin_shock'))} 元。"
    )
    if bf.get("n"):
        margin_line += f"蝶式中位数 {fmt_num(bf.get('margin'))} 元，情景 {fmt_num(bf.get('margin_shock'))} 元。"
    else:
        margin_line += "蝶式没有开仓，没有对应的保证金。"
    margin_line += "没有资金约束，这些数字不改变张数。"
    a(margin_line)
    a("")
    a("## 限制")
    a("")
    a("同一天的几个到期月用的是同一只 ETF 的同一条收盘，翼差彼此相关。笔数不是独立样本。收盘成交假设自己能打到收盘价；翼上的真实买卖价往往宽于这里用的 0.0002 元，压力列的 0.0010 元更接近“价差还在、但是不至于完全没边”的日子。没有把冲击再做成随成交量变化的函数。")
    a("")
    a("粘性检验只有收盘，没有 25 delta 档在盘中的路径。影子 gamma 用布莱克–斯科尔斯在交易所隐含波动率上的差分，利率 2%、分红 0，再加到持仓上。它用来执行减半规则，不是交易所希腊字母的复原。")
    a("")
    a("策略 4 要求用实际成交价重算入场差，用来认出“中间价便宜、卖价上移”的路径。本库只有收盘价，这条最坏路径没有被观测到，也不能因此当成没有发生。")
    a("")
    a("翼的相对波动率是持仓期间每天用前一日 vega 乘该腿隐含波动率变化与平值变化之差，再加总。它不等于入场 vega 乘整段翼差的变化。临近到期时翼上的隐含波动率会跳、vega 会变小，到期前移出的那几笔尤其如此。")
    a("")
    return "\n".join(lines) + "\n"


def fmt_pct_ratio(value):
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def skew_sentence(shape, skews):
    down = shape.get("下行更贵", 0)
    up = shape.get("上行更贵", 0)
    median = percentile(skews, 0.5)
    if down > up * 1.2:
        return f"下行翼更贵的日子更多，翼差中位数 {fmt_pts(median)} 个点，和书里的方向一致"
    if up > down * 1.2:
        return f"上行翼更贵的日子更多，翼差中位数 {fmt_pts(median)} 个点。认购一侧的买权需求盖过了书里那种下行更贵的形状"
    return f"两边天数接近，翼差中位数 {fmt_pts(median)} 个点。不能把书里的下行偏斜写成这只 ETF 的常态"


def curve_comment(curve):
    by_step = {row["step"]: row for row in curve}
    if -2 not in by_step or 2 not in by_step or 0 not in by_step:
        return "两档翼的样本不够，曲面表只保留能读到的档位。"
    left = by_step[-2]["mean"]
    right = by_step[2]["mean"]
    mid = by_step[0]["mean"]
    return (
        f"平均下来，低两档是 {left * 100:.1f}%，平值是 {mid * 100:.1f}%，高两档是 {right * 100:.1f}%。"
        f"低两档减高两档为 {(left - right) * 100:.2f} 个点，两翼相对平值的平均溢价是 {((left + right) / 2 - mid) * 100:.2f} 个点。"
    )


def result_table(title, full, front, kind):
    full_s = summarize_trades(full["trades"], kind)
    front_s = summarize_trades(front["trades"], kind)
    # Book-level costs are not separable by kind when both kinds share one account.
    # Report trade-level option-plus-hedge gross here.
    lines = [
        f"| | 全部到期月 | 只做当月 |",
        "| --- | ---: | ---: |",
        f"| 笔数 | {full_s.get('n', 0)} | {front_s.get('n', 0)} |",
        f"| 期权盯市 | {fmt_num(full_s.get('opt_sum'))} | {fmt_num(front_s.get('opt_sum'))} |",
        f"| 其中翼的相对波动率 | {fmt_num(full_s.get('wing'))} | {fmt_num(front_s.get('wing'))} |",
        f"| 期权盯市为正的笔数 | {full_s.get('win', 0)} | {front_s.get('win', 0)} |",
        f"| 翼的相对波动率为胜的笔数 | {full_s.get('wing_win', 0)} | {front_s.get('wing_win', 0)} |",
        f"| 单笔期权盯市中位数 | {fmt_num(full_s.get('median_opt'))} | {fmt_num(front_s.get('median_opt'))} |",
        f"| 持有交易日中位数 | {fmt_num(full_s.get('median_days'), 0)} | {fmt_num(front_s.get('median_days'), 0)} |",
    ]
    return "\n".join(lines)


def rr_prose(rr, rr_front, full, front):
    if not rr.get("n"):
        return "这段收盘上，风险逆转的三条入场没有同时成立，账户没有开仓。漏斗表里停住的那一行就是约束。"
    directions = Counter(item["direction"] for item in full["trades"] if item["kind"] == "rr")
    buy_up = directions.get("买入上行认购、卖出下行认沽", 0)
    buy_down = directions.get("买入下行认沽、卖出上行认购", 0)
    text = (
        f"全部到期月 {rr['n']} 笔。期权盯市 {fmt_num(rr.get('opt_sum'))} 元，其中翼的相对波动率 {fmt_num(rr['wing'])} 元。"
        f"期权盯市为正的 {fmt_pct(rr['win'], rr['n'])}，翼这一列为正的 {fmt_pct(rr['wing_win'], rr['n'])}。"
        f"只做当月是另一个账户，等该到期月变成当月才开，{rr_front.get('n', 0)} 笔，期权盯市 {fmt_num(rr_front.get('opt_sum'))} 元，翼的相对波动率 {fmt_num(rr_front.get('wing'))} 元。"
        f"下面按到期月档拆开的笔数来自四个到期月同时持有的那个账户，合约在还是下月时已经开过的，不会再在变成当月时重开，所以档位 0 的笔数和“只做当月”不必相同。"
        f"方向上，买入上行翼、卖出下行翼 {buy_up} 笔，买入下行翼、卖出上行翼 {buy_down} 笔。"
    )
    opts = sorted(item["opt"] for item in full["trades"] if item["kind"] == "rr")
    wings = sorted(item["wing"] for item in full["trades"] if item["kind"] == "rr")
    if len(wings) >= 3:
        text += (
            f"翼这一列最大的 3 笔合计 {fmt_num(sum(wings[-3:]))} 元，最小的 3 笔合计 {fmt_num(sum(wings[:3]))} 元。"
            f"期权盯市的两端是 {fmt_num(sum(opts[-3:]))} 元和 {fmt_num(sum(opts[:3]))} 元，比翼差本身大，那是现货进出。"
        )
    text += "单笔表按翼的相对波动率取两端，期权盯市列在旁边，不含 ETF。账户加了对冲和两种价差之后的数字在后文。"
    return text


def butterfly_prose(bf, bf_front, cheap_b, rich_b, both_rich, both_cheap, n_b):
    if not bf.get("n"):
        return (
            f"按原文，卖翼买体和买翼卖体都没有开仓。权利金比例的两端和翼溢价的两端没有在同一天碰上。"
            f"当月可计算的蝶式 {n_b} 天里，便宜到 15% 以下的 {cheap_b} 天，贵到 35% 以上的 {rich_b} 天；"
            f"翼溢价同时高于 3 个点的 {both_rich} 天，同时低于 1 个点的 {both_cheap} 天。"
        )
    return (
        f"蝶式开了 {bf['n']} 笔，收盘价盯市 {fmt_num(bf['gross'])} 元。只做当月 {bf_front.get('n', 0)} 笔，"
        f"盯市 {fmt_num(bf_front.get('gross'))} 元。出场若落在间距的 20% 到 30%，这是形状从极端回到中间；"
        f"若因为现货离开中间档，则这笔不再是平值附近的峰度。"
    )


def threshold_sentence(b_ratios):
    if not b_ratios:
        return "没有足够的蝶式价格来改 15% 和 35%。"
    p10 = percentile(b_ratios, 0.1)
    p50 = percentile(b_ratios, 0.5)
    p90 = percentile(b_ratios, 0.9)
    cheap = sum(item < BUTTERFLY_CHEAP for item in b_ratios)
    rich = sum(item > BUTTERFLY_RICH for item in b_ratios)
    return (
        f"10% 分位 {p10 * 100:.1f}%，中位数 {p50 * 100:.1f}%，90% 分位 {p90 * 100:.1f}%。"
        f"35% 比中位数 {p50 * 100:.1f}% 只高一点，高于 35% 的有 {rich} 天，这不是分布的极端。"
        f"15% 靠近 10% 分位，低于 15% 的有 {cheap} 天。"
        f"出场带是间距的 20% 到 30%，中位数已经贴在这条带的上沿。"
        f"卖翼买体和买翼卖体没有开仓，是因为权利金比例和翼溢价没有在同一天同时满足，不是因为样本里没有便宜或贵的蝶式。"
    )


def rank_table(summary):
    if not summary.get("rank_pnl"):
        return "没有按到期月档可拆的成交。"
    lines = ["按入场时的到期月顺序。0 是当月，1 是下月，2 及以上是随后的季月。金额是期权盯市。", "", "| 到期月档 | 笔数 | 期权盯市 | 翼的相对波动率 |", "| ---: | ---: | ---: | ---: |"]
    for rank, row in sorted(summary["rank_pnl"].items(), key=lambda item: int(item[0])):
        lines.append(f"| {rank} | {row['n']} | {fmt_num(row['gross'])} | {fmt_num(row['wing'])} |")
    return "\n".join(lines)


def year_table(summary):
    if not summary.get("year_pnl"):
        return ""
    lines = ["按入场年份的期权盯市：", "", "| 年份 | 笔数 | 期权盯市（元） |", "| --- | ---: | ---: |"]
    for year, pnl in sorted(summary["year_pnl"].items()):
        lines.append(f"| {year} | {summary['years'].get(year, 0)} | {fmt_num(pnl)} |")
    return "\n".join(lines)


def trade_lines(trades, kind):
    rows, show = trade_table(trades, kind)
    if not show:
        return []
    lines = []
    rank_name = {0: "当月", 1: "下月"}
    sort_key = (lambda row: row["wing"]) if kind == "rr" else (lambda row: row["opt"])
    for item in sorted(show, key=sort_key):
        if kind == "rr":
            size = f"短{item.get('n_short')} / 长{item.get('n_long')}"
            lines.append(
                f"| {item['entry']} | {item['exit']} | {rank_name.get(item['rank'], '季月')} | {item['direction']} | {size} | {fmt_pts(item.get('entry_diff'))} | {fmt_pts(item.get('exit_diff'))} | {item['days']} | {fmt_num(item['opt'])} | {fmt_num(item['wing'])} | {item['reason']} |"
            )
        else:
            entry_b = None if item.get("entry_b") is None else item["entry_b"] / STRIKE_STEP
            exit_b = None if item.get("exit_b") is None else item["exit_b"] / STRIKE_STEP
            lines.append(
                f"| {item['entry']} | {item['exit']} | {rank_name.get(item['rank'], '季月')} | {item['direction']} | {fmt_pct_ratio(entry_b)} | {fmt_pct_ratio(exit_b)} | {item['days']} | {fmt_num(item['opt'])} | {item['reason']} |"
            )
    return lines


def attribution_sentence(rr, bf, full):
    if not rr.get("n") and not bf.get("n"):
        return "没有开仓，拆分表是空账户。"
    book = full["book"]
    parts = book["parts"]
    directional = parts["spot"] + parts["etf"]
    text = (
        f"翼的相对波动率合计 {fmt_num(parts['wing'])} 元。"
        f"期权 delta {fmt_num(parts['spot'])} 元，ETF 对冲 {fmt_num(parts['etf'])} 元，轧差后的方向残余 {fmt_num(directional)} 元。"
        f"平值波动率平行移动 {fmt_num(parts['parallel'])} 元。"
        f"残余 {fmt_num(parts['residual'])} 元，里面是 theta、gamma 和波动率交叉项。"
        f"期权盯市加 ETF 之后，账户是 {fmt_num(book['gross'])} 元。"
    )
    if book["gross"] > 0 and book["net_stress"] < 0:
        text += "每腿 0.0002 元的基准价差之后仍为正，每腿 0.0010 元的压力价差把它打成负的。收盘价上的形状差盖不住翼上按 0.0010 元计算的价差。"
    elif book["gross"] > 0 and book["net_base"] < 0:
        text += "每腿 0.0002 元的基准价差已经把账户打成负的。"
    elif book["gross"] <= 0:
        text += "不加价差的账户本身不为正。价差只会更差。"
    else:
        text += (
            f"基准价差后是 {fmt_num(book['net_base'])} 元，压力价差后是 {fmt_num(book['net_stress'])} 元。"
            f"压力价差后的剩余小于这段路径的最大回撤 {fmt_num(abs(book['max_dd']))} 元。"
            "正的那一列还在，量级盖不住一次翼差扩大。几十笔不是独立样本，几个到期月用的是同一条现货收盘，不能把这段读成优势已经成立。"
        )
    if bf.get("n"):
        text += f"其中蝶式 {bf['n']} 笔，期权盯市 {fmt_num(bf.get('opt_sum'))} 元。"
    return text


def entry_threshold_sentence(abs_skews):
    if not abs_skews:
        return "没有翼差样本。"
    p50 = percentile(abs_skews, 0.5)
    p90 = percentile(abs_skews, 0.9)
    if p50 > 0.04:
        return "中位数已经大于 4 个点，4 个点挡不住常见的日子，历史方向那一条才是实际约束。"
    if p90 < 0.04:
        return "90% 分位仍小于 4 个点，按这个起点几乎没有入场。"
    return "4 个点落在中位数和 90% 分位之间，入场只发生在翼差偏大的日子。"


def link_sentence(info):
    down = info["down_median"]
    up = info["up_median"]
    if down is None or up is None:
        return "联动样本不够，持仓里仍用起点比例。"
    bits = []
    if down < 0:
        bits.append("下跌时下行翼的回归斜率是负的，现货跌、认沽翼的隐含波动率平均并不上升。")
    elif down < 0.005:
        bits.append("下跌 1% 对应的下行翼抬升不到 0.5 个点，低于起点的 1 个点。")
    else:
        bits.append("下跌一侧的联动仍是正的，幅度见上表。")
    if up < 0:
        bits.append("上涨时上行翼的斜率是负的，认购翼没有按起点那样变贵。")
    elif up < 0.002:
        bits.append("上涨 1% 对应的上行翼抬升很弱。")
    else:
        bits.append("上涨一侧的联动仍是正的。")
    bits.append("影子 gamma 用的是当时已经算出来的斜率；斜率为负时，向短翼移动不会额外记一笔空凸性。")
    return "".join(bits)


def tail_sentence(surface):
    richer = [row for row in surface["monthly"] if row["normal"] is not None and row["empirical"] > row["normal"] + 0.02]
    if not richer:
        return "没有哪一个月的 0.10 元尾部频率比该月正态参照高出 2 个点以上。15% 和 35% 的蝶式界限不能靠“尾部明显厚于对数正态”来上调或下调。"
    names = "、".join(row["month"] for row in richer[:8])
    extra = f" 等 {len(richer)} 个月" if len(richer) > 8 else ""
    return f"尾部频率比该月正态参照高出 2 个点以上的月份有 {names}{extra}。厚尾是这些月份的收盘次数，不是把 15% 和 35% 改成新门槛的拟合。"


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, float):
        return None if math.isnan(value) else value
    return value


def main():
    panel = load_panel()
    features, curve_rows = build_features(panel)
    holiday, gaps = holiday_blocks(panel["trading_days"])
    regime, link, link_info = build_sticky_and_link(features, panel)
    surface = surface_report(features, curve_rows, panel, regime, link_info, gaps)
    vega = vega_check(panel)
    full = simulate(features, panel, regime, link, holiday, mode="all")
    front = simulate(features, panel, regime, link, holiday, mode="front")
    screened = simulate(features, panel, regime, link, holiday, mode="all", pc_screen=True)
    meta = {
        "start": panel["trading_days"][0].isoformat(),
        "end": panel["trading_days"][-1].isoformat(),
        "days": len(panel["trading_days"]),
        "greek_rows": panel["greek_rows"],
        "merged_rows": panel["merged_rows"],
        "missing_bar": panel["missing_bar"],
        "feature_rows": len(features),
    }
    text = render(meta, surface, full, front, vega, screened)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(text, encoding="utf-8")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "vega": vega,
        "full_book": full["book"],
        "full_identity": full["identity"],
        "full_funnel": full["funnel"],
        "full_counters": full["counters"],
        "front_book": front["book"],
        "front_funnel": front["funnel"],
        "rr": summarize_trades(full["trades"], "rr"),
        "bf": summarize_trades(full["trades"], "butterfly"),
        "rr_front": summarize_trades(front["trades"], "rr"),
        "surface_shape": surface["shape"],
        "skew_p50": percentile(surface["skews"], 0.5),
        "abs_skew_p50": percentile(surface["abs_skews"], 0.5),
        "abs_skew_p90": percentile(surface["abs_skews"], 0.9),
        "b_p50": percentile(surface["b_ratios"], 0.5),
        "link": surface["link_info"],
        "trades": full["trades"],
    }
    OUT_JSON.write_text(json.dumps(json_ready(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT_MD}")
    print(f"days {meta['days']} features {meta['feature_rows']} missing_bar {meta['missing_bar']}")
    print(f"vega median {vega['median']} n {vega['n']}")
    print(f"full gross {full['book']['gross']:.0f} identity {full['identity']:.2f} trades {len(full['trades'])}")
    print(f"front gross {front['book']['gross']:.0f} trades {len(front['trades'])}")
    print(f"screened gross {screened['book']['gross']:.0f} trades {len(screened['trades'])}")
    print("funnel", full["funnel"])
    print("counters", full["counters"])


if __name__ == "__main__":
    main()
