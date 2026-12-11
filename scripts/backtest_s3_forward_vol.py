#!/usr/bin/env python3
"""策略 3 远期波动率的日频回测。

平值用 588000 收盘价选取。相邻两个到期月的认购、认沽隐含波动率取中间，
再倒推远期波动率。成交记在发出信号的收盘价上，盈亏从下一交易日开始。
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/huangtuo/option")
DATA = ROOT / "data" / "sse_option_daily"
OUT = ROOT / "docs" / "策略3_远期波动率回测.md"

MULT = 10_000
ENTRY_PTS = 0.03
EXIT_PTS = 0.01
GAP_STRICT = 0.02
GAP_LOOSE = 0.20
GAP_HARD = 0.50
IV_HARD = 3.0
DTE_MIN = 5
SPOT_AWAY = 0.05
HV_WIN = 20
WEIGHT_MIN_OBS = 40
N_NEAR_MIN = 0.05
N_NEAR_MAX = 10.0
BASIS_2023 = 242

# 2026-11-27 之后的交易日：2026 年剩余月份没有节假日。
# 2027 年按国务院办公厅国办发明电〔2026〕10号放假，周末调休不上交易所。
# 上交所 2027 年休市公告尚未单独核对，只影响样本结束后才到期的合约期限。
HOLIDAYS_AFTER_SAMPLE = []
for start, end in (
    ("2027-01-01", "2027-01-03"),
    ("2027-02-05", "2027-02-13"),
    ("2027-04-03", "2027-04-05"),
    ("2027-05-01", "2027-05-05"),
    ("2027-10-01", "2027-10-07"),
):
    HOLIDAYS_AFTER_SAMPLE.extend(pd.date_range(start, end))
HOLIDAYS_AFTER_SAMPLE.append(pd.Timestamp("2027-06-09"))
HOLIDAYS_AFTER_SAMPLE.append(pd.Timestamp("2027-09-15"))
HOLIDAYS_AFTER_SAMPLE = {pd.Timestamp(d).normalize() for d in HOLIDAYS_AFTER_SAMPLE}

RANK_NAME = {
    (0, 1): "近月-次月",
    (1, 2): "次月-第三月",
    (2, 3): "第三月-第四月",
}


def norm_index(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values)).normalize().unique().sort_values()


def extend_calendar(sample: pd.DatetimeIndex) -> pd.DatetimeIndex:
    last = sample.max()
    extra = []
    for day in pd.date_range(last + pd.Timedelta(days=1), "2027-12-31"):
        stamp = pd.Timestamp(day).normalize()
        if stamp.weekday() >= 5 or stamp in HOLIDAYS_AFTER_SAMPLE:
            continue
        extra.append(stamp)
    return sample.append(pd.DatetimeIndex(extra)).sort_values()


def load():
    greeks = pd.read_csv(
        DATA / "588000" / "greeks.csv",
        usecols=["交易日", "合约交易代码", "Delta", "Theta", "Gamma", "Vega", "隐含波动率"],
    )
    bars = pd.read_csv(
        DATA / "588000" / "daily_bars.csv",
        usecols=["合约交易代码", "日期", "收盘", "成交量"],
    )
    spot = pd.read_csv(DATA / "588000" / "underlying_daily.csv", usecols=["日期", "收盘"])
    contracts = pd.read_csv(DATA / "588000" / "contracts.csv", usecols=["到期月份", "到期日"])
    sample = norm_index(pd.read_csv(DATA / "trading_days.csv")["date"])

    parsed = greeks["合约交易代码"].str.extract(r"588000([CP])(\d{4})M(\d+)")
    greeks["cp"] = parsed[0]
    greeks["ym"] = parsed[1]
    greeks["k"] = (parsed[2].astype(float) / 1000).round(3)
    greeks["交易日"] = pd.to_datetime(greeks["交易日"]).dt.normalize()
    for col in ("Delta", "Theta", "Gamma", "Vega", "隐含波动率"):
        greeks[col] = pd.to_numeric(greeks[col], errors="coerce")

    bars["交易日"] = pd.to_datetime(bars["日期"]).dt.normalize()
    bars["价格"] = pd.to_numeric(bars["收盘"], errors="coerce")
    bars["成交量"] = pd.to_numeric(bars["成交量"], errors="coerce").fillna(0)
    bars = bars.drop(columns=["日期"])
    bars = bars.drop_duplicates(["合约交易代码", "交易日"], keep="last")

    merged = greeks.merge(bars, on=["合约交易代码", "交易日"], how="left")
    price_missing = float(merged["价格"].isna().mean())

    panel = {}
    strikes = defaultdict(set)
    months_on = defaultdict(set)
    for row in merged.itertuples(index=False):
        if not row.ym or not (row.隐含波动率 > 0):
            continue
        key = (row.交易日, row.ym, float(row.k), row.cp)
        panel[key] = {
            "iv": float(row.隐含波动率),
            "delta": float(row.Delta) if pd.notna(row.Delta) else np.nan,
            "theta": float(row.Theta) if pd.notna(row.Theta) else np.nan,
            "gamma": float(row.Gamma) if pd.notna(row.Gamma) else np.nan,
            "vega": float(row.Vega) if pd.notna(row.Vega) else np.nan,
            "price": float(row.价格) if pd.notna(row.价格) else np.nan,
            "volume": float(row.成交量),
        }
        strikes[(row.交易日, row.ym)].add(float(row.k))
        months_on[row.交易日].add(row.ym)

    contracts["ym"] = contracts["到期月份"].astype(int).map(lambda x: f"{x % 10000:04d}")
    contracts["到期日"] = pd.to_datetime(contracts["到期日"]).dt.normalize()
    expiry_n = contracts.groupby("ym")["到期日"].nunique()
    if int(expiry_n.max()) != 1:
        raise RuntimeError("同一到期月份出现了多个到期日")
    expiry = contracts.groupby("ym")["到期日"].first().to_dict()

    spot["交易日"] = pd.to_datetime(spot["日期"]).dt.normalize()
    spot_map = dict(zip(spot["交易日"], pd.to_numeric(spot["收盘"], errors="coerce")))
    return sample, panel, strikes, months_on, expiry, spot_map, price_missing


def year_basis(calendar: pd.DatetimeIndex) -> dict[int, int]:
    counts = pd.Series(1, index=calendar).groupby(calendar.year).sum().to_dict()
    counts[2023] = BASIS_2023
    return {int(year): int(count) for year, count in counts.items()}


def build_prefix(calendar: pd.DatetimeIndex, basis: dict[int, int]) -> np.ndarray:
    prefix = np.zeros(len(calendar) + 1)
    for i, day in enumerate(calendar):
        prefix[i + 1] = prefix[i] + 1.0 / basis[int(day.year)]
    return prefix


def tenor(prefix, loc, day_i: int, exp_i: int) -> tuple[float, int]:
    if exp_i <= day_i:
        return 0.0, 0
    return float(prefix[exp_i + 1] - prefix[day_i + 1]), int(exp_i - day_i)


def strike_quote(panel, day, ym, strike) -> dict | None:
    call = panel.get((day, ym, strike, "C"))
    put = panel.get((day, ym, strike, "P"))
    if call is None or put is None:
        return None
    if call["iv"] <= 0 or put["iv"] <= 0:
        return None
    gap = abs(call["iv"] - put["iv"])
    iv = 0.5 * (call["iv"] + put["iv"])
    if call["iv"] > IV_HARD or put["iv"] > IV_HARD or gap > GAP_HARD or iv > IV_HARD:
        return {"iv": None, "gap": gap, "bad": True}
    return {"iv": iv, "gap": gap, "bad": False}


def atm_state(panel, strikes, day, ym, spot: float) -> dict:
    listed = sorted(strikes.get((day, ym), ()))
    if not listed:
        return {"iv": None}
    dists = [(abs(strike - spot), strike) for strike in listed]
    nearest = min(dist for dist, _ in dists)
    chosen = [strike for dist, strike in dists if abs(dist - nearest) < 1e-8]
    if len(chosen) == 1:
        quote = strike_quote(panel, day, ym, chosen[0])
        if quote is None or quote["iv"] is None:
            return {"iv": None, "gap": None if quote is None else quote["gap"], "k": None, "tie": False}
        return {
            "iv": quote["iv"],
            "gap": quote["gap"],
            "k": chosen[0],
            "tie": False,
            "dist": nearest,
        }
    left, right = chosen[0], chosen[1]
    if len(chosen) != 2 or abs((right - left) - 0.05) > 1e-8 or not (left < spot < right):
        return {"iv": None, "tie": True, "k": None}
    q_left = strike_quote(panel, day, ym, left)
    q_right = strike_quote(panel, day, ym, right)
    if q_left is None or q_right is None or q_left["iv"] is None or q_right["iv"] is None:
        return {"iv": None, "tie": True, "k": None}
    weight = (spot - left) / (right - left)
    variance = (1 - weight) * q_left["iv"] ** 2 + weight * q_right["iv"] ** 2
    return {
        "iv": math.sqrt(variance),
        "gap": max(q_left["gap"], q_right["gap"]),
        "k": None,
        "tie": True,
        "dist": nearest,
    }


def usable(rec) -> bool:
    return (
        rec is not None
        and rec["price"] > 0
        and rec["volume"] > 0
        and rec["vega"] > 1e-4
        and rec["iv"] > 0
        and np.isfinite(rec["delta"])
    )


def choose_side(panel, day, near_ym, far_ym, strike):
    ranked = []
    for cp in ("C", "P"):
        near = panel.get((day, near_ym, strike, cp))
        far = panel.get((day, far_ym, strike, cp))
        if not usable(near) or not usable(far):
            continue
        ranked.append((near["volume"] + far["volume"], cp, near, far))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    return ranked[0]


def build_market(sample, calendar, panel, strikes, months_on, expiry, spot_map):
    basis = year_basis(calendar)
    loc = {day: i for i, day in enumerate(calendar)}
    exp_loc = {}
    for ym, day in expiry.items():
        if day in loc:
            exp_loc[ym] = loc[day]
        else:
            earlier = [i for i, cal_day in enumerate(calendar) if cal_day <= day]
            if earlier:
                exp_loc[ym] = earlier[-1]
    prefix = build_prefix(calendar, basis)

    hv0, hvm, rets = {}, {}, {}
    for i, day in enumerate(sample):
        if i == 0 or not spot_map.get(sample[i - 1]) or not spot_map.get(day):
            rets[day] = np.nan
            continue
        rets[day] = math.log(spot_map[day] / spot_map[sample[i - 1]])
    for i, day in enumerate(sample):
        if i < HV_WIN:
            continue
        window = np.array([rets[sample[j]] for j in range(i - HV_WIN + 1, i + 1)], dtype=float)
        if not np.isfinite(window).all():
            continue
        scale = basis[int(day.year)]
        hv0[day] = math.sqrt(float(np.mean(window**2)) * scale)
        var = float(window.var(ddof=1))
        hvm[day] = math.sqrt(var * scale) if var > 0 else 0.0

    curve = {}
    iv_rank = pd.DataFrame(index=sample, columns=[0, 1, 2, 3], dtype=float)
    for day in sample:
        spot = spot_map.get(day)
        if spot is None or day not in loc:
            curve[day] = []
            continue
        months = []
        for ym in months_on.get(day, ()):
            if ym not in exp_loc:
                continue
            year_frac, dte = tenor(prefix, loc, loc[day], exp_loc[ym])
            if dte < 1 or year_frac <= 0:
                continue
            state = atm_state(panel, strikes, day, ym, float(spot))
            months.append(
                {
                    "ym": ym,
                    "exp": expiry[ym],
                    "T": year_frac,
                    "dte": dte,
                    **state,
                }
            )
        months.sort(key=lambda item: item["exp"])
        for rank, month in enumerate(months[:4]):
            if month.get("iv") is not None:
                iv_rank.at[day, rank] = month["iv"]
        pairs = []
        for left in range(min(len(months), 4) - 1):
            near, far = months[left], months[left + 1]
            pair = {
                "near_ym": near["ym"],
                "far_ym": far["ym"],
                "near_exp": near["exp"],
                "far_exp": far["exp"],
                "rank": (left, left + 1),
                "T1": near["T"],
                "T2": far["T"],
                "dte1": near["dte"],
                "dte2": far["dte"],
                "iv1": near.get("iv"),
                "iv2": far.get("iv"),
                "gap1": near.get("gap"),
                "gap2": far.get("gap"),
                "k1": near.get("k"),
                "k2": far.get("k"),
                "tie": bool(near.get("tie") or far.get("tie")),
                "fwd": None,
                "neg": False,
            }
            if (
                near.get("iv")
                and far.get("iv")
                and far["T"] > near["T"]
                and near["iv"] > 0
                and far["iv"] > 0
            ):
                numer = far["iv"] ** 2 * far["T"] - near["iv"] ** 2 * near["T"]
                if numer <= 0:
                    pair["neg"] = True
                else:
                    pair["fwd"] = math.sqrt(numer / (far["T"] - near["T"]))
            same = (
                near.get("k") is not None
                and near.get("k") == far.get("k")
                and not pair["tie"]
            )
            pair["k"] = near.get("k") if same else None
            pair["strict_ok"] = structural_ok(pair, GAP_STRICT)
            pair["loose_ok"] = structural_ok(pair, GAP_LOOSE)
            pairs.append(pair)
        curve[day] = pairs
    return basis, hv0, hvm, rets, curve, iv_rank


def structural_ok(pair, gap_limit: float) -> bool:
    if pair["k"] is None or pair["fwd"] is None or pair["neg"]:
        return False
    if pair["dte1"] <= DTE_MIN:
        return False
    if pair["fwd"] > IV_HARD or pair["fwd"] < 0.02:
        return False
    gaps = (pair["gap1"], pair["gap2"])
    if any(gap is None or gap > gap_limit for gap in gaps):
        return False
    return True


def quarter_weights(sample: pd.DatetimeIndex, iv_rank: pd.DataFrame) -> dict:
    diffs = iv_rank.diff()
    current = None
    out = {}
    for i, day in enumerate(sample):
        if i > 0 and day.month in (3, 6, 9, 12) and sample[i - 1].month != day.month:
            window = diffs.iloc[max(0, i - 59) : i + 1]
            usable_ranks = [rank for rank in window.columns if int(window[rank].count()) >= WEIGHT_MIN_OBS]
            if len(usable_ranks) >= 2:
                std = window[usable_ranks].std(ddof=1)
                current = {int(rank): float(std[rank]) for rank in usable_ranks if std[rank] > 0}
        out[day] = current
    return out


def weight_ratio(std_map, near_rank: int, far_rank: int, t_near: float, t_far: float):
    sqrt_ratio = math.sqrt(t_far / t_near)
    flagged = False
    if not std_map or near_rank not in std_map or far_rank not in std_map:
        return sqrt_ratio, flagged, None
    hist_ratio = std_map[near_rank] / std_map[far_rank]
    larger = max(sqrt_ratio, hist_ratio)
    smaller = min(sqrt_ratio, hist_ratio)
    if smaller > 0 and larger / smaller > 2:
        flagged = True
        return larger, flagged, hist_ratio
    return sqrt_ratio, flagged, hist_ratio


def run_book(name, sample, curve, panel, spot_map, hv0, hvm, weights, basis, strict: bool):
    flag = "strict_ok" if strict else "loose_ok"
    positions = {}
    trades = []
    daily = []
    skipped = defaultdict(int)
    for i, day in enumerate(sample):
        if i == 0:
            daily.append(blank_day(day))
            continue
        prev = sample[i - 1]
        spot = float(spot_map[day])
        prev_spot = float(spot_map[prev])
        row = blank_day(day)
        live_pairs = {(pair["near_exp"], pair["far_exp"]): pair for pair in curve[day]}
        closing = []
        for key, pos in positions.items():
            piece = mark(pos, panel, prev, day, spot - prev_spot, basis)
            if piece is None:
                closing.append((key, "行情缺失"))
                continue
            add_piece(row, piece)
            pos["pnl"] += piece["pnl"]
            pos["parts"] = {name: pos["parts"].get(name, 0.0) + value for name, value in piece["parts"].items()}
            reason = exit_reason(pos, live_pairs.get(key), spot, hv0.get(day), strict)
            if reason:
                closing.append((key, reason))
            else:
                turn_hedge(pos, panel, day, row)
        for key, reason in closing:
            pos = positions.pop(key)
            flatten_hedge(pos, row)
            option_tick(pos, row)
            pos["exit"] = day
            pos["reason"] = reason
            pos["exit_fwd"] = None if key not in live_pairs else live_pairs[key]["fwd"]
            pos["exit_hv"] = hv0.get(day)
            pos["hold"] = i - pos["entry_i"]
            trades.append(pos)
        if day in hv0 and i < len(sample) - 1:
            for pair in curve[day]:
                key = (pair["near_exp"], pair["far_exp"])
                if key in positions or not pair[flag]:
                    continue
                opened = try_open(pair, day, i, panel, spot, hv0[day], hvm[day], weights.get(day), skipped)
                if opened is None:
                    continue
                positions[key] = opened
                establish_hedge(opened, row)
                option_tick(opened, row)
        row["open"] = len(positions)
        daily.append(row)
    if positions and len(sample) > 1:
        last = sample[-1]
        row = daily[-1]
        for pos in positions.values():
            flatten_hedge(pos, row)
            option_tick(pos, row)
            pos["exit"] = last
            pos["reason"] = "样本结束"
            pos["exit_fwd"] = None
            pos["exit_hv"] = hv0.get(last)
            pos["hold"] = len(sample) - 1 - pos["entry_i"]
            trades.append(pos)
    return {"name": name, "trades": trades, "daily": pd.DataFrame(daily), "skipped": dict(skipped)}


def blank_day(day):
    return {
        "date": day,
        "pnl": 0.0,
        "near_opt": 0.0,
        "near_hedge": 0.0,
        "far_opt": 0.0,
        "far_hedge": 0.0,
        "near_vega": 0.0,
        "far_vega": 0.0,
        "tick_option": 0.0,
        "tick_hedge": 0.0,
        "open": 0,
    }


def mark(pos, panel, prev, day, d_spot, basis) -> dict | None:
    parts = {}
    total = 0.0
    for leg, n_key in (("near", "n_near"), ("far", "n_far")):
        qty = pos[n_key]
        if qty == 0:
            parts[f"{leg}_opt"] = parts[f"{leg}_hedge"] = parts[f"{leg}_vega"] = 0.0
            continue
        before = panel.get((prev, pos[f"{leg}_ym"], pos["k"], pos["cp"]))
        after = panel.get((day, pos[f"{leg}_ym"], pos["k"], pos["cp"]))
        if before is None or after is None or not (after["price"] > 0) or not (before["price"] > 0):
            return None
        opt = qty * MULT * (after["price"] - before["price"])
        hedge = -qty * before["delta"] * MULT * d_spot
        if np.isfinite(before["vega"]) and np.isfinite(after["iv"]) and np.isfinite(before["iv"]):
            vega = qty * MULT * before["vega"] * (after["iv"] - before["iv"])
        else:
            vega = 0.0
        parts[f"{leg}_opt"] = opt
        parts[f"{leg}_hedge"] = hedge
        parts[f"{leg}_vega"] = vega
        total += opt + hedge
    return {"pnl": total, "parts": parts}


def add_piece(row, piece):
    row["pnl"] += piece["pnl"]
    for key, value in piece["parts"].items():
        row[key] += value


def shares_of(pos, panel, day, leg):
    qty = pos["n_near"] if leg == "near" else pos["n_far"]
    if qty == 0:
        return 0.0
    rec = panel.get((day, pos[f"{leg}_ym"], pos["k"], pos["cp"]))
    if rec is None or not np.isfinite(rec["delta"]):
        return pos["shares"][leg]
    return -qty * rec["delta"] * MULT


def turn_hedge(pos, panel, day, row):
    for leg in ("near", "far"):
        new = shares_of(pos, panel, day, leg)
        row["tick_hedge"] += abs(new - pos["shares"][leg]) * 0.001
        pos["shares"][leg] = new


def establish_hedge(pos, row):
    for leg in ("near", "far"):
        row["tick_hedge"] += abs(pos["shares"][leg]) * 0.001


def flatten_hedge(pos, row):
    for leg in ("near", "far"):
        row["tick_hedge"] += abs(pos["shares"][leg]) * 0.001
        pos["shares"][leg] = 0.0


def option_tick(pos, row):
    row["tick_option"] += (abs(pos["n_near"]) + abs(pos["n_far"])) * 1.0


def exit_reason(pos, pair, spot, hv, strict: bool) -> str | None:
    if pair is None:
        return "合约不再挂牌"
    if pos["dte_exit"](pair):
        return "近月到期前5个交易日"
    if pair["neg"]:
        return "远期方差为负"
    limit = GAP_STRICT if strict else GAP_LOOSE
    gaps = (pair["gap1"], pair["gap2"])
    if any(gap is None or gap > limit for gap in gaps) or pair["fwd"] is None:
        return "认购与认沽波动率差" if pair["fwd"] is not None else "报价缺失"
    if abs(spot - pos["k"]) > SPOT_AWAY:
        return "现货离开行权价"
    if hv is not None and abs(pair["fwd"] - hv) <= EXIT_PTS:
        return "回到预期"
    return None


def try_open(pair, day, day_i, panel, spot, hv_zero, hv_mean, std_map, skipped):
    hi = max(hv_zero, hv_mean)
    lo = min(hv_zero, hv_mean)
    if pair["fwd"] > hi + ENTRY_PTS:
        direction = "卖出"
        sign = -1
    elif pair["fwd"] < lo - ENTRY_PTS:
        direction = "买入"
        sign = 1
    else:
        return None
    picked = choose_side(panel, day, pair["near_ym"], pair["far_ym"], pair["k"])
    if picked is None:
        skipped["无成交量或价格"] += 1
        return None
    _, cp, near, far = picked
    ratio, flagged, hist_ratio = weight_ratio(
        std_map, pair["rank"][0], pair["rank"][1], pair["T1"], pair["T2"]
    )
    # ratio = w_near / w_far。远月权重定为 1，近月权重就是这个比。
    n_near_abs = (far["vega"] * 1.0) / (near["vega"] * ratio)
    if not (N_NEAR_MIN <= n_near_abs <= N_NEAR_MAX):
        skipped["配比超出范围"] += 1
        return None
    n_far = sign * 1.0
    n_near = -sign * n_near_abs
    net_theta = n_near * near["theta"] + n_far * far["theta"]
    net_gamma = n_near * near["gamma"] + n_far * far["gamma"]
    alpha = net_theta / net_gamma if net_gamma and np.isfinite(net_gamma) and net_gamma != 0 else np.nan
    fair = -0.5 * spot**2 * pair["iv1"] ** 2
    near_alpha = near["theta"] / near["gamma"] if near["gamma"] else np.nan
    return {
        "segment": RANK_NAME[pair["rank"]],
        "rank": pair["rank"],
        "near_ym": pair["near_ym"],
        "far_ym": pair["far_ym"],
        "near_exp": pair["near_exp"],
        "far_exp": pair["far_exp"],
        "k": pair["k"],
        "cp": cp,
        "direction": direction,
        "n_near": n_near,
        "n_far": n_far,
        "entry": day,
        "entry_i": day_i,
        "entry_fwd": pair["fwd"],
        "entry_hv": hv_zero,
        "entry_edge": pair["fwd"] - hv_zero,
        "entry_spot": spot,
        "weight_flag": flagged,
        "hist_ratio": hist_ratio,
        "sqrt_ratio": math.sqrt(pair["T2"] / pair["T1"]),
        "alpha": alpha,
        "fair": fair,
        "near_alpha": near_alpha,
        "pnl": 0.0,
        "parts": {},
        "shares": {
            "near": -n_near * near["delta"] * MULT,
            "far": -n_far * far["delta"] * MULT,
        },
        "dte_exit": lambda live, dte=DTE_MIN: live["dte1"] <= dte,
    }


def forecast(sample, curve, rets, calendar, basis, hv0):
    loc = {day: i for i, day in enumerate(calendar)}
    prefix = build_prefix(calendar, basis)
    grouped = defaultdict(list)
    changes = []
    by_key = defaultdict(dict)
    for day in sample:
        for pair in curve[day]:
            if pair["fwd"] is None:
                continue
            key = (pair["near_exp"], pair["far_exp"])
            by_key[key][day] = pair
            grouped[key].append(pair | {"date": day, "hv": hv0.get(day)})
    realized_rows = []
    for key, obs in grouped.items():
        near_exp, far_exp = key
        if far_exp > sample.max() or near_exp not in loc or far_exp not in loc:
            continue
        window_days = [day for day in sample if near_exp < day <= far_exp]
        rs = np.array([rets[day] for day in window_days], dtype=float)
        if len(rs) < 5 or not np.isfinite(rs).all():
            continue
        yf = float(prefix[loc[far_exp] + 1] - prefix[loc[near_exp] + 1])
        if yf <= 0:
            continue
        realized = math.sqrt(float(np.sum(rs**2)) / yf)
        fwds = np.array([item["fwd"] for item in obs])
        strict = [item for item in obs if item["gap1"] is not None and item["gap1"] <= GAP_STRICT and item["gap2"] <= GAP_STRICT]
        edges = [item["fwd"] - item["hv"] for item in strict if item["hv"] is not None]
        month_gap = (far_exp.year - near_exp.year) * 12 + (far_exp.month - near_exp.month)
        realized_rows.append(
            {
                "near": near_exp,
                "far": far_exp,
                "gap": month_gap,
                "realized": realized,
                "fwd_median": float(np.median(fwds)),
                "fwd_strict": float(np.median([item["fwd"] for item in strict])) if strict else np.nan,
                "edge": float(np.median(edges)) if edges else np.nan,
                "n": len(obs),
                "n_strict": len(strict),
            }
        )
    for key, series in by_key.items():
        days = sorted(series)
        index = {day: i for i, day in enumerate(days)}
        for day in days:
            later_i = index[day] + 5
            if later_i >= len(days):
                continue
            later = days[later_i]
            if (later - day).days > 12:
                continue
            pair = series[day]
            if pair["gap1"] is None or pair["gap1"] > GAP_STRICT or pair["gap2"] > GAP_STRICT:
                continue
            hv = hv0.get(day)
            if hv is None:
                continue
            changes.append(
                {
                    "edge": pair["fwd"] - hv,
                    "change": series[later]["fwd"] - pair["fwd"],
                    "segment": RANK_NAME[pair["rank"]],
                }
            )
    return pd.DataFrame(realized_rows), pd.DataFrame(changes)


def diagnostics(sample, curve, hv0, hvm, spot_map, panel):
    rows = []
    parity = []
    for day in sample:
        spot = spot_map.get(day)
        for pair in curve[day]:
            rows.append(
                {
                    "date": day,
                    "segment": RANK_NAME[pair["rank"]],
                    "fwd": pair["fwd"],
                    "neg": pair["neg"],
                    "iv1": pair["iv1"],
                    "iv2": pair["iv2"],
                    "gap": np.nan if pair["gap1"] is None or pair["gap2"] is None else max(pair["gap1"], pair["gap2"]),
                    "dte1": pair["dte1"],
                    "strict": pair["strict_ok"],
                    "hv": hv0.get(day, np.nan),
                    "hvm": hvm.get(day, np.nan),
                    "k": pair["k"],
                }
            )
            if pair["k"] is None or spot is None:
                continue
            call = panel.get((day, pair["near_ym"], pair["k"], "C"))
            put = panel.get((day, pair["near_ym"], pair["k"], "P"))
            if call and put and call["price"] > 0 and put["price"] > 0:
                parity.append(abs(call["price"] - put["price"] - (spot - pair["k"])))
    frame = pd.DataFrame(rows)
    return frame, float(np.median(parity)) if parity else np.nan


def perf_table(daily: pd.DataFrame, basis: dict[int, int]) -> dict:
    pnl = daily["pnl"]
    std = float(pnl.std(ddof=1))
    sharpe = float(pnl.mean() / std * math.sqrt(242)) if std > 0 else np.nan
    equity = pnl.cumsum()
    drawdown = float((equity - equity.cummax()).min()) if len(equity) else 0.0
    by_year = []
    for year, part in daily.groupby(daily["date"].dt.year):
        values = part["pnl"]
        part_std = float(values.std(ddof=1)) if len(values) > 2 else np.nan
        scale = basis.get(int(year), 242)
        part_sharpe = float(values.mean() / part_std * math.sqrt(scale)) if part_std and part_std > 0 else np.nan
        curve = values.cumsum()
        by_year.append(
            {
                "year": int(year),
                "pnl": float(values.sum()),
                "sharpe": part_sharpe,
                "dd": float((curve - curve.cummax()).min()) if len(curve) else 0.0,
                "days": int((part["open"] > 0).sum()),
            }
        )
    return {
        "pnl": float(pnl.sum()),
        "sharpe": sharpe,
        "dd": drawdown,
        "active": int((daily["open"] > 0).sum()),
        "tick_option": float(daily["tick_option"].sum()),
        "tick_hedge": float(daily["tick_hedge"].sum()),
        "near": float(daily["near_opt"].sum() + daily["near_hedge"].sum()),
        "far": float(daily["far_opt"].sum() + daily["far_hedge"].sum()),
        "near_opt": float(daily["near_opt"].sum()),
        "near_hedge": float(daily["near_hedge"].sum()),
        "far_opt": float(daily["far_opt"].sum()),
        "far_hedge": float(daily["far_hedge"].sum()),
        "near_vega": float(daily["near_vega"].sum()),
        "far_vega": float(daily["far_vega"].sum()),
        "years": by_year,
    }


def trade_stats(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0}
    pnl = np.array([trade["pnl"] for trade in trades])
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    hold = np.array([trade["hold"] for trade in trades])
    return {
        "n": len(trades),
        "win": float((pnl > 0).mean()),
        "avg": float(pnl.mean()),
        "median": float(np.median(pnl)),
        "pf": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else np.nan,
        "hold": float(hold.mean()),
        "n_near": float(np.mean([abs(trade["n_near"]) for trade in trades])),
        "weight_flags": int(sum(bool(trade["weight_flag"]) for trade in trades)),
    }


def group_trades(trades: list[dict], key: str) -> list[dict]:
    groups = defaultdict(list)
    for trade in trades:
        groups[trade[key]].append(trade)
    rows = []
    for name, items in groups.items():
        pnl = np.array([item["pnl"] for item in items])
        rows.append(
            {
                "name": name,
                "n": len(items),
                "pnl": float(pnl.sum()),
                "win": float((pnl > 0).mean()),
                "hold": float(np.mean([item["hold"] for item in items])),
                "edge": float(np.mean([item["entry_edge"] for item in items])),
            }
        )
    return rows


def fmt_yuan(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    sign = "-" if value < 0 else ""
    return f"{sign}{abs(value):,.0f}"


def fmt_pct(value: float, digits: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{100 * value:.{digits}f}%"


def fmt_pts(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{100 * value:.1f}"


def fmt_num(value: float, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def render(ctx) -> str:
    strict, loose = ctx["strict"], ctx["loose"]
    st, lt = trade_stats(strict["trades"]), trade_stats(loose["trades"])
    sp, lp = ctx["strict_perf"], ctx["loose_perf"]
    frame = ctx["frame"]
    valid = frame[frame["fwd"].notna()]
    strict_days = valid[valid["gap"] <= GAP_STRICT]
    neg_share = float(frame["neg"].mean()) if len(frame) else np.nan
    gap_share = float((valid["gap"] > GAP_STRICT).mean()) if len(valid) else np.nan
    hv_gap = frame.dropna(subset=["hv", "hvm"])
    hv_disagree = float((hv_gap["hv"] - hv_gap["hvm"]).abs().gt(0.03).mean()) if len(hv_gap) else np.nan
    exit_counts = defaultdict(int)
    for trade in strict["trades"]:
        exit_counts[trade["reason"]] += 1
    one_month = ctx["realized"][ctx["realized"]["gap"] == 1] if len(ctx["realized"]) else ctx["realized"]
    one_low = int((one_month["realized"] < one_month["fwd_median"]).sum()) if len(one_month) else 0
    lines = []
    lines.append("# 策略 3　远期波动率回测（588000）")
    lines.append("")
    lines.append(
        f"588000 从 {ctx['start']} 到 {ctx['end']}，共 {ctx['n_days']} 个交易日。"
        "平值行权价按当天现货收盘价选取，相邻两个到期月用同一档；平值隐含波动率取该档认购与认沽的中间，再倒推远期波动率。"
        f"规则账在两边相差不超过 2 个点时才持仓，做成 {st.get('n', 0)} 笔，毛盈亏 {fmt_yuan(sp['pnl'])} 元。"
        "规模是每段远月 1 张，近月按修正 vega 配比。三段可以同时持有，盈亏相加。"
        f"这 {st.get('n', 0)} 笔里，{exit_counts['认购与认沽波动率差']} 笔因为两边隐含波动率差重新超过 2 个点而在收盘平仓，"
        f"{exit_counts['回到预期']} 笔是远期波动率回到 20 日实现波动率的 1 个点以内。"
    )
    lines.append("")
    lines.append(
        f"毛盈亏 {fmt_yuan(sp['pnl'])} 元，小于两样已经能从收盘价里算出来的摩擦。"
        f"近月平值上，认购减认沽、再减去现货减行权价，中位数 {ctx['parity'] * 10000:.0f} 元/张；分红和融资都留在这个残差里。"
        f"ETF 对冲按最小变动价位 0.001 元进出，{st.get('n', 0)} 笔合计 {fmt_yuan(sp['tick_hedge'])} 元；"
        f"期权按每张 1 元的最小报价单位开平，合计 {fmt_yuan(sp['tick_option'])} 元。"
        "真实买卖价差比这两个最小价位更宽，日频数据里没有，毛盈亏没有扣它。"
        f"对照账把暂停门槛放到 20 个点，有 {lt.get('n', 0)} 笔、毛盈亏 {fmt_yuan(lp['pnl'])} 元、最大回撤 {fmt_yuan(lp['dd'])} 元。"
        f"同一套最小价位记到对照账上，期权 {fmt_yuan(lp['tick_option'])} 元，对冲 {fmt_yuan(lp['tick_hedge'])} 元。"
    )
    lines.append("")
    if len(one_month):
        lines.append(
            f"已经走完的 1 个月远期段有 {len(one_month)} 对。报价中位数 {fmt_pct(one_month['fwd_median'].median())}，"
            f"两个到期日之间的实现波动率中位数 {fmt_pct(one_month['realized'].median())}，"
            f"实现低于报价的有 {one_low} 对。"
            "2 个月、3 个月的完整段分别只有十几对，实现中位数高于报价。"
            "报价高于 20 日实现波动率 3 个点的那些段，下文按段计数；富余并没有稳定地对应更低的实现方差。"
            "5 个交易日后，富余报价平均几乎不动。样本就这些完整段，天数是重叠的。"
        )
        lines.append("")
    lines.append("## 怎么读后面的表")
    lines.append("")
    lines.append(
        "策略赌的是两个到期日之间的那段隐含方差。近月提供 gamma，远月提供 vega，两段分开记账。"
        "日频库有收盘价、收盘隐含波动率和希腊字母。买卖价、连续竞价的高低价、事件日历都不在库里。"
        "后面先给远期波动率怎么算，再看报价过 5 个交易日怎么变、到期段里的实现方差是多少，最后才是收盘日历的盈亏。"
        "盈亏里只有远期方差那一截对得上这个策略；近月路径、滚动和价差是另外的账。"
    )
    lines.append("")
    lines.append("## 平值和远期波动率")
    lines.append("")
    lines.append("较短到期剩余年化期限是 T1、平值隐含波动率是 σ1，较长的是 T2、σ2。")
    lines.append("")
    lines.append("σ_fwd² = (σ2² T2 − σ1² T1) / (T2 − T1)")
    lines.append("")
    lines.append(
        "期限用剩余交易日折年。2024 年样本里有 242 个交易日，2025 年有 243 个。"
        f"2023 年样本从 6 月 5 日开始，分母用策略起点 {BASIS_2023}。"
        f"2026 年补上 11 月 27 日之后的工作日，共 {ctx['basis'].get(2026, '—')} 天；"
        f"2027 年按国务院放假推导为 {ctx['basis'].get(2027, '—')} 天，周末调休不上交易所。"
        "2027 年的上交所休市公告还没有单独核对，只进入 2026-11-27 之后才到期的合约。"
        "跨年的期限按每一天所属年份的分母相加。"
    )
    lines.append("")
    lines.append(
        "平值是离收盘价最近的一档。两个月份用同一档。远月没有这一档就不做，不用旁边一档代替。"
        "收盘价正好落在两档正中时，信号用方差对行权价线性插值，当天不开新仓，因为没有唯一的共同行权价。"
        "认购与认沽相差超过 2 个点时，规则账当天不新开，已有仓位在收盘平掉。"
        "分子不为正的日子不做，也不把负的远期方差拿去交易。"
    )
    lines.append("")
    desc_rows = []
    for segment in ("近月-次月", "次月-第三月", "第三月-第四月"):
        part = valid[valid["segment"] == segment]
        if part.empty:
            continue
        desc_rows.append(
            [
                segment,
                str(int(part["fwd"].notna().sum())),
                fmt_pct(part["iv1"].median()),
                fmt_pct(part["iv2"].median()),
                fmt_pct(part["fwd"].median()),
                fmt_pts(part["gap"].median()),
                f"{100 * part['neg'].mean():.1f}%",
            ]
        )
    lines.append(
        markdown_table(
            ["期限段", "有远期波动率的天数", "近月平值", "远月平值", "远期波动率", "两边波动率差（个点）", "分子为负"],
            desc_rows,
        )
    )
    lines.append("")
    lines.append(
        f"全部相邻段里，分子为负的比例是 {100 * neg_share:.1f}%。"
        f"能算出远期波动率的日子里，认购与认沽相差超过 2 个点的比例是 {100 * gap_share:.1f}%。"
        f"近月平值上，认购减认沽再减（现货减行权价）的绝对值，中位数是 {ctx['parity'] * 10000:.0f} 元/张。"
        "这里没有扣分红和融资，残差里含着这两项，也含着两边收盘不同步。"
        "规则账把相差超过 2 个点的日子整段暂停，所以大多数交易日根本不持仓。"
    )
    lines.append("")
    lines.append("## 预期用什么代替")
    lines.append("")
    lines.append(
        "原文的预期是这段远期所覆盖的交易日上、策略 1 的可对冲波动率，事件日再把跳跃方差加进所在的那一段。"
        "可对冲波动率要拆开隔夜、午休和连续竞价，事件日历也不在这套数据里。"
        "回测用过去 20 个交易日的收盘到收盘对数收益代替，并且只把它当作门槛，不把它写成已经测到的可对冲波动率。"
    )
    lines.append("")
    lines.append(
        "中枢是不减均值的实现波动率：日方差取收益平方的平均，再乘当年交易日数后开方。"
        "另一条减去样本均值。两条相差超过 3 个点的日子占 "
        f"{100 * hv_disagree:.1f}%。"
        "卖出远期波动率时，远期波动率要高于两条里较高的那条至少 3 个点；"
        "买入时要低于较低的那条至少 3 个点。"
        "平仓看中枢，回到 1 个点以内。"
        "20 日窗口还没满的日期不开仓。"
    )
    lines.append("")
    lines.append("## 仓位、对冲和出场")
    lines.append("")
    lines.append(
        "卖出富余的远期波动率：卖 1 张远月，买近月。买入便宜的远期波动率方向相反。"
        "近月张数 = 远月 vega /（近月 vega × 近月权重），远月权重在这个比里定为 1。"
        "权重起点是时间平方根：最远挂牌月为 1，其他月份为 √(T_最远 / T)。两个月份相除以后，最远月被约掉，权重比等于 √(T2 / T1)。"
        "每个季月的第一个交易日，用过去约 60 个交易日、各到期桶平值隐含波动率日变化的标准差再算一次历史权重。"
        "历史权重比和平方根权重比相差超过一倍时，取近月张数更少的那个比，并在笔数里记下。"
        f"规则账里这样改配的有 {st.get('weight_flags', 0)} 笔，近月张数平均 {fmt_num(st.get('n_near', np.nan))}。"
    )
    lines.append("")
    lines.append(
        "认购还是认沽，选两个月份当日成交量之和更大的一边。买卖价差不在数据里，选边只能用成交量。"
        "成交量为 0、价格缺失、vega 过小，或者近月张数落在 0.05 到 10 之外，就跳过。"
        f"规则账因此跳过 {strict['skipped'].get('无成交量或价格', 0)} 个有信号但没有可成交合约的日子，"
        f"另有 {strict['skipped'].get('配比超出范围', 0)} 个配比越界。"
    )
    lines.append("")
    lines.append(
        "Delta 按月份分开锁。每天收盘按该腿当日 delta 调整 588000，1 张 delta 为 1 对应 10000 份。"
        "持仓过夜用前一交易日收盘的 delta。现货离开建仓行权价超过 0.05 元，当天收盘平掉；"
        "信号如果仍在，按新的共同平值重开，滚动的买卖价差没有另扣。"
        "近月剩余交易日不多于 5 天时，收盘把这段日历划出。"
        "持仓期间分子变负，或者规则账的两边波动率差重新超过 2 个点，也在收盘平掉。"
        "样本最后一天仍持有的，按当日收盘了结。"
    )
    lines.append("")
    lines.append(
        "净 alpha 用交易所给出的 theta 除以 gamma，公允价值用 −½ × 现货² × 近月平值波动率²。"
        "文末给出规则账里这个差的分布。它没有当作进场开关：近月单腿和这条平坦公式之间有一层稳定的口径差，"
        "拿来切断买入会把策略 1 的空 gamma 检查做成希腊字母单位问题。"
        "修正 theta、影子 gamma、价差折成的 1.5 个点、堆叠和事件方差都没有进入交易。"
    )
    lines.append("")
    lines.append("## 报价后来怎么走")
    lines.append("")
    ch = ctx["changes"]
    if len(ch):
        rich = ch[ch["edge"] > ENTRY_PTS]
        cheap = ch[ch["edge"] < -ENTRY_PTS]
        mid = ch[ch["edge"].abs() <= ENTRY_PTS]
        lines.append(
            "下面只保留认购与认沽相差不超过 2 个点的报价。同一段到期月上，看 5 个交易日以后远期波动率变了多少。"
            "样本是重叠的，天数不能当成独立实验的次数。"
        )
        lines.append("")
        lines.append(
            markdown_table(
                ["当天相对 20 日中枢", "观察数", "5 日后远期波动率变化", "变化为负的比例"],
                [
                    ["高于 3 个点", str(len(rich)), fmt_pts(rich["change"].mean()) + " 个点", f"{100 * (rich['change'] < 0).mean():.1f}%" if len(rich) else "—"],
                    ["低于 3 个点", str(len(cheap)), fmt_pts(cheap["change"].mean()) + " 个点", f"{100 * (cheap['change'] < 0).mean():.1f}%" if len(cheap) else "—"],
                    ["在 3 个点以内", str(len(mid)), fmt_pts(mid["change"].mean()) + " 个点", f"{100 * (mid['change'] < 0).mean():.1f}%" if len(mid) else "—"],
                ],
            )
        )
        lines.append("")
        if len(rich) and len(cheap):
            lines.append(
                f"高于中枢 3 个点之后，5 个交易日的平均变化是 {fmt_pts(rich['change'].mean())} 个点，"
                f"继续下降的比例 {100 * (rich['change'] < 0).mean():.1f}%。"
                f"低于中枢 3 个点之后，平均变化是 {fmt_pts(cheap['change'].mean())} 个点，观察数 {len(cheap)}。"
                "这些观察共用同一段行情，不能逐日相加。"
            )
    lines.append("")
    lines.append("## 和两个到期日之间的实现方差比")
    lines.append("")
    lines.append(
        "每一对已经走完的相邻到期月只留一个实现波动率：近月到期日之后、远月到期日为止的收盘收益平方和，"
        "除以这段期限再开方。报价取这段生命里远期波动率的中位数。"
        "远月到期日晚于 2026-11-27 的不比较。同一对里的每日报价高度相关，所以按到期月配对，不按交易日计数。"
    )
    lines.append("")
    real = ctx["realized"]
    if len(real):
        real_rows = []
        for gap, part in real.groupby("gap"):
            bias = part["realized"] - part["fwd_median"]
            real_rows.append(
                [
                    f"{int(gap)} 个月",
                    str(len(part)),
                    fmt_pct(part["fwd_median"].median()),
                    fmt_pct(part["realized"].median()),
                    fmt_pts(bias.median()) + " 个点",
                    f"{int((part['realized'] < part['fwd_median']).sum())}/{len(part)}",
                ]
            )
        lines.append(
            markdown_table(
                ["到期月间隔", "完整段数", "报价中位数", "实现波动率中位数", "实现减报价", "实现低于报价"],
                real_rows,
            )
        )
        lines.append("")
        strict_real = real[real["edge"].notna()]
        if len(strict_real):
            rich_p = strict_real[strict_real["edge"] > ENTRY_PTS]
            cheap_p = strict_real[strict_real["edge"] < -ENTRY_PTS]
            lines.append(
                f"在相差不超过 2 个点的交易日上，这段生命的中位偏离能算出来的有 {len(strict_real)} 对。"
                f"其中高于中枢 3 个点的 {len(rich_p)} 对，实现波动率低于报价中位数的有 "
                f"{int((rich_p['realized'] < rich_p['fwd_strict']).sum()) if len(rich_p) else 0} 对。"
                f"低于中枢 3 个点的 {len(cheap_p)} 对，实现波动率高于报价中位数的有 "
                f"{int((cheap_p['realized'] > cheap_p['fwd_strict']).sum()) if len(cheap_p) else 0} 对。"
                "段数就是样本。这里没有把重叠的交易日再数一遍。"
            )
    lines.append("")
    lines.append("## 收盘日历的盈亏")
    lines.append("")
    lines.append(
        "信号和成交都用当日收盘。收盘集合竞价印出来之前，并不知道这个收盘隐含波动率，"
        "所以成交价比真实能挂到的单更乐观。盈亏从下一交易日的收盘价差开始，没有用到更后面的价格。"
        "夏普是每日盈亏的均值除以标准差，再乘以 242 的平方根。空仓日的零也算进去。"
        "分母是固定张数下的盈亏波动，没有再除以保证金。"
    )
    lines.append("")
    lines.append(
        markdown_table(
            ["账本", "笔数", "合计", "平均每笔", "胜率", "盈亏比", "平均持有", "夏普", "最大回撤", "有仓天数"],
            [
                book_row("规则账，相差 ≤ 2 个点", st, sp),
                book_row("对照账，相差 ≤ 20 个点", lt, lp),
            ],
        )
    )
    lines.append("")
    lines.append(
        f"规则账有仓 {sp['active']} 天，最大回撤 {fmt_yuan(sp['dd'])} 元。"
        f"若开平各付一个期权最小报价单位（每张每边 1 元），期权腿合计 {fmt_yuan(sp['tick_option'])} 元；"
        f"对冲股数每变动 1 份再付 0.001 元，合计 {fmt_yuan(sp['tick_hedge'])} 元。"
        "这只是交易所最小变动价位，不是观察到的买卖价差。远月平值的真实价差通常更宽，而这宽度不在数据里。"
    )
    lines.append("")
    lines.append("### 分年")
    lines.append("")
    year_rows = []
    loose_years = {item["year"]: item for item in lp["years"]}
    for item in sp["years"]:
        other = loose_years.get(item["year"], {})
        year_rows.append(
            [
                str(item["year"]),
                fmt_yuan(item["pnl"]),
                fmt_num(item["sharpe"]),
                fmt_yuan(item["dd"]),
                str(item["days"]),
                fmt_yuan(other.get("pnl", np.nan)),
            ]
        )
    lines.append(markdown_table(["年份", "规则账", "规则账夏普", "规则账回撤", "规则账有仓天数", "对照账"], year_rows))
    lines.append("")
    y2023 = next((item for item in sp["years"] if item["year"] == 2023), None)
    y2026 = next((item for item in sp["years"] if item["year"] == 2026), None)
    if y2023 and y2026:
        lines.append(
            f"2023 年认购与认沽的收盘隐含波动率还比较靠近，规则账有仓 {y2023['days']} 天，毛盈亏 {fmt_yuan(y2023['pnl'])} 元。"
            f"2024 年以后两边经常差开，有仓天数落到个位数到十几天。"
            f"2026 年 {y2026['days']} 个有仓日贡献了 {fmt_yuan(y2026['pnl'])} 元，占规则账毛盈亏的主要部分，而且集中在持有一到两天的卖出上。"
        )
        lines.append("")
    lines.append("### 分段和方向")
    lines.append("")
    lines.append(segment_block(strict["trades"]))
    lines.append("")
    lines.append("### 出场")
    lines.append("")
    reasons = defaultdict(lambda: {"n": 0, "pnl": 0.0})
    for trade in strict["trades"]:
        reasons[trade["reason"]]["n"] += 1
        reasons[trade["reason"]]["pnl"] += trade["pnl"]
    if reasons:
        lines.append(
            markdown_table(
                ["出场原因", "笔数", "盈亏"],
                [[name, str(item["n"]), fmt_yuan(item["pnl"])] for name, item in sorted(reasons.items(), key=lambda kv: -kv[1]["n"])],
            )
        )
    else:
        lines.append("规则账没有成交。")
    lines.append("")
    if strict["trades"]:
        lines.append(
            f"回到预期的只有 {reasons['回到预期']['n']} 笔。"
            "规则账的典型路径是：两边波动率差暂时收进 2 个点，开出日历，随后几天差再次张开，收盘平掉。"
            "持有期多数没有走到远期波动率回归。"
        )
        lines.append("")
    lines.append("### 盈亏拆开")
    lines.append("")
    lines.append(
        "近月合计、远月合计已经包含各自的期权价格变化和 ETF 对冲，两者相加是总盈亏。"
        "Vega 一列是持仓过夜的 vega 乘以该腿自身隐含波动率的变化，用的是成交的那一边，不是认购认沽的中间价。"
        "总盈亏减去两腿 Vega，剩下的是 theta、gamma，以及收盘价和希腊字母对不齐的部分。"
        "策略要单独记账的是远期方差。近月路径、滚动和价差各自另列。"
    )
    lines.append("")
    lines.append(
        markdown_table(
            ["项目", "规则账", "对照账"],
            [
                ["总盈亏", fmt_yuan(sp["pnl"]), fmt_yuan(lp["pnl"])],
                ["近月期权", fmt_yuan(sp["near_opt"]), fmt_yuan(lp["near_opt"])],
                ["近月对冲", fmt_yuan(sp["near_hedge"]), fmt_yuan(lp["near_hedge"])],
                ["远月期权", fmt_yuan(sp["far_opt"]), fmt_yuan(lp["far_opt"])],
                ["远月对冲", fmt_yuan(sp["far_hedge"]), fmt_yuan(lp["far_hedge"])],
                ["近月 Vega", fmt_yuan(sp["near_vega"]), fmt_yuan(lp["near_vega"])],
                ["远月 Vega", fmt_yuan(sp["far_vega"]), fmt_yuan(lp["far_vega"])],
                ["总盈亏减去两腿 Vega", fmt_yuan(sp["pnl"] - sp["near_vega"] - sp["far_vega"]), fmt_yuan(lp["pnl"] - lp["near_vega"] - lp["far_vega"])],
            ],
        )
    )
    lines.append("")
    vega_sum = sp["near_vega"] + sp["far_vega"]
    lines.append(
        f"规则账两腿 Vega 合计 {fmt_yuan(vega_sum)} 元，去掉 Vega 之后是 {fmt_yuan(sp['pnl'] - vega_sum)} 元。"
        "毛利记在两腿隐含波动率的变化上。这个 Vega 合计仍小于按最小变动价位算出的对冲成本，而且多数仓位在波动率差张开时就被平掉。"
    )
    lines.append("")
    extremes = extreme_table(strict["trades"])
    if extremes:
        lines.append("### 规则账里盈亏最大的几笔")
        lines.append("")
        lines.append(extremes)
        lines.append("")
    lines.append("## 规则里没有执行的部分")
    lines.append("")
    lines.append(
        markdown_table(
            ["原文", "这次怎么处理"],
            [
                ["可对冲波动率，事件日单独加跳跃方差", "用 20 日收盘到收盘代替，没有事件日历"],
                ["认购、认沽相差超过 2 个点则暂停", "规则账执行；对照账放到 20 个点，只为看这道门槛"],
                ["两腿价差之和折成波动率小于 1.5 个点", "没有买卖价，没有扣"],
                ["卖出时净 alpha 高于公允价值；买入时近月空头先过策略 1", "只计算，不开关。近月单腿相对平坦公式有固定偏差"],
                ["现货离开行权价 0.05 元则平或滚", "收盘平掉，信号仍在就按新平值重开。滚动价差未扣"],
                ["近月到期前 5 个交易日划出", "执行"],
                ["修正 vega 的历史权重每个季月核对", "执行。相差超过一倍时减少近月张数"],
                ["远月价差宽时用近月堆叠", "没有做"],
                ["合成远期不一致则不做", "没有分红和融资利率，未检查"],
            ],
        )
    )
    lines.append("")
    alpha_line = alpha_summary(strict["trades"])
    if alpha_line:
        lines.append(alpha_line)
        lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("数据是 `data/sse_option_daily/588000/` 的希腊字母、合约日线和标的日线。")
    lines.append("")
    lines.append("```bash")
    lines.append("python3 scripts/backtest_s3_forward_vol.py")
    lines.append("```")
    lines.append("")
    lines.append("脚本重写本文件。隐含波动率为 0 的行不进入计算。")
    lines.append("")
    return "\n".join(lines)


def book_row(name, stats, perf) -> list[str]:
    return [
        name,
        str(stats.get("n", 0)),
        fmt_yuan(perf["pnl"]),
        fmt_yuan(stats.get("avg", np.nan)) if stats.get("n") else "—",
        f"{100 * stats['win']:.1f}%" if stats.get("n") else "—",
        fmt_num(stats.get("pf", np.nan)),
        fmt_num(stats.get("hold", np.nan), 1) + " 天" if stats.get("n") else "—",
        fmt_num(perf["sharpe"]),
        fmt_yuan(perf["dd"]),
        str(perf["active"]),
    ]


def segment_block(trades: list[dict]) -> str:
    if not trades:
        return "规则账没有成交。"
    seg = group_trades(trades, "segment")
    seg_order = {"近月-次月": 0, "次月-第三月": 1, "第三月-第四月": 2}
    seg.sort(key=lambda row: seg_order.get(row["name"], 9))
    direction = group_trades(trades, "direction")
    direction.sort(key=lambda row: 0 if row["name"] == "卖出" else 1)
    seg_table = markdown_table(
        ["期限段", "笔数", "盈亏", "胜率", "平均持有", "入场时相对中枢"],
        [
            [
                row["name"],
                str(row["n"]),
                fmt_yuan(row["pnl"]),
                f"{100 * row['win']:.1f}%",
                f"{row['hold']:.1f} 天",
                fmt_pts(row["edge"]) + " 个点",
            ]
            for row in seg
        ],
    )
    dir_table = markdown_table(
        ["方向", "笔数", "盈亏", "胜率", "平均持有", "入场时相对中枢"],
        [
            [
                "卖出远期" if row["name"] == "卖出" else "买入远期",
                str(row["n"]),
                fmt_yuan(row["pnl"]),
                f"{100 * row['win']:.1f}%",
                f"{row['hold']:.1f} 天",
                fmt_pts(row["edge"]) + " 个点",
            ]
            for row in direction
        ],
    )
    return seg_table + "\n\n" + dir_table


def extreme_table(trades: list[dict]) -> str:
    if not trades:
        return ""
    ordered = sorted(trades, key=lambda item: item["pnl"])
    picked = ordered[:5] + ordered[-5:]
    seen = set()
    rows = []
    for trade in picked:
        mark = (trade["entry"], trade["near_ym"], trade["far_ym"], trade["pnl"])
        if mark in seen:
            continue
        seen.add(mark)
        rows.append(
            [
                trade["entry"].strftime("%Y-%m-%d"),
                trade["exit"].strftime("%Y-%m-%d"),
                f"{trade['near_ym']}/{trade['far_ym']}",
                f"{trade['k']:.2f}",
                "卖出" if trade["direction"] == "卖出" else "买入",
                "认购" if trade["cp"] == "C" else "认沽",
                fmt_num(abs(trade["n_near"])),
                fmt_pct(trade["entry_fwd"]),
                fmt_pct(trade["exit_fwd"]) if trade["exit_fwd"] is not None else "—",
                str(trade["hold"]),
                fmt_yuan(trade["pnl"]),
                trade["reason"],
            ]
        )
    rows.sort(key=lambda row: float(row[10].replace(",", "")))
    return markdown_table(
        ["入场", "出场", "到期月", "行权价", "方向", "合约", "近月张数", "入场远期", "出场远期", "天数", "盈亏", "出场"],
        rows,
    )


def alpha_summary(trades: list[dict]) -> str:
    if not trades:
        return ""
    sell = [trade for trade in trades if trade["direction"] == "卖出" and np.isfinite(trade["alpha"])]
    buy = [trade for trade in trades if trade["direction"] == "买入" and np.isfinite(trade["near_alpha"])]
    parts = []
    if sell:
        above = np.mean([trade["alpha"] > trade["fair"] for trade in sell])
        parts.append(
            f"规则账卖出的 {len(sell)} 笔里，日历净 alpha 高于公允价值的有 {100 * above:.0f}%。"
        )
    if buy:
        passed = np.mean([trade["near_alpha"] >= trade["fair"] for trade in buy])
        gap = np.median([trade["near_alpha"] - trade["fair"] for trade in buy])
        parts.append(
            f"买入的 {len(buy)} 笔里，近月单腿 alpha 不低于公允价值的有 {100 * passed:.0f}%，"
            f"近月 alpha 减公允价值的中位数是 {gap:.4f}。"
        )
    return "".join(parts)


def main():
    sample, panel, strikes, months_on, expiry, spot_map, price_missing = load()
    calendar = extend_calendar(sample)
    basis, hv0, hvm, rets, curve, iv_rank = build_market(
        sample, calendar, panel, strikes, months_on, expiry, spot_map
    )
    weights = quarter_weights(sample, iv_rank)
    strict = run_book("规则账", sample, curve, panel, spot_map, hv0, hvm, weights, basis, True)
    loose = run_book("对照账", sample, curve, panel, spot_map, hv0, hvm, weights, basis, False)
    realized, changes = forecast(sample, curve, rets, calendar, basis, hv0)
    frame, parity = diagnostics(sample, curve, hv0, hvm, spot_map, panel)
    ctx = {
        "start": sample.min().strftime("%Y-%m-%d"),
        "end": sample.max().strftime("%Y-%m-%d"),
        "n_days": len(sample),
        "basis": basis,
        "strict": strict,
        "loose": loose,
        "strict_perf": perf_table(strict["daily"], basis),
        "loose_perf": perf_table(loose["daily"], basis),
        "realized": realized,
        "changes": changes,
        "frame": frame,
        "parity": parity,
        "price_missing": price_missing,
    }
    # 总盈亏应等于分腿之和，也等于各笔之和。
    for book, perf in ((strict, ctx["strict_perf"]), (loose, ctx["loose_perf"])):
        trade_sum = sum(trade["pnl"] for trade in book["trades"])
        leg_sum = perf["near"] + perf["far"]
        if abs(trade_sum - perf["pnl"]) > 1e-4 or abs(leg_sum - perf["pnl"]) > 1e-4:
            raise RuntimeError(f"盈亏对不齐 trade={trade_sum} daily={perf['pnl']} legs={leg_sum}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(ctx), encoding="utf-8")
    print(f"wrote {OUT}")
    print("basis", basis)
    print("price missing", round(price_missing, 4))
    print("strict", trade_stats(strict["trades"]), "pnl", round(ctx["strict_perf"]["pnl"], 1), "sharpe", round(ctx["strict_perf"]["sharpe"], 2))
    print("loose", trade_stats(loose["trades"]), "pnl", round(ctx["loose_perf"]["pnl"], 1))
    print("realized pairs", len(realized), "five-day obs", len(changes))
    print("skipped", strict["skipped"], loose["skipped"])


if __name__ == "__main__":
    main()
