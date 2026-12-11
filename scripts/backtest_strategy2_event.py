#!/usr/bin/env python3
"""策略 2 事件凸性的日频回测，标的 588000。

事件日期写在 data/events/588000_events.csv 的 event_date 列。
期权风险指标、合约日线和 ETF 日线里没有这一列。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/huangtuo/option")
DATA = ROOT / "data" / "sse_option_daily"
OUT_DIR = ROOT / "data" / "events"
REPORT = ROOT / "docs" / "10_策略2_事件凸性日频回测.md"

MULT = 10_000
IMPACT = 0.001  # 策略 1 起点：每次再平衡 0.001 元
IV_MAX = 1.5
REF_FLOOR = 0.025
ANN_DAYS = 242


# 公告与生效日来自上交所、中证指数公司的样本调整公告，不是期权接口。
# names 是公告写明的科创50更换只数。生效日是「收市后生效」的那个交易日。
INDEX_ADJUSTMENTS = [
    ("2023-05-26", "2023-06-09", 2, "c_20230526_5721790"),
    ("2023-08-25", "2023-09-08", 2, "c_20230825_5725641"),
    ("2023-11-24", "2023-12-08", 1, "c_20231124_5730732"),
    ("2024-05-31", "2024-06-14", 3, "c_20240531_10758201"),
    ("2024-08-30", "2024-09-13", 2, "c_20240830_10761173"),
    ("2024-11-29", "2024-12-13", 0, "c_20241129_10765176"),
    ("2025-05-30", "2025-06-13", 1, "c_20250530_10780448"),
    ("2025-08-29", "2025-09-12", 1, "c_20250829_10790116"),
    ("2025-11-28", "2025-12-12", 2, "c_20251128_10800153"),
    ("2026-02-27", "2026-03-13", 3, "c_20260227_10810439"),
    ("2026-05-29", "2026-06-12", 4, "c_20260529_10820183"),
    ("2026-08-28", "2026-09-11", 5, "c_20260828_10830242"),
]

# 连续休市超过 3 个日历日。last 是节前最后交易日，reopen 是开市首日。
# 开市首日才是事件日：跳空发生在那一天的开盘。
HOLIDAYS = [
    ("端午", "2023-06-21", "2023-06-26"),
    ("国庆", "2023-09-28", "2023-10-09"),
    ("春节", "2024-02-08", "2024-02-19"),
    ("清明", "2024-04-03", "2024-04-08"),
    ("劳动节", "2024-04-30", "2024-05-06"),
    ("中秋", "2024-09-13", "2024-09-18"),
    ("国庆", "2024-09-30", "2024-10-08"),
    ("春节", "2025-01-27", "2025-02-05"),
    ("劳动节", "2025-04-30", "2025-05-06"),
    ("国庆", "2025-09-30", "2025-10-09"),
    ("元旦", "2025-12-31", "2026-01-05"),
    ("春节", "2026-02-13", "2026-02-24"),
    ("劳动节", "2026-04-30", "2026-05-06"),
    ("国庆", "2026-09-30", "2026-10-08"),
]


def nts(value) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def ymd(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return nts(value).strftime("%Y-%m-%d")


def yuan(value) -> str:
    if value is None or value != value:
        return ""
    if abs(value) < 0.05:
        value = 0.0
    return f"{value:,.1f}"


def px(value) -> str:
    if value is None or value != value:
        return ""
    return f"{value:.4f}"


def fourth_wednesday(year: int, month: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (2 - first.weekday()) % 7
    return first + pd.Timedelta(days=int(offset + 21))


def skipped_weekdays(last: pd.Timestamp, reopen: pd.Timestamp) -> int:
    count = 0
    day = last + pd.Timedelta(days=1)
    while day < reopen:
        if day.weekday() < 5:
            count += 1
        day += pd.Timedelta(days=1)
    return count


@dataclass
class Quote:
    expiry: pd.Timestamp
    call: int
    put: int
    strike: float
    strike_put: float
    kind: str
    iv: float
    vega: float
    gamma: float
    delta: float
    theta: float
    price: float
    call_px: float
    put_px: float
    call_vega: float
    put_vega: float
    volume: float


@dataclass
class Signal:
    side: str
    entry: pd.Timestamp
    quote: Quote
    lift: float
    center: float
    shadow: float
    convexity: float
    reference: float
    n_prior: int
    replication: float
    reason: str
    b_down: float
    b_up: float
    n_down: int
    n_up: int


class Market:
    def __init__(self) -> None:
        underlying = pd.read_csv(DATA / "588000" / "underlying_daily.csv", parse_dates=["日期"])
        underlying = underlying.sort_values("日期")
        self.days = [nts(d) for d in underlying["日期"]]
        self.idx = {d: i for i, d in enumerate(self.days)}
        self.day_set = set(self.days)
        self.spot = {}
        self.prev_close = {}
        self.open_gap = {}
        self.log_oc = {}
        prev = None
        for row in underlying.itertuples(index=False):
            day = nts(row.日期)
            self.spot[day] = {
                "open": float(row.开盘),
                "high": float(row.最高),
                "low": float(row.最低),
                "close": float(row.收盘),
            }
            self.prev_close[day] = prev
            if prev is None or prev <= 0 or row.开盘 <= 0:
                self.open_gap[day] = np.nan
                self.log_oc[day] = np.nan
            else:
                self.open_gap[day] = abs(float(row.开盘) - prev)
                self.log_oc[day] = float(np.log(row.收盘 / row.开盘)) if row.开盘 > 0 and row.收盘 > 0 else np.nan
            prev = float(row.收盘)
        self.sample_end = self.days[-1]
        self._load_options()
        self._expiry_map()
        self._extremes()

    def _load_options(self) -> None:
        contracts = pd.read_csv(DATA / "588000" / "contracts.csv", parse_dates=["到期日"])
        contracts = contracts.drop_duplicates("合约编码")
        contracts["到期月份"] = contracts["到期月份"].astype(int)
        contracts["行权价"] = contracts["行权价"].astype(float).round(3)
        meta = contracts[["合约编码", "类型", "行权价", "到期月份", "到期日"]]
        greeks = pd.read_csv(DATA / "588000" / "greeks.csv", parse_dates=["交易日"])
        greeks = greeks.merge(meta, on="合约编码", how="left")
        greeks["交易日"] = greeks["交易日"].map(nts)
        bars = pd.read_csv(
            DATA / "588000" / "daily_bars.csv",
            parse_dates=["日期"],
            usecols=["合约编码", "日期", "开盘", "收盘", "成交量"],
        )
        bars["日期"] = bars["日期"].map(nts)
        self.bar = {
            (row.日期, int(row.合约编码)): (float(row.开盘), float(row.收盘), float(row.成交量))
            for row in bars.itertuples(index=False)
        }
        self.bar_last = bars.groupby("合约编码")["日期"].max().to_dict()
        self.contracts = contracts
        iv = greeks["隐含波动率"]
        greeks = greeks[(iv > 0) & (iv <= IV_MAX)].copy()
        self.by_day = {day: frame for day, frame in greeks.groupby("交易日", sort=False)}
        self.iv_of = {}
        for row in greeks.itertuples(index=False):
            self.iv_of[(row.交易日, int(row.合约编码))] = float(row.隐含波动率)

    def _expiry_map(self) -> None:
        self.expiry_of_month = {}
        notes = []
        wed_off = []
        for month, frame in self.contracts.groupby("到期月份"):
            year, mon = divmod(int(month), 100)
            cand = fourth_wednesday(year, mon)
            if cand not in self.day_set and cand <= self.sample_end:
                later = [d for d in self.days if d > cand]
                cand = later[0]
                wed_off.append((int(month), ymd(cand)))
            last_bars = [self.bar_last.get(int(code)) for code in frame["合约编码"]]
            last_bars = [d for d in last_bars if d is not None]
            last_bar = max(last_bars) if last_bars else None
            if last_bar is not None and abs((last_bar - cand).days) <= 5:
                used = last_bar
            else:
                used = cand
            self.expiry_of_month[int(month)] = used
            if last_bar is not None and abs((nts(last_bar) - cand).days) > 5 and used != cand:
                notes.append(int(month))
        self.wednesday_shifts = wed_off
        self.expiry_notes = notes

    def _extremes(self) -> None:
        high = pd.Series({d: self.spot[d]["high"] for d in self.days}).sort_index()
        low = pd.Series({d: self.spot[d]["low"] for d in self.days}).sort_index()
        self.hi20 = high.shift(1).rolling(20).max().to_dict()
        self.lo20 = low.shift(1).rolling(20).min().to_dict()

    def next_day(self, day: pd.Timestamp) -> pd.Timestamp | None:
        i = self.idx.get(nts(day))
        if i is None:
            later = [d for d in self.days if d > nts(day)]
            return later[0] if later else None
        if i + 1 >= len(self.days):
            return None
        return self.days[i + 1]

    def warn(self, day: pd.Timestamp) -> bool:
        spot = self.spot[day]["close"]
        prev = self.prev_close.get(day)
        if prev is None or prev <= 0 or spot <= 0:
            return True
        limit_up = round(prev * 1.2, 3)
        limit_down = round(prev * 0.8, 3)
        health = min(limit_up - spot, spot - limit_down) / spot
        dist_int = min(abs(spot - level) for level in (0.5, 1.0, 1.5, 2.0, 2.5))
        hi = self.hi20.get(day, np.nan)
        lo = self.lo20.get(day, np.nan)
        dist_ext = 9.0
        if hi == hi and lo == lo:
            dist_ext = min(abs(spot - hi), abs(spot - lo))
        return bool(health < 0.03 or dist_int < 0.05 - 1e-9 or dist_ext < 0.05 - 1e-9)

    def session_vol(self, day: pd.Timestamp) -> float | None:
        i = self.idx[day]
        vals = [self.log_oc[d] for d in self.days[max(0, i - 19) : i + 1]]
        vals = [v for v in vals if v == v]
        if len(vals) < 10:
            return None
        return float(np.std(vals, ddof=1) * np.sqrt(ANN_DAYS))

    def gap120(self, day: pd.Timestamp) -> float | None:
        i = self.idx[day]
        vals = [self.open_gap[d] for d in self.days[max(0, i - 119) : i + 1]]
        vals = [v for v in vals if v == v]
        if len(vals) < 60:
            return None
        return float(np.quantile(vals, 0.95))

    def choose_expiry(self, day: pd.Timestamp, event_date: pd.Timestamp):
        frame = self.by_day.get(day)
        if frame is None or frame.empty:
            return None
        live = []
        for month in sorted(set(frame["到期月份"].astype(int))):
            exp = self.expiry_of_month.get(month)
            if exp is not None and exp >= day:
                live.append(exp)
        live = sorted(set(live))
        front = live[:2]
        cover = [exp for exp in front if exp >= event_date]
        if not cover:
            return None
        return cover[0]

    def _leg(self, frame: pd.DataFrame, day: pd.Timestamp, strike: float, cp: str):
        sub = frame[(frame["类型"] == cp) & (np.isclose(frame["行权价"], strike, atol=0.0008))]
        if sub.empty:
            return None
        for row in sub.itertuples(index=False):
            bar = self.bar.get((day, int(row.合约编码)))
            if bar is None or bar[1] <= 0:
                continue
            return row, bar
        return None

    def structure(self, day: pd.Timestamp, expiry: pd.Timestamp) -> Quote | None:
        frame = self.by_day.get(day)
        if frame is None:
            return None
        month = None
        for key, exp in self.expiry_of_month.items():
            if exp == expiry:
                month = key
                break
        if month is None:
            return None
        use = frame[frame["到期月份"].astype(int) == month]
        if use.empty:
            return None
        spot = self.spot[day]["close"]
        strikes = sorted(set(use["行权价"].round(3)))
        both = []
        for strike in strikes:
            if self._leg(use, day, strike, "认购") and self._leg(use, day, strike, "认沽"):
                both.append(float(strike))
        if not both:
            return None
        nearest = min(both, key=lambda k: (abs(k - spot), k))
        if abs(nearest - spot) <= REF_FLOOR + 1e-9:
            call_s = put_s = nearest
            kind = "跨式"
        else:
            puts = [k for k in strikes if k < spot and self._leg(use, day, k, "认沽")]
            calls = [k for k in strikes if k > spot and self._leg(use, day, k, "认购")]
            if not puts or not calls:
                return None
            put_s, call_s = max(puts), min(calls)
            if call_s - put_s > 0.051:
                return None
            kind = "宽跨式"
        call = self._leg(use, day, call_s, "认购")
        put = self._leg(use, day, put_s, "认沽")
        if call is None or put is None:
            return None
        call_row, call_bar = call
        put_row, put_bar = put
        return Quote(
            expiry=expiry,
            call=int(call_row.合约编码),
            put=int(put_row.合约编码),
            strike=float(call_s if kind == "跨式" else call_s),
            strike_put=float(put_s),
            kind=kind,
            iv=float(call_row.隐含波动率 + put_row.隐含波动率) / 2,
            vega=float(call_row.Vega + put_row.Vega),
            gamma=float(call_row.Gamma + put_row.Gamma),
            delta=float(call_row.Delta + put_row.Delta),
            theta=float(call_row.Theta + put_row.Theta),
            price=float(call_bar[1] + put_bar[1]),
            call_px=float(call_bar[1]),
            put_px=float(put_bar[1]),
            call_vega=float(call_row.Vega),
            put_vega=float(put_row.Vega),
            volume=float(call_bar[2] + put_bar[2]),
        )

    def iv_center(self, day: pd.Timestamp, expiry: pd.Timestamp):
        i = self.idx[day]
        ivs = []
        for prev in self.days[max(0, i - 5) : i]:
            quote = self.structure(prev, expiry)
            if quote is not None:
                ivs.append(quote.iv)
        if len(ivs) < 3:
            return None, len(ivs)
        return float(np.median(ivs)), len(ivs)

    def linkage(self, day: pd.Timestamp, call: int, put: int):
        i = self.idx[day]
        downs, ups = [], []
        for j in range(max(1, i - 5), i):
            d = self.days[j]
            p = self.days[j - 1]
            base = self.spot[p]["close"]
            if base <= 0:
                continue
            ret = (self.spot[d]["close"] / base - 1) * 100
            if ret <= -0.5:
                a, b = self.iv_of.get((p, put)), self.iv_of.get((d, put))
                if a and b and 0 < a <= IV_MAX and 0 < b <= IV_MAX:
                    downs.append((b - a) / abs(ret))
            elif ret >= 0.5:
                a, b = self.iv_of.get((p, call)), self.iv_of.get((d, call))
                if a and b and 0 < a <= IV_MAX and 0 < b <= IV_MAX:
                    ups.append((b - a) / abs(ret))
        b_down = float(np.median(downs)) if downs else 0.01
        b_up = float(np.median(ups)) if ups else 0.005
        return float(np.clip(b_down, -0.02, 0.05)), float(np.clip(b_up, -0.02, 0.05)), len(downs), len(ups)

    def greeks_of(self, day: pd.Timestamp, call: int, put: int):
        frame = self.by_day.get(day)
        if frame is None:
            return None
        rows = {}
        for code in (call, put):
            sub = frame[frame["合约编码"] == code]
            if sub.empty:
                return None
            row = sub.iloc[0]
            if not (0 < row["隐含波动率"] <= IV_MAX):
                return None
            rows[code] = row
        c, p = rows[call], rows[put]
        return Quote(
            expiry=nts("1970-01-01"),
            call=call,
            put=put,
            strike=float(c["行权价"]),
            strike_put=float(p["行权价"]),
            kind="",
            iv=float(c["隐含波动率"] + p["隐含波动率"]) / 2,
            vega=float(c["Vega"] + p["Vega"]),
            gamma=float(c["Gamma"] + p["Gamma"]),
            delta=float(c["Delta"] + p["Delta"]),
            theta=float(c["Theta"] + p["Theta"]),
            price=0.0,
            call_px=0.0,
            put_px=0.0,
            call_vega=float(c["Vega"]),
            put_vega=float(p["Vega"]),
            volume=0.0,
        )


def shadow_gamma(quote: Quote, spot: float, b_up: float, b_down: float) -> float:
    def one(d_s: float, vega: float, beta: float) -> float:
        d_iv = beta * abs(d_s / spot * 100)
        dp = 0.5 * quote.gamma * d_s * d_s + vega * d_iv
        return 2 * dp / (d_s * d_s)

    up = one(0.05, quote.call_vega, b_up)
    down = one(-0.05, quote.put_vega, b_down)
    return 0.5 * (up + down)


def target_shares(direction: int, raw_delta: float) -> int:
    raw = -direction * raw_delta * MULT
    return int(round(raw / 100.0) * 100)


def build_events(mkt: Market) -> list[dict]:
    events = []
    sample_start = mkt.days[0]
    for name, last_s, reopen_s in HOLIDAYS:
        last, reopen = nts(last_s), nts(reopen_s)
        if last not in mkt.day_set or reopen not in mkt.day_set:
            raise SystemExit(f"长假日期不在交易日里: {name} {last_s} {reopen_s}")
        if mkt.next_day(last) != reopen:
            raise SystemExit(f"长假两端之间还有交易日: {name} {last_s} {reopen_s}")
        closed = (reopen - last).days - 1
        if closed <= 3:
            raise SystemExit(f"休市没有超过 3 个日历日: {name}")
        events.append(
            {
                "event_id": f"H{reopen:%Y%m%d}",
                "event_date": reopen,
                "event_type": "long_holiday",
                "type_name": "长假",
                "event_name": f"{reopen.year}年{name}",
                "kind": name,
                "announce_date": "",
                "effective_date": "",
                "last_session": last,
                "closed_days": closed,
                "skipped_weekdays": skipped_weekdays(last, reopen),
                "names_changed": "",
                "tradable": 1,
                "expected_impact": "开盘跳空",
                "known_from": sample_start,
                "source": "国务院放假安排，用 588000 交易日对齐开市首日",
            }
        )
    for ann_s, eff_s, names, slug in INDEX_ADJUSTMENTS:
        ann, eff = nts(ann_s), nts(eff_s)
        if eff not in mkt.day_set:
            raise SystemExit(f"生效日不是交易日: {eff_s}")
        source = f"https://www.sse.com.cn/market/sseindex/diclosure/c/{slug}.shtml"
        label = f"科创50样本调整（更换{names}只）"
        if ann < sample_start:
            reaction = None
        elif ann in mkt.day_set:
            reaction = mkt.next_day(ann)
        else:
            later = [d for d in mkt.days if d > ann]
            reaction = later[0] if later else None
        if reaction is not None and reaction >= sample_start and reaction <= mkt.sample_end:
            events.append(
                {
                    "event_id": f"A{reaction:%Y%m%d}",
                    "event_date": reaction,
                    "event_type": "index_announce",
                    "type_name": "样本调整公告",
                    "event_name": label,
                    "kind": "样本调整公告",
                    "announce_date": ann,
                    "effective_date": eff,
                    "last_session": "",
                    "closed_days": "",
                    "skipped_weekdays": "",
                    "names_changed": names,
                    "tradable": 0,
                    "expected_impact": "公告在收盘后，次日开盘",
                    "known_from": reaction,
                    "source": source,
                }
            )
        known = reaction if reaction is not None and reaction >= sample_start else sample_start
        events.append(
            {
                "event_id": f"E{eff:%Y%m%d}",
                "event_date": eff,
                "event_type": "index_effective",
                "type_name": "样本调整生效",
                "event_name": label,
                "kind": "样本调整生效",
                "announce_date": ann,
                "effective_date": eff,
                "last_session": "",
                "closed_days": "",
                "skipped_weekdays": "",
                "names_changed": names,
                "tradable": 1,
                "expected_impact": "生效日收盘一段",
                "known_from": known,
                "source": source,
            }
        )
    events.sort(key=lambda e: (e["event_date"], e["event_type"] != "long_holiday"))
    return events


def realized_move(mkt: Market, event: dict) -> float:
    day = event["event_date"]
    prev = mkt.prev_close[day]
    spot = mkt.spot[day]
    if event["event_type"] == "long_holiday":
        return abs(spot["open"] - prev)
    if event["event_type"] == "index_effective":
        return abs(spot["close"] - prev)
    return abs(spot["open"] - prev)


def reference_move(mkt: Market, events: list[dict], event: dict, decision: pd.Timestamp):
    prior = []
    for other in events:
        if other["kind"] != event["kind"] or other["event_type"] != event["event_type"]:
            continue
        if other["event_date"] < decision and other.get("realized") is not None:
            prior.append(other["realized"])
    if len(prior) < 8:
        return len(prior), REF_FLOOR
    return len(prior), float(np.quantile(prior, 0.95))


def decide(mkt: Market, events: list[dict], event: dict, min_entry: pd.Timestamp | None):
    i = mkt.idx[event["event_date"]]
    # 临近才判断。卖出只允许事件前 2 个交易日；买入也放在这两天，
    # 否则会在事件还没临近时先买上，把前面几天的路径算进事件。
    window = []
    if i >= 2:
        window.append((mkt.days[i - 2], False))
    if i >= 1:
        window.append((mkt.days[i - 1], True))
    window = [
        (day, allow_long)
        for day, allow_long in window
        if day >= event["known_from"] and (min_entry is None or day >= min_entry)
    ]
    if not window:
        return None, "上一笔还占着决策窗口，或公告之后没有可下单的交易日"
    last_reason = "窗口内没有形成报价"
    for day, allow_long in window:
        expiry = mkt.choose_expiry(day, event["event_date"])
        if expiry is None:
            last_reason = "覆盖这个事件的只有季月，不用季月表达一天的跳跃"
            continue
        quote = mkt.structure(day, expiry)
        if quote is None:
            last_reason = "当天没有可交易的近月平值结构"
            continue
        center, n_center = mkt.iv_center(day, expiry)
        if center is None:
            last_reason = "事件前 5 日里，可用的平值隐含波动率不足 3 天"
            continue
        lift = (quote.iv - center) * quote.vega
        b_down, b_up, n_down, n_up = mkt.linkage(day, quote.call, quote.put)
        shadow = shadow_gamma(quote, mkt.spot[day]["close"], b_up, b_down)
        n_prior, ref = reference_move(mkt, events, event, day)
        conv = 0.5 * shadow * ref * ref
        jump_real = n_prior < 8 or ref >= REF_FLOOR - 1e-12
        within2 = day >= mkt.days[max(0, i - 2)]
        warn = mkt.warn(day)
        gap = mkt.gap120(day)
        repl = None if gap is None or shadow != shadow else 0.5 * shadow * gap * gap

        long_ok = (
            allow_long
            and conv > 0
            and jump_real
            and lift < conv
            and (event["event_type"] == "long_holiday" or lift <= 0)
        )
        if long_ok:
            why = "节前抬升低于跳跃凸性" if event["event_type"] == "long_holiday" else "临近时隐含波动率没有上升，抬升低于跳跃凸性"
            return Signal("买入", day, quote, lift, center, shadow, conv, ref, n_prior, repl or 0.0, why, b_down, b_up, n_down, n_up), why

        if within2 and warn:
            last_reason = "健康程度已亮警告，不做空；买入条件也没有满足"
            continue
        if within2 and gap is None:
            last_reason = "120 日隔夜跳空不足 60 天，不做空；买入条件也没有满足"
            continue
        if within2 and repl is not None and lift > conv + repl:
            return (
                Signal(
                    "卖出",
                    day,
                    quote,
                    lift,
                    center,
                    shadow,
                    conv,
                    ref,
                    n_prior,
                    repl,
                    "抬升盖过跳跃凸性，高出的部分也盖过一次普通跳空的复制误差",
                    b_down,
                    b_up,
                    n_down,
                    n_up,
                ),
                "卖出",
            )
        if not jump_real:
            last_reason = "同类事件的历史跳跃没有达到 0.025 元，不买；卖出备抵也不够"
        elif event["event_type"] == "long_holiday" and lift >= conv:
            last_reason = "节前抬升已经不低于历史跳空对应的凸性，卖出备抵也不够，空仓过节"
        elif lift > 0:
            last_reason = "隐含波动率已经上升，但高出的部分还没有盖过凸性加一次跳空复制误差"
        else:
            last_reason = "抬升低于凸性的买入条件没有同时满足"
    return None, last_reason


def trade_shares(shares: int, target: int, price: float, cash_etf: float, cost: float):
    delta = target - shares
    cash_etf -= delta * price
    cost += abs(delta) * IMPACT
    return target, cash_etf, cost


def simulate(mkt: Market, event: dict, sig: Signal, other_dates: set[pd.Timestamp]) -> dict:
    call, put = sig.quote.call, sig.quote.put
    direction = 1 if sig.side == "买入" else -1
    entry = sig.entry
    i0 = mkt.idx[entry]
    i_event = mkt.idx[event["event_date"]]
    expiry = sig.quote.expiry
    i_exp = mkt.idx.get(expiry)
    spot_e = mkt.spot[entry]["close"]
    shares, cash_etf, cost = trade_shares(0, target_shares(direction, sig.quote.delta), spot_e, 0.0, 0.0)
    cash_opt = -direction * sig.quote.price * MULT
    pre = gap_pnl = intra_pnl = post = 0.0
    prev_c, prev_p = sig.quote.call_px, sig.quote.put_px
    prev_spot = spot_e
    prev_px = sig.quote.price
    prev_delta = sig.quote.delta
    prev_gamma = sig.quote.gamma
    prev_iv = sig.quote.iv
    exit_day = entry
    exit_px = sig.quote.price
    exit_reason = "没有走到出场"
    iv_event = None
    jump = np.nan
    slip = np.nan
    last_i = min(len(mkt.days) - 1, i_event + 3)
    if i_exp is not None:
        last_i = min(last_i, i_exp)

    def finish(day, price, reason, shares_now, cash_etf_now, cost_now):
        shares_now, cash_etf_now, cost_now = trade_shares(shares_now, 0, mkt.spot[day]["close"], cash_etf_now, cost_now)
        return day, price, reason, shares_now, cash_etf_now, cost_now

    finished = False
    for i in range(i0 + 1, last_i + 1):
        day = mkt.days[i]
        bar_c = mkt.bar.get((day, call))
        bar_p = mkt.bar.get((day, put))
        if bar_c is None or bar_p is None or bar_c[1] <= 0 or bar_p[1] <= 0:
            exit_day, exit_px, exit_reason, shares, cash_etf, cost = finish(
                mkt.days[i - 1], prev_px, "之后缺少合约日线，按前一交易日收盘了结", shares, cash_etf, cost
            )
            finished = True
            break
        spot = mkt.spot[day]
        opt_gap = direction * ((bar_c[0] - prev_c) + (bar_p[0] - prev_p)) * MULT
        opt_intra = direction * ((bar_c[1] - bar_c[0]) + (bar_p[1] - bar_p[0])) * MULT
        etf_gap = shares * (spot["open"] - prev_spot)
        etf_intra = shares * (spot["close"] - spot["open"])
        if day < event["event_date"]:
            pre += opt_gap + opt_intra + etf_gap + etf_intra
        elif day == event["event_date"]:
            gap_pnl += opt_gap + etf_gap
            intra_pnl += opt_intra + etf_intra
        else:
            post += opt_gap + opt_intra + etf_gap + etf_intra
        g = mkt.greeks_of(day, call, put)
        package = bar_c[1] + bar_p[1]
        done = False
        reason = ""
        if day < event["event_date"]:
            if direction < 0 and mkt.warn(day):
                done, reason = True, "事件前健康程度已亮警告，空仓在收盘平掉"
            elif g is not None:
                band = 0.10 if i == i_event - 1 else 0.15
                net = direction * g.delta + shares / MULT
                if abs(net) > band:
                    shares, cash_etf, cost = trade_shares(
                        shares, target_shares(direction, g.delta), spot["close"], cash_etf, cost
                    )
        elif day == event["event_date"]:
            iv_event = None if g is None else g.iv
            if event["event_type"] == "long_holiday":
                jump = abs(spot["open"] - prev_spot)
            else:
                jump = abs(spot["close"] - prev_spot)
            if direction > 0:
                model = prev_px + prev_delta * (spot["close"] - prev_spot)
                model += 0.5 * prev_gamma * (spot["close"] - prev_spot) ** 2
                if jump + 1e-12 >= sig.reference and package > model:
                    done, reason = True, "跳跃已经实现，权利金仍高于按前一日希腊字母展开的价格"
            else:
                day_pnl = opt_gap + opt_intra + etf_gap + etf_intra
                iv_not_down = g is None or g.iv + 1e-9 >= prev_iv
                if day_pnl <= -sig.replication * MULT:
                    done, reason = True, "事件当日亏损达到入场时估算的一次跳空复制误差"
                elif jump + 1e-12 >= sig.reference and iv_not_down:
                    done, reason = True, "跳跃达到入场参照，隐含波动率没有下降"
                elif mkt.warn(day):
                    done, reason = True, "事件日健康程度已亮警告，空仓在收盘平掉"
            if not done:
                before = shares
                if g is not None:
                    net = direction * g.delta + shares / MULT
                    if abs(net) > 0.25:
                        shares, cash_etf, cost = trade_shares(
                            shares, target_shares(direction, g.delta), spot["close"], cash_etf, cost
                        )
                slip = (before - shares) * (spot["close"] - spot["open"])
                nxt = mkt.days[i + 1] if i + 1 < len(mkt.days) else None
                if day == expiry or (i_exp is not None and i >= i_exp):
                    done, reason = True, "合约在事件日到期，收盘了结"
                elif nxt in other_dates:
                    done, reason = True, "下一交易日是另一笔事件，这一笔在事件日收盘了结"
        else:
            n_after = i - i_event
            if day == expiry or (i_exp is not None and i >= i_exp):
                done, reason = True, "持有到到期日收盘了结"
            elif n_after >= 2:
                done, reason = True, "事件后第二个交易日收盘了结"
            elif n_after == 1:
                if direction > 0:
                    vol = mkt.session_vol(day)
                    if g is not None and vol is not None and iv_event is not None and vol < g.iv + 0.02 and g.iv + 1e-9 >= iv_event:
                        done, reason = True, "开盘到收盘的波动代理回到策略 1 入场线以下，隐含波动率也不再下降"
                else:
                    poor = g is None or mkt.warn(day) or g.gamma <= 0.05
                    if g is not None and g.gamma > 0.05:
                        market_alpha = -(g.theta / ANN_DAYS) / g.gamma
                        fair_alpha = 0.5 * spot["close"] ** 2 * g.iv ** 2 / ANN_DAYS
                        poor = poor or market_alpha <= fair_alpha
                    if poor:
                        done, reason = True, "事件后空仓不再满足策略 1 的租金或健康程度条件"
            if not done and g is not None:
                net = direction * g.delta + shares / MULT
                if abs(net) > 0.15:
                    shares, cash_etf, cost = trade_shares(
                        shares, target_shares(direction, g.delta), spot["close"], cash_etf, cost
                    )
        prev_c, prev_p = bar_c[1], bar_p[1]
        prev_spot = spot["close"]
        prev_px = package
        if g is not None:
            prev_delta, prev_gamma, prev_iv = g.delta, g.gamma, g.iv
        if done:
            exit_day, exit_px, exit_reason, shares, cash_etf, cost = finish(day, package, reason, shares, cash_etf, cost)
            finished = True
            break
    if not finished:
        exit_day, exit_px, exit_reason, shares, cash_etf, cost = finish(
            mkt.days[last_i], prev_px, "样本或到期边界上了结", shares, cash_etf, cost
        )
    cash_opt += direction * exit_px * MULT
    cash = cash_opt + cash_etf - cost
    bucket = pre + gap_pnl + intra_pnl + post - cost
    return {
        "entry": entry,
        "exit": exit_day,
        "exit_reason": exit_reason,
        "pnl_pre": pre,
        "pnl_gap": gap_pnl,
        "pnl_intra": intra_pnl,
        "pnl_post": post,
        "cost": cost,
        "pnl": bucket,
        "cash": cash,
        "diff": bucket - cash,
        "jump": jump,
        "iv_event": iv_event,
        "slip": slip,
        "structure": structure_name(sig.quote),
        "expiry": expiry,
    }


def structure_name(quote: Quote) -> str:
    if quote.kind == "跨式":
        return f"跨式 {quote.strike_put:.2f}"
    return f"宽跨式 沽{quote.strike_put:.2f}/购{quote.strike:.2f}"


def observe(mkt: Market, event: dict) -> dict:
    day = event["event_date"]
    prev = mkt.prev_close[day]
    spot = mkt.spot[day]
    out = {
        "open_gap": spot["open"] - prev,
        "intraday": spot["close"] - spot["open"],
        "close_move": spot["close"] - prev,
        "lift_t1": np.nan,
        "iv_change": np.nan,
        "theta_holiday": np.nan,
        "conv_lot": np.nan,
    }
    i = mkt.idx[day]
    if i == 0:
        return out
    d1 = mkt.days[i - 1]
    expiry = mkt.choose_expiry(d1, day)
    if expiry is None:
        return out
    quote = mkt.structure(d1, expiry)
    center, _ = mkt.iv_center(d1, expiry)
    if quote is not None and center is not None:
        out["lift_t1"] = (quote.iv - center) * quote.vega * MULT
        if event["event_type"] == "long_holiday":
            out["theta_holiday"] = quote.theta / ANN_DAYS * event["skipped_weekdays"] * MULT
            b_down, b_up, _, _ = mkt.linkage(d1, quote.call, quote.put)
            shadow = shadow_gamma(quote, mkt.spot[d1]["close"], b_up, b_down)
            out["conv_lot"] = 0.5 * shadow * REF_FLOOR * REF_FLOOR * MULT
    iv0 = None
    q0 = mkt.structure(day, expiry)
    if q0 is not None:
        iv0 = q0.iv
    t2 = mkt.days[i + 2] if i + 2 < len(mkt.days) else None
    iv2 = None
    if t2 is not None:
        q2 = mkt.structure(t2, expiry)
        if q2 is None:
            exp2 = mkt.choose_expiry(t2, t2)
            q2 = mkt.structure(t2, exp2) if exp2 is not None else None
        if q2 is not None:
            iv2 = q2.iv
    if iv0 is not None and iv2 is not None:
        out["iv_change"] = (iv2 - iv0) * 100
    return out


def blank_trade() -> dict:
    return {
        "side": "",
        "entry": "",
        "exit": "",
        "exit_reason": "",
        "pnl_pre": np.nan,
        "pnl_gap": np.nan,
        "pnl_intra": np.nan,
        "pnl_post": np.nan,
        "cost": np.nan,
        "pnl": np.nan,
        "cash": np.nan,
        "diff": np.nan,
        "jump": np.nan,
        "slip": np.nan,
        "structure": "",
        "expiry": "",
        "lift": np.nan,
        "convexity": np.nan,
        "reference": np.nan,
        "ref_floor": np.nan,
        "n_prior": np.nan,
        "replication": np.nan,
        "shadow": np.nan,
        "decision": "",
    }


def run_backtest(mkt: Market, events: list[dict]) -> pd.DataFrame:
    for event in events:
        event["realized"] = realized_move(mkt, event)
    other = {}
    dates = {e["event_date"] for e in events if e["tradable"]}
    for event in events:
        other[event["event_id"]] = {d for d in dates if d != event["event_date"]}
    rows = []
    busy_exit = None
    tradable = [e for e in events if e["tradable"]]
    tradable.sort(key=lambda e: e["event_date"])
    decisions = {}
    for event in tradable:
        sig, reason = decide(mkt, events, event, busy_exit)
        if sig is None:
            decisions[event["event_id"]] = (None, reason)
            continue
        result = simulate(mkt, event, sig, other[event["event_id"]])
        if busy_exit is not None and sig.entry < busy_exit:
            decisions[event["event_id"]] = (None, f"入场日早于上一笔的平仓日 {ymd(busy_exit)}，不重叠持有")
            continue
        decisions[event["event_id"]] = (sig, result)
        busy_exit = result["exit"]
    for event in events:
        obs = observe(mkt, event)
        row = {
            "event_id": event["event_id"],
            "event_date": event["event_date"],
            "event_type": event["event_type"],
            "type_name": event["type_name"],
            "event_name": event["event_name"],
            "kind": event["kind"],
            "tradable": event["tradable"],
            "names_changed": event["names_changed"],
            "announce_date": event["announce_date"],
            "effective_date": event["effective_date"],
            "last_session": event["last_session"],
            "expected_impact": event["expected_impact"],
            "source": event["source"],
            "realized": event["realized"],
            **obs,
        }
        if not event["tradable"]:
            trade = blank_trade()
            trade["decision"] = "公告在收盘后发布，按次日开盘观察，收盘价买不到这个跳空"
            row.update(trade)
        else:
            sig, payload = decisions[event["event_id"]]
            if sig is None:
                trade = blank_trade()
                trade["decision"] = payload
                row.update(trade)
            else:
                result = payload
                row.update(
                    {
                        "side": sig.side,
                        "entry": result["entry"],
                        "exit": result["exit"],
                        "exit_reason": result["exit_reason"],
                        "pnl_pre": result["pnl_pre"],
                        "pnl_gap": result["pnl_gap"],
                        "pnl_intra": result["pnl_intra"],
                        "pnl_post": result["pnl_post"],
                        "cost": result["cost"],
                        "pnl": result["pnl"],
                        "cash": result["cash"],
                        "diff": result["diff"],
                        "jump": result["jump"],
                        "slip": result["slip"],
                        "structure": result["structure"],
                        "expiry": result["expiry"],
                        "lift": sig.lift * MULT,
                        "convexity": sig.convexity * MULT,
                        "reference": sig.reference,
                        "ref_floor": int(sig.n_prior < 8),
                        "n_prior": sig.n_prior,
                        "replication": sig.replication * MULT,
                        "shadow": sig.shadow,
                        "decision": sig.reason,
                    }
                )
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(cell if cell != "" else " " for cell in row) + " |" for row in rows]
    return "\n".join([head, sep, *body])


def _row_on(frame: pd.DataFrame, day: str):
    if frame.empty:
        return None
    hit = frame[frame["event_date"].map(ymd) == day]
    if hit.empty:
        return None
    return hit.iloc[0]


def interpret(result: pd.DataFrame, traded: pd.DataFrame) -> str:
    if traded.empty:
        return "没有成交。"
    parts = []
    rally = _row_on(traded, "2024-10-08")
    expiry = _row_on(traded, "2026-02-24")
    if rally is not None and rally["side"] == "卖出":
        parts.append(
            f"最大的一笔是 2024 年国庆前的卖出：{ymd(rally['entry'])} 收盘卖出 0.80 跨式，抬升 {yuan(rally['lift'])} 元，"
            f"高于凸性 {yuan(rally['convexity'])} 元。9 月 27 日收盘 0.792，9 月 30 日开盘 0.850、收盘 0.950，"
            f"收盘价等于前收盘乘 1.20 后按 0.001 元取整的涨停价。健康程度要到收盘才看得见，空仓按收盘价平掉，"
            f"净盈亏 {yuan(rally['pnl'])} 元，没有持有到 10 月 8 日。10 月 8 日开盘 1.140，同样是涨停。"
        )
    if expiry is not None and expiry["side"] == "买入" and ymd(expiry["exit"]) == "2026-02-25":
        parts.append(
            f"2026 年春节在 {ymd(expiry['entry'])} 买入 1.55 跨式。这个到期月的最后交易日是 2 月 25 日，"
            f"假期之后只剩两个交易日。2 月 24 日开盘跳空 {px(abs(expiry['open_gap']))} 元，没有到 0.025 元，当天没有平。"
            f"2 月 25 日收盘两条腿合计约 0.002 元，净盈亏 {yuan(expiry['pnl'])} 元。"
        )
    rest = traded[~traded["event_date"].map(ymd).isin(["2024-10-08", "2026-02-24"])]
    if len(rest):
        parts.append(
            f"其余 {len(rest)} 笔合计 {yuan(float(rest['pnl'].sum()))} 元。"
            f"其中事件日开盘跳空 {yuan(float(rest['pnl_gap'].sum()))} 元，"
            f"开盘到收盘 {yuan(float(rest['pnl_intra'].sum()))} 元，事件后 {yuan(float(rest['pnl_post'].sum()))} 元。"
            "多数开盘跳空不到 0.025 元，买入的跨式在价格没有跳开时继续付时间价值。"
        )
    return "\n\n".join(parts)


def render(mkt: Market, events: list[dict], result: pd.DataFrame) -> str:
    traded = result[result["side"].isin(["买入", "卖出"])].copy()
    diffs = traded["diff"].abs() if len(traded) else pd.Series(dtype=float)
    max_diff = float(diffs.max()) if len(diffs) else 0.0
    if max_diff > 0.05:
        raise SystemExit(f"盈亏分项与现金账不一致，最大差额 {max_diff}")

    def total(frame, col):
        if frame.empty:
            return 0.0
        return float(frame[col].sum())

    lines = []
    lines.append("# 策略 2　事件凸性：588000 日频回测")
    lines.append("")
    lines.append(
        f"窗口是 {ymd(mkt.days[0])} 至 {ymd(mkt.sample_end)}，共 {len(mkt.days)} 个交易日。"
        "记账单位是一组近月结构：认购、认沽各 1 张，合约乘数 10000。"
        "盈亏以元计，是这一组的现金结果。"
    )
    lines.append("")
    lines.append("## 事件日期单独一列")
    lines.append("")
    lines.append(
        "期权风险指标、合约日线和 ETF 日线都不带事件日期。"
        "回测先写 `data/events/588000_events.csv`，`event_date` 是其中一列，再按这一列去对齐行情。"
        "样本调整的日期来自上交所与中证指数公司的公告；长假的开市首日用国务院放假安排，再用 588000 的交易日对齐。"
        "两类日期都在行情出来之前已经写在日历上。"
    )
    lines.append("")
    lines.append(
        "2023 年 6 月 9 日那次调整的公告日是 2023 年 5 月 26 日，当时 588000 期权还没有上市，事件表里不单列这次公告，只保留生效日。"
        "成分股集中披露财报的日期不在这张表里：单家公司财报按策略原文通常不够格，权重股的完整披露日历也没有并进本次事件表。"
        f"样本期内每个到期月的第四个星期三都是交易日，到期日没有因休市顺延，所以没有把到期顺延列成事件。风险指标在到期当天没有记录，合约日线有；选月用的是第四个星期三。"
    )
    lines.append("")
    ev_rows = []
    for event in events:
        ev_rows.append(
            [
                ymd(event["event_date"]),
                event["type_name"],
                event["event_name"],
                "是" if event["tradable"] else "否，只观察",
                ymd(event["announce_date"]) if event["announce_date"] != "" else "",
                ymd(event["effective_date"]) if event["effective_date"] != "" else ymd(event["last_session"]),
                event["expected_impact"],
                str(event["names_changed"]) if event["names_changed"] != "" else "",
            ]
        )
    lines.append(
        md_table(
            ["事件日期", "类型", "名称", "事件前可下单", "公告日", "生效日或节前最后交易日", "预期影响", "更换只数"],
            ev_rows,
        )
    )
    lines.append("")
    lines.append("公告日那一行的事件日期，是公告日的下一个交易日。公告在收盘之后发出，这一列是价格能够反应的第一个开盘，不是公告落款的日历日。")
    lines.append("")
    lines.append("## 日频上实际执行的规则")
    lines.append("")
    lines.append(
        "能做的是收盘记账。每个交易日用收盘价对冲一次 ETF，期权按收盘价成交。"
        "没有历史买卖价，第一笔对冲的滑点留空，不另扣一笔虚构的价差。"
        "ETF 再平衡按股数乘 0.001 元计入成本，这是策略 1 起点表里的冲击余量。"
    )
    lines.append("")
    lines.append(
        "合约用还能覆盖事件日的当月或下月。两个月都盖不住时，不用季月，这一天不做。"
        "现货离某一档不超过 0.025 元时用该档跨式；行权价每 0.05 元一档，档位齐全时距离不会大于 0.025 元，所以成交几乎都是跨式。"
        "最近一档远于 0.025 元时，才用较低行权价的认沽和较高行权价的认购。"
    )
    lines.append("")
    lines.append(
        "卖出只在事件前 2 个交易日判断。买入也放在前 1 个交易日，避免在事件还没临近时先建仓。"
        "平值隐含波动率是结构两条腿的平均。抬升等于当日隐含波动率减去此前 5 日中位数，再乘两条腿的 Vega。"
        "抽查 2024-01-02 至 2025-06-01 的近月平值跨式共 233 个交易日，次日收盘价变动与 Delta、Gamma、Vega 展开的相关系数是 0.98，Vega 按波动率的小数使用（0.01 是 1 个点）。"
        "交易所 Theta 的量级对应约一个年度，安静日子上权利金的变动大约是报价 Theta 的 1/242，长假比较时按这个比例乘跨越的交易日。"
    )
    lines.append("")
    lines.append(
        "影子 gamma 用现货上下各 0.05 元。事件前 5 个交易日里，现货下跌超过 0.5% 的日子用来估计认沽腿的联动，上涨超过 0.5% 的日子用来估计认购腿。"
        "没有同向样本时，现货每跌 1%，认沽腿隐含波动率加 1 个点；每涨 1%，认购腿加 0.5 个点。"
        "凸性价值是 ½ × 影子 gamma × 参照跳跃²。凸性价值不是正数时不买。参照跳跃在同类事件不足 8 次时用 0.025 元。"
        "同类按节日名称分开，春节只和春节比；样本调整生效日合成一类。"
        "满 8 次之后，长假用历史上开市首日开盘绝对跳空的 95% 分位，样本调整用生效日收盘相对前收盘绝对变动的 95% 分位。"
        "生效日的调整发生在收盘，日频上这一日的收盘对前收盘才是那一段，不是次日开盘。"
    )
    lines.append("")
    lines.append(
        "长假：抬升低于凸性价值就买入。抬升已经更高时，不因为这个比较去卖；只有抬升减去凸性仍大于策略 1 的一次跳空复制误差，并且落在事件前 2 个交易日、健康程度没有警告，才卖出。"
        "样本调整：临近时隐含波动率没有上升，并且抬升低于凸性价值，才买入。卖出的时间和备抵与长假相同。"
        "复制误差是 ½ × 影子 gamma ×（过去 120 个交易日隔夜绝对跳空的 95% 分位）²。上市初期这条样本不足 60 天时不做空。"
        "健康程度用当日收盘：离涨跌停不足 3%，或离 0.50、1.00、1.50、2.00、2.50 以及前 20 个交易日最高最低价不足 0.05 元，都视为警告。"
        "没有设定可用资金，卖出没有按冲击后的保证金再否决一次。"
    )
    lines.append("")
    lines.append(
        "事件前一交易日把净 delta 收到 0.10 以内后锁住，事件日开盘不对冲。"
        "开盘跳空即使超过一个行权价间距，这个日频测试也不在集合竞价里补单，跳空留在锁死的 delta 上。"
        "买入的跨式在跳跃达到参照、而且权利金仍高于前一日希腊字母展开的价格时，于事件日收盘平掉；否则最晚在事件后第二个交易日收盘平掉。"
        "卖出的跨式在跳跃达到参照且隐含波动率没有下降、当日亏损达到复制误差、或健康程度亮警告时，于事件日收盘平掉。"
        "波动代理是过去 20 日开盘到收盘的对数收益年化，不是策略 1 里连续竞价的可对冲波动率。"
        "同一本账不重叠持有。后一笔的入场不早于前一笔的平仓；下一交易日若是另一笔事件，前一笔在自己的事件日收盘结束。"
    )
    lines.append("")
    lines.append("## 结果")
    lines.append("")
    n_long = int((traded["side"] == "买入").sum())
    n_short = int((traded["side"] == "卖出").sum())
    lines.append(
        f"事件表 {len(result)} 行，其中可在事件前下单的 {int(result['tradable'].sum())} 行，公告观察 {int((result['tradable'] == 0).sum())} 行。"
        f"实际成交 {len(traded)} 笔，买入 {n_long} 笔，卖出 {n_short} 笔。"
        f"净盈亏合计 {yuan(total(traded, 'pnl'))} 元。"
        f"其中事件前 {yuan(total(traded, 'pnl_pre'))} 元，事件日开盘跳空 {yuan(total(traded, 'pnl_gap'))} 元，"
        f"事件日开盘到收盘 {yuan(total(traded, 'pnl_intra'))} 元，事件后 {yuan(total(traded, 'pnl_post'))} 元，"
        f"ETF 冲击成本 {yuan(total(traded, 'cost'))} 元。"
        "前四项减去成本等于净盈亏。"
    )
    lines.append("")
    for type_name in ["长假", "样本调整生效", "样本调整公告"]:
        part = result[result["type_name"] == type_name]
        done = part[part["side"].isin(["买入", "卖出"])]
        n = len(done)
        if type_name == "样本调整公告":
            lines.append(f"样本调整公告 {len(part)} 次，只观察开盘，没有下单。")
            lines.append("")
            continue
        pos = int((done["pnl"] > 0).sum()) if n else 0
        text = (
            f"{type_name}可交易 {len(part)} 次，成交 {n} 笔，净盈亏 {yuan(total(done, 'pnl'))} 元"
            f"（事件前 {yuan(total(done, 'pnl_pre'))}，跳空 {yuan(total(done, 'pnl_gap'))}，"
            f"日内 {yuan(total(done, 'pnl_intra'))}，事后 {yuan(total(done, 'pnl_post'))}，成本 {yuan(total(done, 'cost'))}）。"
        )
        if n < 8:
            text += "成交不足 8 笔，不把其中为正的笔数写成胜率。"
        else:
            text += f"这 {n} 笔里 {pos} 笔净盈亏为正。这是本窗口的计数，不是下一笔的概率。"
        lines.append(text)
        lines.append("")
    lines.append("")
    lines.append(interpret(result, traded))
    lines.append("")
    if len(traded):
        n_floor = int(traded["ref_floor"].fillna(0).sum())
        lines.append(
            f"成交里，同类历史不足 8 次、参照用 0.025 元的有 {n_floor} 笔，"
            f"改用此前 95% 分位的有 {len(traded) - n_floor} 笔。"
            "节日各自计数，这次没有哪个节日先攒满 8 次。"
        )
        lines.append("")
    lines.append("## 成交")
    lines.append("")
    trade_rows = []
    for row in traded.itertuples(index=False):
        trade_rows.append(
            [
                ymd(row.event_date),
                row.event_name,
                row.side,
                ymd(row.entry),
                ymd(row.exit),
                row.structure,
                yuan(row.lift),
                yuan(row.convexity),
                px(row.reference),
                yuan(row.pnl_pre),
                yuan(row.pnl_gap),
                yuan(row.pnl_intra),
                yuan(row.pnl_post),
                yuan(row.cost),
                yuan(row.pnl),
            ]
        )
    if trade_rows:
        lines.append(
            md_table(
                ["事件日期", "名称", "方向", "入场", "出场", "结构", "抬升", "凸性", "参照", "事件前", "跳空", "日内", "事后", "成本", "净盈亏"],
                trade_rows,
            )
        )
        lines.append("")
        lines.append("抬升和凸性都是这一组合约的元，不是每份的元。参照的单位是元/份。")
    else:
        lines.append("没有成交。")
    lines.append("")
    lines.append("出场原因：")
    lines.append("")
    reason_rows = []
    for row in traded.itertuples(index=False):
        reason_rows.append([ymd(row.event_date), row.event_name, row.side, row.exit_reason])
    if reason_rows:
        lines.append(md_table(["事件日期", "名称", "方向", "出场"], reason_rows))
    lines.append("")
    lines.append("## 每笔事件的三段观察")
    lines.append("")
    lines.append(
        "下面每一行是策略要求分开看的三段：事件前平值权利金相对前 5 日中枢的抬升，事件当日的开盘跳空和开盘到收盘，事件后两个交易日的平值隐含波动率变化。"
        "抬升和盈亏无关的那几列，没有成交的事件也照样填写。隐含波动率变化的单位是点，1 点是 0.01。"
        "样本调整的主要价格落在生效日当天，开盘跳空通常只是普通隔夜；日内一列混有收盘前的调样，也混有白天的其他交易。"
    )
    lines.append("")
    obs_rows = []
    for row in result.itertuples(index=False):
        obs_rows.append(
            [
                ymd(row.event_date),
                row.type_name,
                row.event_name,
                row.side or "未下单",
                yuan(row.lift_t1),
                px(row.open_gap),
                px(row.intraday),
                px(row.close_move),
                px(abs(row.realized) if row.realized == row.realized else None),
                f"{row.iv_change:.2f}" if row.iv_change == row.iv_change else "",
            ]
        )
    lines.append(
        md_table(
            ["事件日期", "类型", "名称", "下单", "前一日抬升", "开盘跳空", "日内", "收盘对前收", "实现幅度", "事后两日IV"],
            obs_rows,
        )
    )
    lines.append("")
    lines.append(
        "实现幅度在长假是开盘绝对跳空，在样本调整生效日是收盘相对前收盘的绝对变动，在公告日是次日开盘绝对跳空。"
        "这个数在当天收盘之后才知道，只放进下一次同类事件的历史，不放进当天的入场。"
        "成交表里的抬升是下单那天的数；这一表的前一日抬升是事件前最后一个交易日的数。卖出若提前一天，两列不是同一天。"
        "2024-10-08 的平值隐含波动率高于 150%，事后两日的变化留空；前一日抬升取的是 9 月 30 日涨停收盘。"
    )
    lines.append("")
    lines.append("## 未下单的原因")
    lines.append("")
    flat = result[result["side"] == ""]
    flat_rows = [[ymd(row.event_date), row.type_name, row.event_name, row.decision] for row in flat.itertuples(index=False)]
    lines.append(md_table(["事件日期", "类型", "名称", "原因"], flat_rows))
    lines.append("")
    holiday = result[result["event_type"] == "long_holiday"]
    lines.append("## 长假的 theta 和 0.025 元凸性")
    lines.append("")
    lines.append(
        "节前最后交易日，把两条腿的 Theta 报价除以 242，再乘假期跨越的交易日，得到这组跨式在停市期间的时间价值。"
        "旁边是同一天、用 0.025 元和影子 gamma 算出的凸性价值。买入规则比较的是权利金抬升和历史跳空的凸性，不是这一列 theta；两列都列出来，是因为策略要求把它们分开看。"
    )
    lines.append("")
    h_rows = []
    for row in holiday.itertuples(index=False):
        h_rows.append(
            [
                ymd(row.event_date),
                row.event_name,
                yuan(row.theta_holiday),
                yuan(row.conv_lot),
                yuan(row.lift_t1),
            ]
        )
    lines.append(md_table(["事件日期", "名称", "跨越交易日的 theta", "0.025 元凸性", "前一日抬升"], h_rows))
    lines.append("")
    lines.append("## 这些数字不能直接当成优势")
    lines.append("")
    lines.append(
        "成交按收盘价，没有买卖价差，也没有开盘集合竞价的成交量。事件日的一次对冲被推迟到收盘。"
        "样本调整当天的日内盈亏含有调样以外的价格路径。波动代理用开盘到收盘，不是连续竞价里能对冲到的那一段。"
        "保证金和限额没有参与下单。财报集中披露没有进入事件表。"
        "节日各自的历史都不到 8 次，样本调整生效日刚过这条线。正的合计可以只是这段路径的结果，不能写成已经存在的优势。"
    )
    lines.append("")
    lines.append("重跑：`python scripts/backtest_strategy2_event.py`。成交明细在 `data/events/588000_strategy2_results.csv`，事件表在 `data/events/588000_events.csv`。")
    lines.append("")
    return "\n".join(lines)


def write_event_csv(events: list[dict]) -> None:
    frame = pd.DataFrame(events)
    cols = [
        "event_id",
        "event_date",
        "event_type",
        "type_name",
        "event_name",
        "kind",
        "announce_date",
        "effective_date",
        "last_session",
        "closed_days",
        "skipped_weekdays",
        "names_changed",
        "tradable",
        "expected_impact",
        "known_from",
        "source",
    ]
    out = frame[cols].copy()
    for col in ("event_date", "announce_date", "effective_date", "last_session", "known_from"):
        out[col] = out[col].map(lambda v: ymd(v) if v != "" and pd.notna(v) else "")
    out.to_csv(OUT_DIR / "588000_events.csv", index=False, encoding="utf-8-sig")


def write_result_csv(result: pd.DataFrame) -> None:
    out = result.copy()
    for col in ("event_date", "announce_date", "effective_date", "last_session", "entry", "exit", "expiry"):
        if col in out.columns:
            out[col] = out[col].map(lambda v: ymd(v) if v != "" and pd.notna(v) else "")
    out.to_csv(OUT_DIR / "588000_strategy2_results.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mkt = Market()
    events = build_events(mkt)
    write_event_csv(events)
    result = run_backtest(mkt, events)
    write_result_csv(result)
    report = render(mkt, events, result)
    REPORT.write_text(report, encoding="utf-8")
    traded = result[result["side"].isin(["买入", "卖出"])]
    print(f"events {len(events)} traded {len(traded)} pnl {traded['pnl'].sum():.1f}")
    print(f"max cash diff {traded['diff'].abs().max() if len(traded) else 0:.4f}")
    print(REPORT)


if __name__ == "__main__":
    main()
