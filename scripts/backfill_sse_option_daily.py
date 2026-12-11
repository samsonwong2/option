#!/usr/bin/env python3
"""Backfill daily SSE ETF option data described in docs/09_日频数据补齐实施.md.

The 23-day sample in temp/hx_kc50_option/ is only a validation reference.
"""

from __future__ import annotations

import calendar
import json
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd
import requests

ROOT = Path("/home/huangtuo/option/data/sse_option_daily")
SAMPLE = Path("/home/huangtuo/option/temp/hx_kc50_option")
START = "20230605"
SAMPLE_START = "2026-10-28"
SAMPLE_END = "2026-11-27"
PREFIXES = ("588000", "588080", "510050", "510300", "510500")
BAR_PREFIXES = ("588000", "588080")
NAMES = {
    "588000": ("华夏上证科创板50ETF", "华夏科创50ETF期权"),
    "588080": ("易方达上证科创板50ETF", "易方达科创50ETF期权"),
    "510050": ("华夏上证50ETF", "华夏上证50ETF期权"),
    "510300": ("华泰柏瑞沪深300ETF", "华泰柏瑞沪深300ETF期权"),
    "510500": ("南方中证500ETF", "南方中证500ETF期权"),
}
GREEK_RENAME = {
    "TRADE_DATE": "交易日",
    "交易日期": "交易日",
    "SECURITY_ID": "合约编码",
    "合约编码": "合约编码",
    "CONTRACT_ID": "合约交易代码",
    "合约交易代码": "合约交易代码",
    "CONTRACT_SYMBOL": "合约简称",
    "合约简称": "合约简称",
    "DELTA_VALUE": "Delta",
    "Delta": "Delta",
    "THETA_VALUE": "Theta",
    "Theta": "Theta",
    "GAMMA_VALUE": "Gamma",
    "Gamma": "Gamma",
    "VEGA_VALUE": "Vega",
    "Vega": "Vega",
    "RHO_VALUE": "Rho",
    "Rho": "Rho",
    "IMPLC_VOLATLTY": "隐含波动率",
    "隐含波动率": "隐含波动率",
}
GREEK_COLUMNS = [
    "交易日",
    "合约编码",
    "合约交易代码",
    "合约简称",
    "Delta",
    "Theta",
    "Gamma",
    "Vega",
    "Rho",
    "隐含波动率",
]
BAR_COLUMNS = [
    "合约编码",
    "合约交易代码",
    "日期",
    "开盘",
    "最高",
    "最低",
    "收盘",
    "成交量",
    "成交额",
    "涨跌额",
    "涨跌幅",
    "振幅",
    "source",
]
CONTRACT_COLUMNS = [
    "合约编码",
    "合约交易代码",
    "合约简称",
    "标的代码",
    "标的名称",
    "期权品种",
    "类型",
    "行权价",
    "到期月份",
    "合约单位",
    "期权行权日",
    "行权交收日",
    "到期日",
    "开始日期",
    "存续状态",
]
UNDERLYING_COLUMNS = [
    "代码",
    "名称",
    "日期",
    "开盘",
    "收盘",
    "最高",
    "最低",
    "成交量",
    "成交额",
    "振幅",
    "涨跌幅",
    "涨跌额",
    "换手率",
]
CONTRACT_RE = re.compile(r"^(588000|588080|510050|510300|510500)([CP])(\d{4})([MA])(\d+)$")
SSE_DAYK = "https://yunhq.sse.com.cn:32042/v1/sho/dayk/{code}"
RETRY_SLEEPS = (0.6, 1.2, 1.8, 2.4)
SHANGHAI = ZoneInfo("Asia/Shanghai")


def log(message: str) -> None:
    stamp = datetime.now(SHANGHAI).strftime("%H:%M:%S")
    print(f"{stamp} {message}", flush=True)


def validation_log(message: str) -> None:
    path = ROOT / "validation.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")
    log(message)


def end_date() -> str:
    yesterday = datetime.now(SHANGHAI).date() - timedelta(days=1)
    return yesterday.strftime("%Y%m%d")


def norm_code(value) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def iso_date(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).split(" ")[0].strip()
    if not text or text.lower() == "nan":
        return None
    if len(text) == 8 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    return text


def ymd(iso: str) -> str:
    return iso.replace("-", "")


def read_progress(name: str) -> set[str]:
    path = ROOT / "progress" / name
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def mark_progress(name: str, key: str) -> None:
    path = ROOT / "progress" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(key + "\n")


def retry(label: str, func):
    last_error = None
    for attempt, pause in enumerate(RETRY_SLEEPS, start=1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            validation_log(f"重试 {label} 第{attempt}次: {exc}")
            time.sleep(pause)
    raise RuntimeError(f"{label}: {last_error}")


def fetch_etf(symbol: str, start: str, stop: str) -> pd.DataFrame:
    frame = retry(
        f"etf {symbol}",
        lambda: ak.fund_etf_hist_em(symbol=symbol, period="daily", start_date=start, end_date=stop, adjust=""),
    )
    if frame is None or frame.empty:
        return pd.DataFrame(columns=UNDERLYING_COLUMNS)
    name, _product = NAMES[symbol]
    frame = frame.copy()
    frame.insert(0, "代码", symbol)
    frame.insert(1, "名称", name)
    frame["日期"] = pd.to_datetime(frame["日期"]).dt.strftime("%Y-%m-%d")
    return frame[UNDERLYING_COLUMNS]


def step_etf(stop: str) -> list[str]:
    log(f"ETF 日线 {START} -> {stop}")
    primary = fetch_etf("588000", START, stop)
    if primary.empty:
        raise RuntimeError("588000 ETF 日线为空")
    primary.to_csv(ROOT / "588000" / "underlying_daily.csv", index=False, encoding="utf-8-sig")
    dates = primary["日期"].tolist()
    pd.DataFrame({"date": dates}).to_csv(ROOT / "trading_days.csv", index=False, encoding="utf-8-sig")
    date_set = set(dates)
    for symbol in PREFIXES:
        if symbol == "588000":
            continue
        frame = fetch_etf(symbol, START, stop)
        frame = frame[frame["日期"].isin(date_set)].copy()
        missing = sorted(date_set - set(frame["日期"]))
        if missing:
            validation_log(f"{symbol} ETF 日线缺少 {len(missing)} 天，例如 {missing[:5]}")
        out = ROOT / symbol / "underlying_daily.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False, encoding="utf-8-sig")
        log(f"{symbol} ETF {len(frame)} 行")
    log(f"交易日 {len(dates)} {dates[0]} -> {dates[-1]}")
    return dates


def normalize_greeks(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.rename(columns={column: GREEK_RENAME[column] for column in frame.columns if column in GREEK_RENAME})
    missing = [column for column in GREEK_COLUMNS if column not in renamed.columns]
    if missing:
        raise RuntimeError(f"风险指标缺少列 {missing}; 实际列 {list(frame.columns)}")
    out = renamed[GREEK_COLUMNS].copy()
    out["合约编码"] = out["合约编码"].map(norm_code)
    out["合约交易代码"] = out["合约交易代码"].astype(str)
    out["交易日"] = out["交易日"].map(iso_date)
    return out


def fetch_greeks(date_ymd: str) -> pd.DataFrame:
    frame = retry(f"greeks {date_ymd}", lambda: ak.option_risk_indicator_sse(date=date_ymd))
    if frame is None or frame.empty:
        return pd.DataFrame(columns=GREEK_COLUMNS)
    out = normalize_greeks(frame)
    return out[out["合约交易代码"].str.startswith(PREFIXES)].copy()


def fetch_stats(date_ymd: str) -> pd.DataFrame:
    frame = retry(f"stats {date_ymd}", lambda: ak.option_daily_stats_sse(date=date_ymd))
    if frame is None or frame.empty:
        return pd.DataFrame()
    frame = frame.copy()
    frame["合约标的代码"] = frame["合约标的代码"].astype(str)
    frame = frame[frame["合约标的代码"].isin(PREFIXES)].copy()
    if "交易日" in frame.columns:
        frame["交易日"] = frame["交易日"].map(iso_date)
    return frame


def step_official(dates: list[str]) -> None:
    done_greeks = read_progress("greeks_done.txt")
    done_stats = read_progress("stats_done.txt")
    shard_greeks = ROOT / "progress" / "shards" / "greeks"
    shard_stats = ROOT / "progress" / "shards" / "stats"
    shard_greeks.mkdir(parents=True, exist_ok=True)
    shard_stats.mkdir(parents=True, exist_ok=True)
    pending = [day for day in dates if ymd(day) not in done_greeks or ymd(day) not in done_stats]
    log(f"官方日数据待补 {len(pending)} / {len(dates)}")
    for index, day in enumerate(pending, start=1):
        key = ymd(day)
        try:
            if key not in done_greeks:
                greeks = fetch_greeks(key)
                if greeks.empty:
                    validation_log(f"{day} 当日无风险指标")
                else:
                    for prefix in PREFIXES:
                        part = greeks[greeks["合约交易代码"].str.startswith(prefix)]
                        if part.empty:
                            validation_log(f"{day} {prefix} 当日无风险指标")
                greeks.to_csv(shard_greeks / f"{key}.csv", index=False, encoding="utf-8-sig")
                mark_progress("greeks_done.txt", key)
                done_greeks.add(key)
            if key not in done_stats:
                stats = fetch_stats(key)
                if stats.empty:
                    validation_log(f"{day} 当日无日统计")
                stats.to_csv(shard_stats / f"{key}.csv", index=False, encoding="utf-8-sig")
                mark_progress("stats_done.txt", key)
                done_stats.add(key)
        except Exception as exc:  # noqa: BLE001
            validation_log(f"{day} 官方接口失败，留待重试: {exc}")
            continue
        if index % 25 == 0 or index == len(pending):
            log(f"官方日数据 {index}/{len(pending)} {day}")
    failed = [day for day in dates if ymd(day) not in read_progress("greeks_done.txt") or ymd(day) not in read_progress("stats_done.txt")]
    if failed:
        raise RuntimeError(f"官方日数据仍有 {len(failed)} 天失败，例如 {failed[:5]}")


def load_shards(kind: str) -> pd.DataFrame:
    folder = ROOT / "progress" / "shards" / kind
    files = sorted(folder.glob("*.csv"))
    if not files:
        return pd.DataFrame()
    frames = []
    for path in files:
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def write_greeks_and_stats() -> None:
    greeks = load_shards("greeks")
    if greeks.empty:
        raise RuntimeError("没有风险指标分片")
    greeks = greeks.drop_duplicates(["交易日", "合约编码"], keep="last")
    for column in ("Delta", "Theta", "Gamma", "Vega", "Rho", "隐含波动率"):
        greeks[column] = pd.to_numeric(greeks[column], errors="coerce")
    greeks = greeks.sort_values(["交易日", "合约编码"])
    for prefix in PREFIXES:
        part = greeks[greeks["合约交易代码"].astype(str).str.startswith(prefix)][GREEK_COLUMNS]
        path = ROOT / prefix / "greeks.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(path, index=False, encoding="utf-8-sig")
        log(f"{prefix} greeks {len(part)}")
    stats = load_shards("stats")
    if not stats.empty:
        stats = stats.drop_duplicates(["交易日", "合约标的代码"], keep="last")
        for prefix in PREFIXES:
            part = stats[stats["合约标的代码"].astype(str) == prefix]
            part.to_csv(ROOT / prefix / "daily_stats.csv", index=False, encoding="utf-8-sig")
            log(f"{prefix} stats {len(part)}")


def contract_ids() -> dict[str, tuple[str, str]]:
    """Latest contract id and name for 588000 and 588080 codes."""
    latest: dict[str, tuple[str, str, str]] = {}
    folder = ROOT / "progress" / "shards" / "greeks"
    for path in sorted(folder.glob("*.csv")):
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", usecols=["交易日", "合约编码", "合约交易代码", "合约简称"])
        if frame.empty:
            continue
        frame = frame[frame["合约交易代码"].str.startswith(BAR_PREFIXES)]
        for row in frame.itertuples(index=False):
            latest[norm_code(row.合约编码)] = (row.交易日, row.合约交易代码, row.合约简称)
    return {code: (item[1], item[2]) for code, item in latest.items()}


def parse_contract(contract_id: str) -> dict | None:
    match = CONTRACT_RE.match(contract_id or "")
    if not match:
        return None
    year_month = match.group(3)
    return {
        "标的代码": match.group(1),
        "类型": "认购" if match.group(2) == "C" else "认沽",
        "到期月份": f"{2000 + int(year_month[:2]):04d}{year_month[2:]}",
        "调整": match.group(4) == "A",
        "行权价": round(int(match.group(5)) / 1000, 3),
    }


def fourth_wednesday(yyyymm: str) -> str:
    year = int(yyyymm[:4])
    month = int(yyyymm[4:6])
    wednesdays = [
        day
        for day in range(1, calendar.monthrange(year, month)[1] + 1)
        if datetime(year, month, day).weekday() == 2
    ]
    return datetime(year, month, wednesdays[3]).strftime("%Y-%m-%d")


def bars_from_kline(code: str, contract_id: str, kline: list, trading: set[str]) -> list[dict]:
    kept = []
    for item in kline:
        iso = datetime.strptime(f"{int(item[0]):08d}", "%Y%m%d").strftime("%Y-%m-%d")
        if iso < "2023-06-05" or iso not in trading:
            continue
        kept.append(
            {
                "合约编码": code,
                "合约交易代码": contract_id,
                "日期": iso,
                "开盘": float(item[1]),
                "最高": float(item[2]),
                "最低": float(item[3]),
                "收盘": float(item[4]),
                "成交量": int(item[5]),
                "成交额": float(item[6]),
                "source": "sse_dayk",
            }
        )
    return apply_changes(kept)


def apply_changes(rows: list[dict]) -> list[dict]:
    rows = sorted(rows, key=lambda row: row["日期"])
    previous = None
    for row in rows:
        if previous in (None, 0):
            row["涨跌额"] = None
            row["涨跌幅"] = None
            row["振幅"] = None
        else:
            change = row["收盘"] - previous
            row["涨跌额"] = round(change, 6)
            row["涨跌幅"] = round(change / previous * 100, 4)
            row["振幅"] = round((row["最高"] - row["最低"]) / previous * 100, 4)
        previous = row["收盘"]
    return rows


def fetch_dayk(code: str, contract_id: str, trading: set[str]) -> tuple[str, list[dict], str | None]:
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://www.sse.com.cn/"})
    last_error = None
    for pause in RETRY_SLEEPS:
        try:
            response = session.get(SSE_DAYK.format(code=code), params={"begin": "0", "end": "-1"}, timeout=20)
            if response.status_code == 404:
                return code, [], None
            response.raise_for_status()
            payload = response.json()
            kline = payload.get("kline") or []
            if not kline:
                return code, [], None
            return code, bars_from_kline(code, contract_id, kline, trading), None
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            time.sleep(pause)
    return code, [], last_error


def bars_from_sina(code: str, contract_id: str, trading: set[str]) -> tuple[list[dict], str]:
    frame = retry(f"sina {code}", lambda: ak.option_sse_daily_sina(symbol=code))
    if frame is None or frame.empty:
        return [], ""
    renamed = frame.rename(columns={"成交": "成交量"})
    original = "成交" if "成交" in frame.columns else "成交量"
    rows = []
    for record in renamed.to_dict(orient="records"):
        iso = iso_date(record.get("日期"))
        if iso is None or iso < "2023-06-05" or iso not in trading:
            continue
        rows.append(
            {
                "合约编码": code,
                "合约交易代码": contract_id,
                "日期": iso,
                "开盘": float(record["开盘"]),
                "最高": float(record["最高"]),
                "最低": float(record["最低"]),
                "收盘": float(record["收盘"]),
                "成交量": int(float(record["成交量"])),
                "成交额": None,
                "source": "option_sse_daily_sina",
            }
        )
    return apply_changes(rows), original


def step_bars(trading: set[str]) -> None:
    identities = contract_ids()
    done = read_progress("bars_done.txt")
    pending = [code for code in identities if code not in done]
    log(f"合约日线待补 {len(pending)} / {len(identities)}")
    shard_dir = ROOT / "progress" / "shards" / "bars"
    shard_dir.mkdir(parents=True, exist_ok=True)
    fallback: list[str] = []
    done_count = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(fetch_dayk, code, identities[code][0], trading): code for code in pending
        }
        for future in as_completed(futures):
            code = futures[future]
            try:
                _code, rows, error = future.result()
            except Exception as exc:  # noqa: BLE001
                validation_log(f"{code} dayk 异常: {exc}")
                fallback.append(code)
                continue
            if error:
                validation_log(f"{code} dayk 失败: {error}")
                fallback.append(code)
                continue
            if not rows:
                fallback.append(code)
                continue
            pd.DataFrame(rows, columns=BAR_COLUMNS).to_csv(shard_dir / f"{code}.csv", index=False, encoding="utf-8-sig")
            mark_progress("bars_done.txt", code)
            done.add(code)
            done_count += 1
            if done_count % 50 == 0:
                log(f"dayk 完成 {done_count} 回退待处理 {len(fallback)}")
    log(f"dayk 直接成功 {done_count}，改走新浪 {len(fallback)}")
    sina_column = ""
    for code in fallback:
        if code in done:
            continue
        try:
            rows, original = bars_from_sina(code, identities[code][0], trading)
            sina_column = original or sina_column
        except Exception as exc:  # noqa: BLE001
            validation_log(f"{code} 日线两个来源都失败: {exc}")
            continue
        if not rows:
            validation_log(f"{code} 日线为空")
            mark_progress("bars_done.txt", code)
            continue
        pd.DataFrame(rows, columns=BAR_COLUMNS).to_csv(shard_dir / f"{code}.csv", index=False, encoding="utf-8-sig")
        mark_progress("bars_done.txt", code)
    (ROOT / "progress" / "sina_volume_column.txt").write_text(sina_column or "未使用", encoding="utf-8")
    write_bars()


def write_bars() -> None:
    folder = ROOT / "progress" / "shards" / "bars"
    frames = [pd.read_csv(path, encoding="utf-8-sig") for path in sorted(folder.glob("*.csv"))]
    if not frames:
        raise RuntimeError("没有合约日线")
    bars = pd.concat(frames, ignore_index=True)
    bars["合约编码"] = bars["合约编码"].map(norm_code)
    bars = bars.drop_duplicates(["合约编码", "日期"], keep="last")
    bars = bars.sort_values(["合约编码", "日期"])
    for prefix, part in ((prefix, bars[bars["合约交易代码"].astype(str).str.startswith(prefix)]) for prefix in BAR_PREFIXES):
        part.to_csv(ROOT / prefix / "daily_bars.csv", index=False, encoding="utf-8-sig")
        log(f"{prefix} bars {len(part)} source {part['source'].value_counts().to_dict()}")


def first_last_dates() -> dict[str, tuple[str, str, str, str]]:
    found: dict[str, list[str]] = {}
    names: dict[str, str] = {}
    ids: dict[str, str] = {}
    folder = ROOT / "progress" / "shards" / "greeks"
    for path in sorted(folder.glob("*.csv")):
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", usecols=["交易日", "合约编码", "合约交易代码", "合约简称"])
        frame = frame[frame["合约交易代码"].str.startswith(BAR_PREFIXES)]
        for row in frame.itertuples(index=False):
            code = norm_code(row.合约编码)
            found.setdefault(code, []).append(row.交易日)
            names[code] = row.合约简称
            ids[code] = row.合约交易代码
    return {code: (min(days), max(days), ids[code], names[code]) for code, days in found.items()}


def step_contracts(trading_days: list[str]) -> None:
    span = first_last_dates()
    listed = retry("listed", lambda: ak.option_current_day_sse())
    listed["合约编码"] = listed["合约编码"].map(norm_code)
    listed_by_code = {}
    for prefix in BAR_PREFIXES:
        part = listed[listed["标的券名称及代码"].astype(str).str.contains(prefix)]
        for _, row in part.iterrows():
            listed_by_code[row["合约编码"]] = row
    next_day = {}
    for current, nxt in zip(trading_days, trading_days[1:]):
        next_day[current] = nxt
    rows = []
    for code, (first, last, contract_id, short_name) in sorted(span.items(), key=lambda item: item[1][2]):
        parsed = parse_contract(contract_id)
        if parsed is None:
            validation_log(f"合约交易代码无法解析，不写入合约表: {code} {contract_id}")
            continue
        official = listed_by_code.get(code)
        if official is not None:
            expiry = iso_date(official["到期日"])
            exercise = iso_date(official["期权行权日"])
            settlement = iso_date(official["行权交收日"])
            started = iso_date(official["开始日期"])
            option_type = official["类型"]
            strike = round(float(official["行权价"]), 3)
            status = "存续"
        else:
            expiry = last
            exercise = last
            settlement = next_day.get(last)
            if settlement is None:
                settlement = (datetime.strptime(last, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
            started = first
            option_type = parsed["类型"]
            strike = parsed["行权价"]
            status = "已到期"
            calendar_day = fourth_wednesday(parsed["到期月份"])
            if calendar_day != expiry:
                validation_log(f"{code} 到期日 {expiry} 与第四个星期三 {calendar_day} 不一致，保留最后交易日")
        underlying = parsed["标的代码"]
        rows.append(
            {
                "合约编码": code,
                "合约交易代码": contract_id,
                "合约简称": short_name,
                "标的代码": underlying,
                "标的名称": NAMES[underlying][0],
                "期权品种": NAMES[underlying][1],
                "类型": option_type,
                "行权价": strike,
                "到期月份": parsed["到期月份"],
                "合约单位": 10000,
                "期权行权日": exercise,
                "行权交收日": settlement,
                "到期日": expiry,
                "开始日期": started,
                "存续状态": status,
            }
        )
    contracts = pd.DataFrame(rows, columns=CONTRACT_COLUMNS)
    for prefix in BAR_PREFIXES:
        part = contracts[contracts["标的代码"] == prefix].sort_values(["到期月份", "类型", "行权价", "合约编码"])
        part.to_csv(ROOT / prefix / "contracts.csv", index=False, encoding="utf-8-sig")
        log(f"{prefix} contracts {len(part)} 存续 {(part['存续状态'] == '存续').sum()}")


def numeric_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    return frame


def validate(trading_days: list[str]) -> list[str]:
    problems: list[str] = []
    trading = set(trading_days)
    zero_counts: dict[str, dict[str, int]] = {}
    for prefix in PREFIXES:
        greeks = numeric_frame(ROOT / prefix / "greeks.csv")
        stats = numeric_frame(ROOT / prefix / "daily_stats.csv")
        duplicate_greeks = int(greeks.duplicated(["交易日", "合约编码"]).sum())
        if duplicate_greeks:
            problems.append(f"{prefix} 风险指标主键重复 {duplicate_greeks}")
        zero = greeks[pd.to_numeric(greeks["隐含波动率"], errors="coerce").fillna(0) == 0]
        zero_counts[prefix] = zero.groupby("交易日").size().astype(int).to_dict()
        stats_qty = pd.to_numeric(stats["合约数量"], errors="coerce") if "合约数量" in stats.columns else pd.Series(dtype=float)
        greek_counts = greeks.groupby("交易日")["合约编码"].nunique()
        if "交易日" in stats.columns:
            stats = stats.copy()
            stats["合约数量数值"] = stats_qty
            for _, row in stats.iterrows():
                day = str(row["交易日"])[:10]
                qty = row["合约数量数值"]
                if pd.isna(qty):
                    continue
                got = int(greek_counts.get(day, 0))
                if qty and abs(got - qty) / float(qty) > 0.05:
                    validation_log(f"{day} {prefix} 希腊字母合约数 {got} 与日统计合约数量 {int(qty)} 相差超过 5%")
        pair_missing = 0
        for day, part in greeks.groupby("交易日"):
            seen: dict[tuple, set[str]] = {}
            for contract_id in part["合约交易代码"].astype(str):
                parsed = parse_contract(contract_id)
                if parsed is None:
                    continue
                key = (parsed["到期月份"], parsed["行权价"])
                seen.setdefault(key, set()).add(parsed["类型"])
            for types in seen.values():
                if types != {"认购", "认沽"}:
                    pair_missing += 1
        if pair_missing:
            validation_log(f"{prefix} 认购认沽缺边 {pair_missing} 组，已保留单边")
        if prefix in BAR_PREFIXES:
            bars = numeric_frame(ROOT / prefix / "daily_bars.csv")
            duplicate_bars = int(bars.duplicated(["合约编码", "日期"]).sum())
            if duplicate_bars:
                problems.append(f"{prefix} 日线主键重复 {duplicate_bars}")
            outside = sorted(set(bars["日期"].astype(str)) - trading)
            if outside:
                problems.append(f"{prefix} 日线日期不在交易日里，例如 {outside[:5]}")
            bad_price = 0
            for row in bars.itertuples(index=False):
                high, low, open_, close = row.最高, row.最低, row.开盘, row.收盘
                if high + 1e-9 < max(open_, close, low) or low - 1e-9 > min(open_, close, high):
                    bad_price += 1
                    if bad_price <= 20:
                        validation_log(f"日线价格关系异常 {row.合约编码} {row.日期}")
            if bad_price:
                validation_log(f"{prefix} 日线价格关系异常 {bad_price} 行，已保留")
    both = {}
    for prefix in ("588000", "588080"):
        underlying = numeric_frame(ROOT / prefix / "underlying_daily.csv")
        both[prefix] = set(underlying["日期"].astype(str))
    missing_pair = sorted(set(trading_days) - (both["588000"] & both["588080"]))
    if missing_pair:
        validation_log(f"策略 8 波动率差跳过 {len(missing_pair)} 天，两只 ETF 收盘不齐")
    sample_problems = compare_sample()
    problems.extend(sample_problems)
    (ROOT / "progress" / "zero_iv.json").write_text(json.dumps(zero_counts, ensure_ascii=False), encoding="utf-8")
    return problems


def compare_sample() -> list[str]:
    problems = []
    new_greeks = numeric_frame(ROOT / "588000" / "greeks.csv")
    new_greeks = new_greeks[(new_greeks["交易日"] >= SAMPLE_START) & (new_greeks["交易日"] <= SAMPLE_END)]
    old_greeks = numeric_frame(SAMPLE / "greeks.csv")
    old_greeks["合约编码"] = old_greeks["合约编码"].map(norm_code)
    new_codes = set(new_greeks["合约编码"].map(norm_code))
    old_codes = set(old_greeks["合约编码"].map(norm_code))
    if new_codes != old_codes:
        problems.append(
            f"样本窗口合约编码不一致 新有旧无 {sorted(new_codes - old_codes)[:8]} 旧有新无 {sorted(old_codes - new_codes)[:8]}"
        )
    new_counts = new_greeks.groupby("交易日").size()
    old_counts = old_greeks.groupby("交易日").size()
    for day in sorted(set(new_counts.index) | set(old_counts.index)):
        if int(new_counts.get(day, 0)) != int(old_counts.get(day, 0)):
            problems.append(f"{day} 希腊字母行数 新 {int(new_counts.get(day, 0))} 样本 {int(old_counts.get(day, 0))}")
    new_stats = numeric_frame(ROOT / "588000" / "daily_stats.csv")
    old_stats = numeric_frame(SAMPLE / "daily_stats.csv")
    new_stats["交易日"] = new_stats["交易日"].astype(str).str[:10]
    old_stats["交易日"] = old_stats["交易日"].astype(str).str[:10]
    new_stats = new_stats[(new_stats["交易日"] >= SAMPLE_START) & (new_stats["交易日"] <= SAMPLE_END)]
    if len(new_stats) != len(old_stats):
        problems.append(f"样本窗口日统计行数 新 {len(new_stats)} 样本 {len(old_stats)}")
    merged_stats = old_stats.merge(new_stats, on="交易日", suffixes=("_old", "_new"))
    for column in ("总成交量", "未平仓合约总数"):
        if f"{column}_old" in merged_stats.columns:
            gap = pd.to_numeric(merged_stats[f"{column}_old"], errors="coerce") - pd.to_numeric(merged_stats[f"{column}_new"], errors="coerce")
            bad = merged_stats.loc[gap.fillna(0).abs() > 0, "交易日"]
            if len(bad):
                problems.append(f"日统计 {column} 与样本不一致，例如 {bad.head(3).tolist()}")
    new_bars = numeric_frame(ROOT / "588000" / "daily_bars.csv")
    old_bars = numeric_frame(SAMPLE / "daily_bars.csv")
    new_bars["合约编码"] = new_bars["合约编码"].map(norm_code)
    old_bars["合约编码"] = old_bars["合约编码"].map(norm_code)
    new_bars = new_bars[(new_bars["日期"] >= SAMPLE_START) & (new_bars["日期"] <= SAMPLE_END)]
    compared = old_bars.merge(new_bars, on=["合约编码", "日期"], suffixes=("_old", "_new"))
    if compared.empty:
        problems.append("样本窗口没有可对照的日线收盘价")
    else:
        gap = pd.to_numeric(compared["收盘_old"], errors="coerce") - pd.to_numeric(compared["收盘_new"], errors="coerce")
        bad = compared.loc[gap.abs() > 0.00011, ["合约编码", "日期"]]
        if len(bad):
            problems.append(f"收盘价与样本不一致 {len(bad)} 行，例如 {bad.head(3).to_dict(orient='records')}")
        missing = len(old_bars) - len(compared)
        if missing:
            problems.append(f"样本日线有 {missing} 行在新库中没有对应收盘")
    if problems:
        for item in problems:
            validation_log("校验失败 " + item)
    else:
        validation_log("样本窗口 2026-10-28 至 2026-11-27 的 588000 与 temp/hx_kc50_option 一致")
    return problems


def write_meta(trading_days: list[str], problems: list[str]) -> None:
    counts = {}
    sources = {}
    for prefix in PREFIXES:
        counts[prefix] = {}
        for name in ("greeks.csv", "daily_stats.csv", "underlying_daily.csv", "daily_bars.csv", "contracts.csv"):
            path = ROOT / prefix / name
            if path.exists():
                counts[prefix][name] = sum(1 for _ in path.open(encoding="utf-8-sig")) - 1
    for prefix in BAR_PREFIXES:
        bars = numeric_frame(ROOT / prefix / "daily_bars.csv")
        sources[prefix] = bars["source"].value_counts().to_dict()
    zero_path = ROOT / "progress" / "zero_iv.json"
    zero = json.loads(zero_path.read_text(encoding="utf-8")) if zero_path.exists() else {}
    zero_totals = {prefix: int(sum(days.values())) for prefix, days in zero.items()}
    meta = {
        "window": {"start": trading_days[0], "end": trading_days[-1]},
        "trading_days": len(trading_days),
        "collected_at": datetime.now(SHANGHAI).isoformat(timespec="seconds"),
        "counts": counts,
        "bar_sources": sources,
        "sina_volume_column": (ROOT / "progress" / "sina_volume_column.txt").read_text(encoding="utf-8").strip()
        if (ROOT / "progress" / "sina_volume_column.txt").exists()
        else "",
        "zero_iv_rows": zero_totals,
        "failures": problems,
        "sample_check": "passed" if not problems else "failed",
        "notes": [
            "成交额：合约日线为元，日统计为万元，ETF 日线为源接口原单位。",
            "隐含波动率为 0 的行保留。",
            "平价计算未扣分红和融资。",
            "510050、510300、510500 没有合约日线。",
        ],
    }
    (ROOT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "progress").mkdir(parents=True, exist_ok=True)
    for prefix in PREFIXES:
        (ROOT / prefix).mkdir(parents=True, exist_ok=True)
    stop = end_date()
    dates = step_etf(stop)
    step_official(dates)
    write_greeks_and_stats()
    step_bars(set(dates))
    step_contracts(dates)
    problems = validate(dates)
    write_meta(dates, problems)
    if problems:
        raise SystemExit(f"校验未通过 {len(problems)} 项，已停止增量。详见 data/sse_option_daily/validation.log")
    log("校验通过。终点已是运行日的前一个交易日，没有更晚的交易日需要增量。")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        validation_log(traceback.format_exc())
        raise
