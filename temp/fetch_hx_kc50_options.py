#!/usr/bin/env python3
"""Collect about one month of 华夏科创50ETF期权 (underlying 588000) into temp/."""

from __future__ import annotations

import calendar
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import pandas as pd
import requests

UNDERLYING = "588000"
PRODUCT = "华夏科创50ETF期权"
UNDERLYING_NAME = "华夏上证科创板50ETF"
START = "20261028"
END = "20261127"
OUT_DIR = Path("/home/huangtuo/option/temp/hx_kc50_option")
CONTRACT_RE = re.compile(r"^(588000)([CP])(\d{4})M(\d+)$")
SSE_DAYK = "https://yunhq.sse.com.cn:32042/v1/sho/dayk/{code}"


def trading_dates() -> list[str]:
    etf = ak.fund_etf_hist_em(
        symbol=UNDERLYING,
        period="daily",
        start_date=START,
        end_date=END,
        adjust="",
    )
    dates = pd.to_datetime(etf["日期"]).dt.strftime("%Y%m%d").tolist()
    if not dates:
        raise RuntimeError("no trading dates in window")
    return dates


def fetch_greeks(date: str) -> pd.DataFrame:
    last_err = None
    for attempt in range(4):
        try:
            df = ak.option_risk_indicator_sse(date=date)
            sub = df[df["CONTRACT_ID"].astype(str).str.startswith(UNDERLYING)].copy()
            if sub.empty:
                raise RuntimeError(f"no {UNDERLYING} greeks on {date}")
            return sub
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"greeks {date}: {last_err}")


def fetch_stats(date: str) -> pd.DataFrame:
    last_err = None
    for attempt in range(4):
        try:
            df = ak.option_daily_stats_sse(date=date)
            sub = df[df["合约标的代码"].astype(str) == UNDERLYING].copy()
            if sub.empty:
                raise RuntimeError(f"no stats on {date}")
            return sub
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"stats {date}: {last_err}")


def parse_contract_id(contract_id: str) -> dict:
    match = CONTRACT_RE.match(contract_id or "")
    if not match:
        return {}
    yymm = match.group(3)
    return {
        "标的代码": match.group(1),
        "类型": "认购" if match.group(2) == "C" else "认沽",
        "到期月份": f"{2000 + int(yymm[:2]):04d}{yymm[2:]}",
        "行权价": int(match.group(4)) / 1000,
    }


def fetch_dayk(session: requests.Session, code: str) -> tuple[str, list, str | None]:
    last_err = None
    for attempt in range(4):
        try:
            response = session.get(
                SSE_DAYK.format(code=code),
                params={"begin": "0", "end": "-1"},
                timeout=20,
            )
            if response.status_code == 404:
                return code, [], None
            response.raise_for_status()
            payload = response.json()
            return code, payload.get("kline") or [], None
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.4 * (attempt + 1))
    return code, [], str(last_err)


def iso_date(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).split(".")[0].strip()
    if not text or text.lower() == "nan":
        return None
    if len(text) == 8 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    return text


def fourth_wednesday(yyyymm: str) -> str:
    year = int(yyyymm[:4])
    month = int(yyyymm[4:6])
    wednesdays = [
        day
        for day in range(1, calendar.monthrange(year, month)[1] + 1)
        if datetime(year, month, day).weekday() == 2
    ]
    expiry = datetime(year, month, wednesdays[3])
    return expiry.strftime("%Y-%m-%d")


def bars_from_kline(code: str, contract_id: str, kline: list) -> list[dict]:
    rows = []
    prev_close = None
    for item in kline:
        date_text = f"{int(item[0]):08d}"
        open_, high, low, close = map(float, item[1:5])
        volume = int(item[5])
        amount = float(item[6])
        change = None if prev_close in (None, 0) else close - prev_close
        pct = None if change is None else change / prev_close * 100
        amplitude = None if prev_close in (None, 0) else (high - low) / prev_close * 100
        if START <= date_text <= END:
            rows.append(
                {
                    "合约编码": code,
                    "合约交易代码": contract_id,
                    "日期": f"{date_text[:4]}-{date_text[4:6]}-{date_text[6:8]}",
                    "开盘": open_,
                    "最高": high,
                    "最低": low,
                    "收盘": close,
                    "成交量": volume,
                    "成交额": amount,
                    "涨跌额": None if change is None else round(change, 6),
                    "涨跌幅": None if pct is None else round(pct, 4),
                    "振幅": None if amplitude is None else round(amplitude, 4),
                }
            )
        prev_close = close
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dates = trading_dates()
    print(f"trading days {len(dates)}: {dates[0]} -> {dates[-1]}")

    greeks_frames = []
    stats_frames = []
    for date in dates:
        greeks_frames.append(fetch_greeks(date))
        stats_frames.append(fetch_stats(date))
        print(f"official {date} greeks {len(greeks_frames[-1])} stats {len(stats_frames[-1])}")

    greeks = pd.concat(greeks_frames, ignore_index=True)
    greeks = greeks.rename(
        columns={
            "TRADE_DATE": "交易日",
            "SECURITY_ID": "合约编码",
            "CONTRACT_ID": "合约交易代码",
            "CONTRACT_SYMBOL": "合约简称",
            "DELTA_VALUE": "Delta",
            "THETA_VALUE": "Theta",
            "GAMMA_VALUE": "Gamma",
            "VEGA_VALUE": "Vega",
            "RHO_VALUE": "Rho",
            "IMPLC_VOLATLTY": "隐含波动率",
        }
    )
    greeks["合约编码"] = greeks["合约编码"].astype(str)
    greeks["交易日"] = pd.to_datetime(greeks["交易日"]).dt.strftime("%Y-%m-%d")

    listed = ak.option_current_day_sse()
    listed = listed[listed["标的券名称及代码"].astype(str).str.contains(UNDERLYING)].copy()
    listed["合约编码"] = listed["合约编码"].astype(str)

    latest_name = (
        greeks.sort_values("交易日")
        .groupby("合约编码", as_index=False)
        .tail(1)[["合约编码", "合约交易代码", "合约简称"]]
    )
    id_by_code = dict(zip(latest_name["合约编码"], latest_name["合约交易代码"]))
    name_by_code = dict(zip(latest_name["合约编码"], latest_name["合约简称"]))
    for _, row in listed.iterrows():
        id_by_code[row["合约编码"]] = row["合约交易代码"]
        name_by_code[row["合约编码"]] = row["合约简称"]

    codes = sorted(set(id_by_code))
    print(f"contracts {len(codes)} listed_now {len(listed)} seen_in_window {greeks['合约编码'].nunique()}")

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://www.sse.com.cn/",
        }
    )
    bars: list[dict] = []
    failures: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_dayk, session, code): code for code in codes}
        done = 0
        for future in as_completed(futures):
            code, kline, err = future.result()
            done += 1
            if err:
                failures[code] = err
            else:
                bars.extend(bars_from_kline(code, id_by_code.get(code, ""), kline))
            if done % 40 == 0 or done == len(codes):
                print(f"dayk {done}/{len(codes)} bars {len(bars)} failures {len(failures)}")

    bar_df = pd.DataFrame(bars)
    if not bar_df.empty:
        bar_df = bar_df.sort_values(["合约编码", "日期"]).reset_index(drop=True)

    listed_codes = set(listed["合约编码"])
    contract_rows = []
    listed_idx = listed.set_index("合约编码")
    for code in codes:
        contract_id = id_by_code[code]
        parsed = parse_contract_id(contract_id)
        official = listed_idx.loc[code] if code in listed_idx.index else None
        if isinstance(official, pd.DataFrame):
            official = official.iloc[-1]
        expiry = None if official is None else iso_date(official["到期日"])
        exercise = None if official is None else iso_date(official["期权行权日"])
        settlement = None if official is None else iso_date(official["行权交收日"])
        if expiry is None and parsed.get("到期月份"):
            expiry = fourth_wednesday(parsed["到期月份"])
            exercise = exercise or expiry
            settlement = settlement or (
                datetime.strptime(expiry, "%Y-%m-%d") + timedelta(days=1)
            ).strftime("%Y-%m-%d")
        contract_rows.append(
            {
                "合约编码": code,
                "合约交易代码": contract_id,
                "合约简称": name_by_code.get(code, ""),
                "标的代码": UNDERLYING,
                "标的名称": UNDERLYING_NAME,
                "期权品种": PRODUCT,
                "类型": None if official is None else official["类型"],
                "行权价": None if official is None else float(official["行权价"]),
                "到期月份": parsed.get("到期月份"),
                "合约单位": None if official is None else int(official["合约单位"]),
                "期权行权日": exercise,
                "行权交收日": settlement,
                "到期日": expiry,
                "开始日期": None if official is None else iso_date(official["开始日期"]),
                "存续状态": "存续" if code in listed_codes else "已到期",
            }
        )
    contract_df = pd.DataFrame(contract_rows)
    for col in ("类型", "行权价", "合约单位"):
        missing = contract_df[col].isna()
        if col == "类型":
            contract_df.loc[missing, col] = contract_df.loc[missing, "合约交易代码"].map(
                lambda x: parse_contract_id(x).get("类型")
            )
        elif col == "行权价":
            contract_df.loc[missing, col] = contract_df.loc[missing, "合约交易代码"].map(
                lambda x: parse_contract_id(x).get("行权价")
            )
        else:
            contract_df.loc[missing, "合约单位"] = 10000
    contract_df["合约单位"] = contract_df["合约单位"].astype(int)
    contract_df["行权价"] = contract_df["行权价"].map(lambda x: round(float(x), 3))
    contract_df = contract_df.sort_values(["到期月份", "类型", "行权价", "合约编码"]).reset_index(drop=True)

    etf = ak.fund_etf_hist_em(
        symbol=UNDERLYING,
        period="daily",
        start_date=START,
        end_date=END,
        adjust="",
    )
    etf.insert(0, "代码", UNDERLYING)
    etf.insert(1, "名称", UNDERLYING_NAME)
    etf["日期"] = pd.to_datetime(etf["日期"]).dt.strftime("%Y-%m-%d")

    stats = pd.concat(stats_frames, ignore_index=True)
    stats["交易日"] = pd.to_datetime(stats["交易日"]).dt.strftime("%Y-%m-%d")

    contract_df.to_csv(OUT_DIR / "contracts.csv", index=False, encoding="utf-8-sig")
    bar_df.to_csv(OUT_DIR / "daily_bars.csv", index=False, encoding="utf-8-sig")
    greeks.to_csv(OUT_DIR / "greeks.csv", index=False, encoding="utf-8-sig")
    etf.to_csv(OUT_DIR / "underlying_daily.csv", index=False, encoding="utf-8-sig")
    stats.to_csv(OUT_DIR / "daily_stats.csv", index=False, encoding="utf-8-sig")

    meta = {
        "product": PRODUCT,
        "underlying": UNDERLYING,
        "underlying_name": UNDERLYING_NAME,
        "window": {"start": "2026-10-28", "end": "2026-11-27"},
        "trading_days": [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in dates],
        "collected_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "counts": {
            "contracts": int(len(contract_df)),
            "listed_now": int((contract_df["存续状态"] == "存续").sum()),
            "expired_in_window": int((contract_df["存续状态"] == "已到期").sum()),
            "daily_bar_rows": int(len(bar_df)),
            "greek_rows": int(len(greeks)),
            "underlying_rows": int(len(etf)),
            "stats_rows": int(len(stats)),
            "dayk_failures": failures,
        },
        "sources": {
            "contracts": "上海证券交易所当日合约披露，并补入窗口内风险指标里出现过、现已到期的合约。已到期合约的行权日按该月第四个星期三补齐，与存续合约的交易所日期一致",
            "daily_bars": "上海证券交易所云行情 dayk。成交量单位为张，成交额单位为元。涨跌额、涨跌幅、振幅用前收盘计算",
            "greeks": "上海证券交易所期权风险指标",
            "underlying_daily": "东方财富 ETF 日线，不复权",
            "daily_stats": "上海证券交易所股票期权每日统计，仅 588000",
        },
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
