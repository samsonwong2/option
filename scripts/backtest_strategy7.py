#!/usr/bin/env python3
"""Daily study of strategy 7 on 588000.

The rules that need circuit-breaker times, option settlement prices, or
constituent limit weights are not computed. See docs/07 and docs/09.
"""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/huangtuo/option")
SRC = ROOT / "data/sse_option_daily/588000/underlying_daily.csv"
OUT_CSV = ROOT / "data/studies/s7_barrier_daily.csv"
OUT_JSON = ROOT / "data/studies/s7_barrier_summary.json"

ANNUAL_DAYS = 242
HEALTH_WARN = 0.03
HEALTH_FLAT = 0.01
HEALTH_TREND = 0.04
YUAN_WARN = 0.05
VR_TREND = 1.15
VR_RANGE = 0.85
EXTREME_WINDOW = 20
VR_WINDOW = 20
GAP_WINDOW = 120
INTEGER_STEP = 0.5


def round_tick(price: float) -> float:
    return float(Decimal(str(price)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def sample_var(values: np.ndarray) -> float:
    if len(values) < 2:
        return np.nan
    return float(np.var(values, ddof=1))


def variance_ratio(daily_log: np.ndarray) -> float:
    """var(overlapping 5-day log returns) / (5 * var(1-day log returns)).

    Both pieces use the same 20 daily log returns. That window contains
    16 overlapping 5-day sums.
    """
    var1 = sample_var(daily_log)
    if not np.isfinite(var1) or var1 <= 0:
        return np.nan
    fives = np.array([daily_log[i : i + 5].sum() for i in range(len(daily_log) - 4)])
    var5 = sample_var(fives)
    return var5 / (5.0 * var1)


def ann_vols(daily_log: np.ndarray) -> tuple[float, float]:
    """Annualized close-to-close vol, demeaned and zero-mean, in percent points."""
    if len(daily_log) < 2:
        return np.nan, np.nan
    demeaned = float(np.std(daily_log, ddof=1) * np.sqrt(ANNUAL_DAYS) * 100)
    zero_mean = float(np.sqrt(np.mean(daily_log**2)) * np.sqrt(ANNUAL_DAYS) * 100)
    return demeaned, zero_mean


def quantile_summary(series: pd.Series) -> dict:
    s = series.dropna()
    if s.empty:
        return {"n": 0}
    return {
        "n": int(s.shape[0]),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "p90": float(s.quantile(0.90)),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
    }


def load() -> pd.DataFrame:
    df = pd.read_csv(SRC, parse_dates=["日期"])
    for col in ("开盘", "收盘", "最高", "最低"):
        df[col] = pd.to_numeric(df[col])
    df = df.sort_values("日期").reset_index(drop=True)
    df["前收"] = df["收盘"].shift(1)
    df["日对数收益"] = np.log(df["收盘"] / df["前收"])
    df["隔夜收益"] = df["开盘"] / df["前收"] - 1.0
    df["日内收益"] = df["收盘"] / df["开盘"] - 1.0
    return df


def build(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    close = df["收盘"].to_numpy()
    open_ = df["开盘"].to_numpy()
    high = df["最高"].to_numpy()
    low = df["最低"].to_numpy()
    logret = df["日对数收益"].to_numpy()
    gap = df["隔夜收益"].to_numpy()
    dates = df["日期"].to_numpy()

    for i in range(len(df)):
        if i < VR_WINDOW + 1 or not np.isfinite(logret[i - VR_WINDOW : i]).all():
            continue
        prev = float(close[i - 1])
        spot = float(open_[i])
        limit_up = round_tick(prev * 1.20)
        limit_dn = round_tick(prev * 0.80)
        prior_high = float(high[i - EXTREME_WINDOW : i].max())
        prior_low = float(low[i - EXTREME_WINDOW : i].min())
        window = logret[i - VR_WINDOW : i]
        vr = variance_ratio(window)
        drift = float(window[-5:].sum())
        vol_de, vol_zero = ann_vols(window)
        daily_sigma = float(np.std(window, ddof=1))
        scaled = max(HEALTH_FLAT, 1.5 * daily_sigma)

        hist_gaps = gap[max(1, i - GAP_WINDOW + 1) : i + 1]
        hist_gaps = hist_gaps[np.isfinite(hist_gaps)]
        gap_p95 = float(np.quantile(np.abs(hist_gaps), 0.95)) if len(hist_gaps) >= GAP_WINDOW else np.nan

        trend_up = np.isfinite(vr) and vr > VR_TREND and drift > 0
        trend_dn = np.isfinite(vr) and vr > VR_TREND and drift < 0

        barriers = [
            ("涨停", limit_up, True, False),
            ("跌停", limit_dn, False, False),
            ("20日高", prior_high, prior_high >= spot, True),
            ("20日低", prior_low, prior_low >= spot, True),
        ]
        level = INTEGER_STEP
        while level < spot + 0.5:
            if level > spot - 0.5:
                barriers.append((f"整数{level:.2f}", level, level >= spot, True))
            level = round(level + INTEGER_STEP, 2)

        fired = []
        fired_scaled = []
        severe = []
        for name, level_px, is_up, yuan_rule in barriers:
            dist = abs(spot - level_px)
            health = dist / spot
            thresh = HEALTH_WARN
            if (is_up and trend_up) or ((not is_up) and trend_dn):
                thresh = HEALTH_TREND
            hit = health < thresh or (yuan_rule and dist < YUAN_WARN)
            hit_scaled = health < scaled or (yuan_rule and dist < YUAN_WARN)
            if hit:
                fired.append(name)
            if hit_scaled:
                fired_scaled.append(name)
            at_limit = name == "涨停" and spot >= limit_up - 1e-9
            at_limit = at_limit or (name == "跌停" and spot <= limit_dn + 1e-9)
            if health < HEALTH_FLAT or at_limit:
                severe.append(name)

        next_gap = np.nan
        if i + 1 < len(df):
            next_gap = float(open_[i + 1] / close[i] - 1.0)

        up_room_high = (limit_up - float(high[i])) / float(high[i])
        dn_room_low = (float(low[i]) - limit_dn) / float(low[i])
        touched_up = float(high[i]) >= limit_up - 1e-9
        touched_dn = float(low[i]) <= limit_dn + 1e-9
        close_health_up = abs(limit_up - float(close[i])) / float(close[i])
        close_health_dn = abs(float(close[i]) - limit_dn) / float(close[i])

        def side_flag(names: list[str], up: bool) -> bool:
            for name in names:
                if name == "涨停" and up:
                    return True
                if name == "跌停" and not up:
                    return True
                if name == "20日高" and up:
                    return True
                if name == "20日低" and not up:
                    return True
                if name.startswith("整数"):
                    level_px = float(name.replace("整数", ""))
                    if (level_px >= spot) == up:
                        return True
            return False

        rows.append(
            {
                "日期": pd.Timestamp(dates[i]).strftime("%Y-%m-%d"),
                "年": int(pd.Timestamp(dates[i]).year),
                "月": pd.Timestamp(dates[i]).strftime("%Y-%m"),
                "开盘": spot,
                "最高": float(high[i]),
                "最低": float(low[i]),
                "收盘": float(close[i]),
                "前收": prev,
                "涨停价": limit_up,
                "跌停价": limit_dn,
                "20日高": prior_high,
                "20日低": prior_low,
                "方差比": vr,
                "五日漂移": drift,
                "趋势上调": bool(trend_up or trend_dn),
                "年化波动_去均值": vol_de,
                "年化波动_零均值": vol_zero,
                "缩放警告": scaled,
                "隔夜95分位": gap_p95,
                "开盘警告": bool(fired),
                "开盘原因": "|".join(fired),
                "缩放后警告": bool(fired_scaled),
                "严重": bool(severe),
                "严重原因": "|".join(severe),
                "警告含涨停": "涨停" in fired,
                "警告含跌停": "跌停" in fired,
                "警告含极值": any(x.startswith("20日") for x in fired),
                "警告含整数": any(x.startswith("整数") for x in fired),
                "仅极值或整数": bool(fired) and "涨停" not in fired and "跌停" not in fired,
                "上侧警告": side_flag(fired, True),
                "下侧警告": side_flag(fired, False),
                "上侧偏离": float(high[i] / spot - 1.0),
                "下侧偏离": float(spot / low[i] - 1.0) if low[i] else np.nan,
                "日内收益": float(close[i] / spot - 1.0),
                "触涨停": touched_up,
                "触跌停": touched_dn,
                "收盘健康_涨停": close_health_up,
                "收盘健康_跌停": close_health_dn,
                "最高离涨停": up_room_high,
                "最低离跌停": dn_room_low,
                "下一隔夜": next_gap,
            }
        )
    return pd.DataFrame(rows)


def group_gap(panel: pd.DataFrame, mask: pd.Series) -> dict:
    part = panel.loc[mask, "下一隔夜"].dropna()
    out = quantile_summary(part.abs())
    if out["n"] == 0:
        return out
    known = panel.loc[mask].dropna(subset=["下一隔夜", "隔夜95分位"])
    out["超过120日95分位占比"] = float((known["下一隔夜"].abs() > known["隔夜95分位"]).mean()) if len(known) else np.nan
    out["超过120日95分位样本"] = int(len(known))
    out["当日触板占比"] = float((panel.loc[mask, "触涨停"] | panel.loc[mask, "触跌停"]).mean())
    return out


def summarize(panel: pd.DataFrame, raw: pd.DataFrame) -> dict:
    logret = raw["日对数收益"].dropna().to_numpy()
    full_de, full_zero = ann_vols(logret)
    overnight = np.log(raw["开盘"] / raw["前收"]).dropna().to_numpy()
    session = np.log(raw["收盘"] / raw["开盘"]).dropna().to_numpy()
    var_on = float(np.var(overnight, ddof=1))
    var_sess = float(np.var(session, ddof=1))

    close_room = np.minimum(panel["收盘健康_涨停"], panel["收盘健康_跌停"])
    path_room = np.minimum(panel["最高离涨停"], panel["最低离跌停"])

    def share(col: str) -> float:
        return float(panel[col].mean())

    months = []
    for month, part in panel.groupby("月"):
        warned = part[part["开盘警告"]].dropna(subset=["下一隔夜"])
        limit_warned = part[part["警告含涨停"] | part["警告含跌停"]]
        months.append(
            {
                "月": month,
                "交易日": int(len(part)),
                "开盘警告": int(part["开盘警告"].sum()),
                "涨跌停警告": int((part["警告含涨停"] | part["警告含跌停"]).sum()),
                "触板": int((part["触涨停"] | part["触跌停"]).sum()),
                "警告日下一隔夜绝对值中位数": float(warned["下一隔夜"].abs().median()) if len(warned) else None,
                "警告日超过95分位": int((warned["下一隔夜"].abs() > warned["隔夜95分位"]).sum()) if len(warned) else 0,
                "涨跌停警告日": limit_warned["日期"].tolist(),
            }
        )

    touches = panel.loc[panel["触涨停"] | panel["触跌停"], [
        "日期", "开盘", "最高", "最低", "收盘", "前收", "涨停价", "跌停价", "开盘警告", "开盘原因", "下一隔夜"
    ]]

    near = panel.loc[(path_room < HEALTH_WARN) | panel["触涨停"] | panel["触跌停"], [
        "日期", "开盘", "最高", "最低", "收盘", "涨停价", "跌停价", "最高离涨停", "最低离跌停",
        "开盘警告", "警告含涨停", "警告含跌停", "下一隔夜", "方差比"
    ]]

    years = []
    for year, part in panel.groupby("年"):
        years.append(
            {
                "年": int(year),
                "交易日": int(len(part)),
                "开盘警告占比": float(part["开盘警告"].mean()),
                "极值占比": float(part["警告含极值"].mean()),
                "整数占比": float(part["警告含整数"].mean()),
                "涨跌停警告占比": float((part["警告含涨停"] | part["警告含跌停"]).mean()),
                "严重占比": float(part["严重"].mean()),
                "触板天数": int((part["触涨停"] | part["触跌停"]).sum()),
                "年化波动中位数": float(part["年化波动_去均值"].median()),
                "两种波动率差的中位数": float((part["年化波动_去均值"] - part["年化波动_零均值"]).abs().median()),
            }
        )

    quiet = ~panel["开盘警告"]
    return {
        "样本": {
            "标的": "588000",
            "行情起点": raw["日期"].iloc[0].strftime("%Y-%m-%d"),
            "行情终点": raw["日期"].iloc[-1].strftime("%Y-%m-%d"),
            "行情行数": int(len(raw)),
            "可计算起点": panel["日期"].iloc[0],
            "可计算终点": panel["日期"].iloc[-1],
            "可计算行数": int(len(panel)),
            "有下一隔夜的行数": int(panel["下一隔夜"].notna().sum()),
        },
        "全样本波动": {
            "收盘到收盘_去均值": full_de,
            "收盘到收盘_零均值": full_zero,
            "两者相差点数": abs(full_de - full_zero),
            "隔夜方差": var_on,
            "开盘到收盘方差": var_sess,
            "隔夜方差占比": var_on / (var_on + var_sess),
            "对应1.5倍单日波幅": 1.5 * (full_de / 100) / np.sqrt(ANNUAL_DAYS),
            "20日去均值波动的中位数": float(panel["年化波动_去均值"].median()),
            "20日波动离开30个点超过5点的占比": float((panel["年化波动_去均值"] - 30).abs().gt(5).mean()),
            "缩放警告中位数": float(panel["缩放警告"].median()),
            "两种20日波动相差超过3点的占比": float(
                (panel["年化波动_去均值"] - panel["年化波动_零均值"]).abs().gt(3).mean()
            ),
        },
        "方差比": {
            "中位数": float(panel["方差比"].median()),
            "高于1.15占比": float((panel["方差比"] > VR_TREND).mean()),
            "低于0.85占比": float((panel["方差比"] < VR_RANGE).mean()),
            "触发上调占比": share("趋势上调"),
        },
        "开盘警告构成": {
            "任一警告": share("开盘警告"),
            "天数": int(panel["开盘警告"].sum()),
            "含20日极值": share("警告含极值"),
            "含整数关口": share("警告含整数"),
            "含涨停或跌停": float((panel["警告含涨停"] | panel["警告含跌停"]).mean()),
            "涨跌停警告天数": int((panel["警告含涨停"] | panel["警告含跌停"]).sum()),
            "仅极值或整数": share("仅极值或整数"),
            "严重": share("严重"),
            "严重天数": int(panel["严重"].sum()),
            "缩放规则警告占比": share("缩放后警告"),
            "固定规则有警告而缩放规则没有的占比": float((panel["开盘警告"] & ~panel["缩放后警告"]).mean()),
            "缩放规则有警告而固定规则没有的占比": float((~panel["开盘警告"] & panel["缩放后警告"]).mean()),
        },
        "收盘离涨跌停": quantile_summary(close_room),
        "路径最近离涨跌停": quantile_summary(path_room),
        "收盘健康低于3%的天数": int((close_room < HEALTH_WARN).sum()),
        "路径健康低于3%的天数": int((path_room < HEALTH_WARN).sum()),
        "触板天数": int((panel["触涨停"] | panel["触跌停"]).sum()),
        "触涨停天数": int(panel["触涨停"].sum()),
        "触跌停天数": int(panel["触跌停"].sum()),
        "下一隔夜_开盘警告": group_gap(panel, panel["开盘警告"]),
        "下一隔夜_无开盘警告": group_gap(panel, quiet),
        "下一隔夜_涨跌停警告": group_gap(panel, panel["警告含涨停"] | panel["警告含跌停"]),
        "下一隔夜_仅极值或整数": group_gap(panel, panel["仅极值或整数"]),
        "下一隔夜_严重": group_gap(panel, panel["严重"]),
        "分年": years,
        "分月": months,
        "触板明细": touches.to_dict(orient="records"),
        "路径进入3%明细": near.to_dict(orient="records"),
    }


def main() -> None:
    raw = load()
    panel = build(raw)
    summary = summarize(panel, raw)
    summary["趋势上调新增警告天数"] = _count_upgrade_only(raw)
    summary["跳空对照"] = _gap_contrast(panel)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k not in ("分月", "触板明细", "路径进入3%明细")}, ensure_ascii=False, indent=2, default=str))
    print("--- touches ---")
    print(json.dumps(summary["触板明细"], ensure_ascii=False, indent=2, default=str))
    print("--- near 3% ---")
    print(json.dumps(summary["路径进入3%明细"], ensure_ascii=False, indent=2, default=str))
    print("upgrade_only", summary["趋势上调新增警告天数"])


def _gap_contrast(panel: pd.DataFrame) -> dict:
    """Next-open gaps after an open warning, including the far tail."""
    known = panel.dropna(subset=["下一隔夜"]).copy()
    known["绝对跳空"] = known["下一隔夜"].abs()
    tail_cut = float(known["绝对跳空"].quantile(0.95))
    tail = known[known["绝对跳空"] >= tail_cut]
    scored = known.dropna(subset=["隔夜95分位"])
    big = scored[scored["绝对跳空"] > scored["隔夜95分位"]]
    quiet = known.loc[~known["开盘警告"], "绝对跳空"]
    quiet_ex = quiet[quiet < 0.10]
    room = np.minimum(panel["最高离涨停"], panel["最低离跌停"])
    return {
        "有下一跳的天数": int(len(known)),
        "警告天数": int(known["开盘警告"].sum()),
        "无警告天数": int((~known["开盘警告"]).sum()),
        "样本绝对跳空95分位": tail_cut,
        "样本尾部天数": int(len(tail)),
        "尾部里开盘警告占比": float(tail["开盘警告"].mean()),
        "可与120日分位比较的天数": int(len(scored)),
        "超过120日分位的天数": int(len(big)),
        "超过者里开盘警告占比": float(big["开盘警告"].mean()) if len(big) else None,
        "可比较样本里开盘警告占比": float(scored["开盘警告"].mean()),
        "无警告去掉绝对跳空10%以上后的均方根": float(np.sqrt((quiet_ex**2).mean())),
        "无警告去掉后的天数": int(len(quiet_ex)),
        "路径离涨跌停的5%分位": float(np.quantile(room, 0.05)),
        "路径健康低于8%的天数": int((room < 0.08).sum()),
        "路径健康低于10%的天数": int((room < 0.10).sum()),
        "开盘到20日极值距离中位数": float(
            np.minimum((panel["20日高"] - panel["开盘"]).abs(), (panel["20日低"] - panel["开盘"]).abs()).median()
        ),
    }


def _count_upgrade_only(df: pd.DataFrame) -> int:
    close = df["收盘"].to_numpy()
    open_ = df["开盘"].to_numpy()
    high = df["最高"].to_numpy()
    low = df["最低"].to_numpy()
    logret = df["日对数收益"].to_numpy()
    count = 0
    for i in range(len(df)):
        if i < VR_WINDOW + 1 or not np.isfinite(logret[i - VR_WINDOW : i]).all():
            continue
        prev = float(close[i - 1])
        spot = float(open_[i])
        window = logret[i - VR_WINDOW : i]
        vr = variance_ratio(window)
        drift = float(window[-5:].sum())
        trend_up = np.isfinite(vr) and vr > VR_TREND and drift > 0
        trend_dn = np.isfinite(vr) and vr > VR_TREND and drift < 0
        if not (trend_up or trend_dn):
            continue
        prior_high = float(high[i - EXTREME_WINDOW : i].max())
        prior_low = float(low[i - EXTREME_WINDOW : i].min())
        barriers = [
            ("涨停", round_tick(prev * 1.20), True, False),
            ("跌停", round_tick(prev * 0.80), False, False),
            ("20日高", prior_high, prior_high >= spot, True),
            ("20日低", prior_low, prior_low >= spot, True),
        ]
        level = INTEGER_STEP
        while level < spot + 0.5:
            if level > spot - 0.5:
                barriers.append((f"整数{level:.2f}", level, level >= spot, True))
            level = round(level + INTEGER_STEP, 2)
        at4 = False
        at3 = False
        for _, level_px, is_up, yuan_rule in barriers:
            dist = abs(spot - level_px)
            health = dist / spot
            thresh = HEALTH_TREND if ((is_up and trend_up) or ((not is_up) and trend_dn)) else HEALTH_WARN
            if health < thresh or (yuan_rule and dist < YUAN_WARN):
                at4 = True
            if health < HEALTH_WARN or (yuan_rule and dist < YUAN_WARN):
                at3 = True
        if at4 and not at3:
            count += 1
    return count


if __name__ == "__main__":
    main()
