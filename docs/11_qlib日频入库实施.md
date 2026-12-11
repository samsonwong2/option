# qlib 日频入库实施

[日频数据补齐](09_日频数据补齐实施.md) 已经落在 `data/sse_option_daily/` 的 CSV，可以放进 qlib 的日频二进制库。放进去的是每个代码、每个交易日一行的数值。qlib 用全库共用的 `calendars/day.txt` 做下标，每个特征一个 float32 的 `.day.bin`。字符串、名次、五档和分钟线对不上这个形状，仍留在 [采集计划](etf-option-collection-plan.md) 原来的目录。

CSV 仍是源。qlib 目录是读库。历史数字要改时改 CSV，再整库重倒。每天收盘后的新交易日只追加，不改已经写入的格子。

当前 CSV 窗口是 2023-06-05 至 2026-11-27，`trading_days.csv` 有 845 行。以后窗口变长，日历以当时的 `trading_days.csv` 为准。

## 哪些数据进库

| 源 | qlib 里的代码 | 特征 | 说明 |
| --- | --- | --- | --- |
| `*/underlying_daily.csv` | `sh588000`、`sh588080`、`sh510050`、`sh510300`、`sh510500` | 开高低收、成交量、成交额、换手率 | 五个标的各一个序列 |
| `*/daily_stats.csv` | 同上五个标的 | 合约数量、成交、持仓、认沽认购比 | 和标的行情写在同一个代码上，列名分开 |
| `588000/`、`588080/` 的 `daily_bars.csv` 与 `greeks.csv` | `sh` + 合约编码，如 `sh10005477` | 开高低收、成交量、成交额、五希腊字母、隐含波动率 | 一个合约编码一个代码 |
| `510050/`、`510300/`、`510500/` 的 `greeks.csv` | 同样是 `sh` + 合约编码 | 五希腊字母、隐含波动率 | 这三只没有合约日线，不写开高低收 |

合约编码沿用 CSV 里去掉小数点后的字符串。`10005477.0` 写成 `sh10005477`。上交所期权编码是 8 位、标的是 6 位，两类代码不会撞名。

行权价、认购认沽、到期月份、到期日、合约单位、存续状态、是否调整，写在旁边的 `option_meta.csv`。这些字段在合约存续期内不变，或者只是「今天还在不在挂牌」。qlib 的 `instruments/all.txt` 只有代码、起始日、结束日，装不下它们。研究时用代码把 `D.features` 的结果和这张表接起来。

调整后的合约用新的合约编码，单独一个 qlib 代码。不把调整后的行情接回原编码。

## 不放进这个库的部分

采集计划里下面这些继续按原目录存，不转成 `.day.bin`。

- 当日合约主数据、CTP 保证金和手续费、合约简称。其中数值条款进 `option_meta.csv`，保证金和手续费仍是采集计划里的按日 parquet。
- 盘口、五档、行情看板、东财实时、东财价值、风险和折溢价。这些接口没有历史日期，不能补成 2023-06-05 以来的连续日线。
- 分钟和分时。只保证最近一个交易日或近期合约，做不成一条和 `day.txt` 等长的分钟日历。
- 龙虎榜。一行是名次和机构，不是一个代码一天一个数。
- 深交所合约日线和希腊字母。页面没有对应的历史接口。深交所标的日统计要等标的日线也按同样方式采集之后，再用 `sz` 前缀另做一批代码。
- `source`、名称、合约简称。来源以 CSV 的 `source` 列为准。

qlib 自带的 Alpha158、Alpha360 按股票量价设计。这个库只提供取数，不接这些因子集。

## 目录

```text
data/qlib_etf_option_src/all/     第一次全量导出，一个代码一个 csv
data/qlib_etf_option_src/delta/   每日增量，任务开始时清空
data/qlib_etf_option/             qlib provider
  calendars/day.txt
  instruments/all.txt             dump 脚本写，内容是代码、起始日、结束日
  instruments/underlying.txt      五个标的
  instruments/opt_588000.txt      该标的全部合约
  instruments/opt_588080.txt
  instruments/opt_510050.txt
  instruments/opt_510300.txt
  instruments/opt_510500.txt
  instruments/opt_588000_live.txt 存续状态为存续的合约
  instruments/opt_588080_live.txt
  instruments/opt_bar.txt         有日线的合约，即两只科创50
  instruments/option_meta.csv
  meta.json
  validation.log
  features/sh588000/close.day.bin
  features/sh10005477/close.day.bin
  features/sh10005477/iv.day.bin
data/qlib_etf_option_backup/      每次增量前的整库拷贝，保留最近 5 份
```

这个目录独立使用，不写进 `~/.qlib` 的股票库。股票库的日历更长，把两套数据放进同一个 `day.txt` 后，就不能再往日历前面插日期。

`instruments` 里除 `all.txt` 以外的 `.txt` 都是品种池，格式和 `all.txt` 相同：代码、制表符、起始日、制表符、结束日。qlib 按文件名取池，`D.instruments("opt_588000")` 读 `opt_588000.txt`。`option_meta.csv` 和 `meta.json` 不是品种池，qlib 不会去扫它们。

## 特征列

导出的 csv 只有 `date` 和数值列。代码由文件名决定，文件名是 `sh588000.csv`、`sh10005477.csv`，不要再放一列中文名。

标的文件的列：

| csv 列 | 来源 | 单位 |
| --- | --- | --- |
| open, high, low, close | 开盘、最高、最低、收盘 | 元，不复权 |
| volume | 成交量 | 份 |
| amount | 成交额 | 元，源接口原单位 |
| turnover | 换手率 | 源数据原样，不换算 |
| n_contract | 合约数量 | 张 |
| opt_amount | 总成交额 | 万元 |
| opt_volume | 总成交量 | 张 |
| call_volume, put_volume | 认购、认沽成交量 | 张 |
| pc_ratio | 认沽/认购 | 源数据的百分数，87.63 就写 87.63 |
| oi, call_oi, put_oi | 未平仓总数、认购、认沽 | 张 |

日统计里空着的合约数量、总成交额写成空值，不写成 0。0 会被读成当天没有成交。

有日线的期权文件的列：`open, high, low, close, volume, amount, delta, theta, gamma, vega, rho, iv`。成交量是张，成交额是元。不导出涨跌额、涨跌幅、振幅，这三列由价格现算，第一行本来就是空的。

只有希腊字母的期权文件的列：`delta, theta, gamma, vega, rho, iv`。文件里不要出现 `open` 或 `close`。增量如果突然多出收盘价这一列，会按「新列」写一个起始下标错误的 bin，见文末。

隐含波动率为 0 的格子写成 0。采集侧留下的 0 用来区分「源数据就是 0」。研究时再丢掉。

同一合约、同一天在日线和希腊字母里对不齐时，保留有数的一边，另一边空着。这和日频库的校验一样，入库不删行。

bin 是 float32。期权权利金、希腊字母、行权价附近的价格，这个精度够用。标的成交额在二十亿附近时，float32 的间隔是几百元，不能用来对现金账。标的成交量在两千万份附近，个位数也会被舍掉。精确张数和份数以 CSV 为准。

## 静态表

`option_meta.csv` 每个合约编码一行。合约交易代码的解析和日频采集相同：前 6 位是标的，接着 `C` 为认购、`P` 为认沽，再四位是到期月份，其后 `M` 是未调整、`A` 是调整，最后的整数除以 1000 是行权价。解析失败的编码写入 `validation.log`，不进入 qlib。

588000 和 588080 用 `contracts.csv` 覆盖到期日、行权日、开始日期、合约单位和存续状态。另外三只没有 `contracts.csv`，这几列留空，合约单位仍写 10000。存续池只做两只科创50。

`meta.json` 记录源目录、日历起止、上面的特征名和单位、完成时间，以及使用的 dump 脚本路径。

## 导出规则

日期只用 `trading_days.csv` 里的交易日。落在这份日历之外的行不导出。五个标的的行情日期必须盖住整份日历，缺一天就停，不让某一张期权把日历撑出额外的日子。

每个代码内部按日期去重。重复日期停下来，不写入。

全量导出时，一个代码的日期从它自己的第一天到最后一天。落在这段里、但该代码没有行情的交易日，补一行空值。qlib 的全量倒入会按日历把中间的缺口补成空值；导出时先补上，读回时才能和 CSV 的缺口对照。

合约的起始日是它在 CSV 里的第一天，结束日是它的最后一天。已到期合约不补到全市场最后一天。

## 第一次全量

日频库 `meta.json` 里的样本对照已经通过，再做这一步。目标目录 `data/qlib_etf_option` 使用空目录。

倒入脚本用本机这份 `/home/huangtuo/python/qlib/scripts/dump_bin.py`。其中的 `dump_update` 会先看 `close.day.bin` 已经写到哪一天，再决定从哪天追加。官方脚本只看 `all.txt` 的结束日。结束日若比 bin 旧，再跑一次会把最后一根重复写进去，后面每一天的下标都会错一位。

```bash
python /home/huangtuo/python/qlib/scripts/dump_bin.py dump_all \
  --data_path /home/huangtuo/option/data/qlib_etf_option_src/all \
  --qlib_dir /home/huangtuo/option/data/qlib_etf_option \
  --freq day \
  --date_field_name date \
  --max_workers 8 \
  --include_fields open,high,low,close,volume,amount,turnover,n_contract,opt_amount,opt_volume,call_volume,put_volume,pc_ratio,oi,call_oi,put_oi,delta,theta,gamma,vega,rho,iv
```

`dump_all` 用文件名作为代码，把 `all.txt` 写成大写，例如 `SH588000`、`SH10005477`。特征目录是小写 `features/sh588000/`。之后品种池从 `all.txt` 里摘行，大小写跟这张表走，不另做一套拼写。

全量只跑这一次。再跑一次会重写日历，并留下源里已经没有的旧代码目录。历史要重做时，倒进一个新目录，读回通过后再换名。

## 每个交易日

时区 Asia/Shanghai。非交易日不做。顺序如下。

1. 跑 `scripts/backfill_sse_option_daily.py`。它按进度文件跳过已成功的日期，并把新交易日补进 CSV。退出码不是 0 时停。qlib 目录保持原样。
2. 读 `calendars/day.txt`。它必须是 `trading_days.csv` 的前缀，日期逐行相同。前缀对不上，说明历史日历被改过，停，整库重倒。
3. 两份文件的最后一天相同，说明这一天已经入库，退出。
4. 清空 `data/qlib_etf_option_src/delta/`。对已经在 `all.txt` 里的代码，导出「该代码 bin 的最后一天」之后、直到 CSV 最后一天的每一个交易日。bin 的最后一天用该文件的起始下标加条数，再映射到更新前的 `day.txt`。有 `close.day.bin` 的用收盘价文件，只有希腊字母的用 `iv.day.bin`。`all.txt` 的结束日若和 bin 不一致，以 bin 为准，并写入 `validation.log`。
5. 存续合约在这段里缺行情时，仍写出那一天，数值留空。这样追加的条数等于新的交易日天数。跳过这一天再把后一天接上，后面的日期会整体错位。已到期合约没有新日期，不给它写文件。
6. 当天新出现的合约编码，把该编码从第一天到最后一天的全部行放进 delta。新代码由 `dump_update` 按完整日历写起始下标。
7. 五个标的在新的交易日上都有收盘价，才开始倒入。缺一只标的就停。
8. 调用 `dump_update`。`backup_dir` 用一个还不存在的目录，带上日期和时间。脚本会在改动前把整个 `data/qlib_etf_option` 拷进去。

```bash
python /home/huangtuo/python/qlib/scripts/dump_bin.py dump_update \
  --data_path /home/huangtuo/option/data/qlib_etf_option_src/delta \
  --qlib_dir /home/huangtuo/option/data/qlib_etf_option \
  --backup_dir /home/huangtuo/option/data/qlib_etf_option_backup/YYYYMMDD_HHMMSS \
  --freq day \
  --date_field_name date \
  --max_workers 8 \
  --include_fields open,high,low,close,volume,amount,turnover,n_contract,opt_amount,opt_volume,call_volume,put_volume,pc_ratio,oi,call_oi,put_oi,delta,theta,gamma,vega,rho,iv
```

日志里的 `dump bin errors` 只要不是空字典，就用这一次的备份覆盖 `data/qlib_etf_option`，然后停。失败时脚本仍可能已经把 `all.txt` 的结束日改到新的一天，而 bin 没有加长。接着重跑会从新的结束日往后滤，缺的那一天就补不回来。恢复备份是这一步的处理办法。

读回通过之后，重写品种池和 `option_meta.csv`，更新 `meta.json`。品种池的起止日期抄 `all.txt` 里对应的行。存续池只收两只科创50里存续状态为存续的代码。备份保留最近 5 份。

同一天的增量再执行一次时，结束日和 bin 已经对齐，没有新日期可追加。用这个性质做读回里的重复运行检查。

## 读回

全量和每天增量都做。用入库后的目录初始化：

```python
import qlib
from qlib.data import D

qlib.init(provider_uri="/home/huangtuo/option/data/qlib_etf_option", region="cn")
D.features(["SH588000"], ["$close", "$volume", "$opt_volume"], "2023-06-05", "2026-11-27")
D.features(D.instruments("opt_bar"), ["$close", "$iv", "$delta"], "2026-11-27", "2026-11-27")
```

查询代码用 `all.txt` 里的大写。`D.features` 的结果按代码和日期索引，再与 `option_meta.csv` 的 `symbol` 列合并。

通过标准：

- `calendars/day.txt` 与 `trading_days.csv` 逐行相同。
- 五个标的每个交易日都有收盘价。最后一天的收盘价等于 CSV 收盘价转成 float32 之后的值。
- 588000、588080 各抽一个合约，同一天的收盘价和隐含波动率与 CSV 一致。已知的 0 波动率读回来仍是 0。
- 510050、510300、510500 各抽一个合约，目录里有 `iv.day.bin`，没有 `close.day.bin`。
- `all.txt` 的行数等于 5 加上五个 `greeks.csv` 里成功解析的合约编码个数。
- 已到期合约的结束日等于它在 CSV 里的最后一天。
- 不换数据再跑一次 `dump_update`，任一只标的的 `close.day.bin` 字节数不变。

对不上时恢复备份。不删 CSV，也不把 qlib 里的数写回 CSV。

## 和策略计算的交界

取数可以换成这个库，计算约定仍是日频实施里的那一套。隐含波动率为 0 的行不进入翼差、远期方差和波动率差。平价用标的收盘价和期权收盘价，结果仍标明未扣分红和融资。510050、510300、510500 的期权腿只用隐含波动率。离散对冲若用这里的价格试算，仍是每个交易日收盘一次。

买卖价差、结算价、深交所期权历史、事件日历、成分股涨跌停，都不在这个库里。

## 以后加数据时

新的一天接在 `day.txt` 末尾，走每日增量。

往日历开头加日期，例如把 510050 补到 2015-02-09，会改变已有 bin 的起始下标。这种扩展换一个新目录做全量重倒，读回通过后替换原目录。

给已经存在的代码增加特征列，也走全量重倒。`dump_update` 在列文件还不存在时，用的是这次增量的短日历，起始下标会写成 0，而不是该日期在 `day.txt` 里的位置。第一次全量时定下的列就是日更能追加的列。

深交所将来若有了和 CSV 相同形状的日线，用 `sz` 加合约编码，日历仍用同一份交易日。在那之前不建分钟频率的目录。
