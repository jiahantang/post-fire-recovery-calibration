# DeepRecover 数据卡 | 中国西南

研究单位为首次合格火灾与 MODIS 像元。通过 Earth Engine 读取 2001-01 至 2025-12 月序列。两省边界用 FAO/GAUL/2015/level1 的 ADM1_NAME，province 1 为 Yunnan Sheng、2 为 Sichuan Sheng。边界名、字段、集合和区域名在 configs/phase1.yaml 修改。像元取 MCD64A1 的 SR-ORG:6974 正弦投影原生网格，pixel_id 为 floor(x) × 100000 + floor(y)，须用 64 位整数。经纬度为中心，单位度。

## 来源和字段

|来源|字段与单位|处理|
|---|---|---|
|MODIS/061/MCD64A1 月 500 m|burn 年积日，0 为未过火|独立读取 QA，低两位均为 1 且 BurnDate 被掩膜时记为 0，QA 不合格记缺失，BurnDate > 0 为过火，t0 用产品年月，事件连通用年积日|
|MODIS/061/MCD12Q1 年 500 m|LC_Type1，IGBP 代码|火前一年，1–5 与另含 8 分开重选首火；2001 年记录只用作历史|
|MODIS/061/MOD13A1 16 天 500 m|ndvi、evi、nirv 无量纲|SummaryQA 0 或 1，指数与 b02 乘 0.0001，单景 NDVI × b02 得 NIRv|
|MODIS/061/MOD09A1 8 天 500 m|nbr、dNBR 无量纲|StateQA 位 0、1、2、10、13 均为零，(b02−b07)/(b02+b07)，排除零分母；dNBR 为火前 3 月中位数减火后 1–2 月最小值|
|ECMWF/ERA5_LAND/MONTHLY_AGGR 月约 11 km|temp、dew 摄氏度，precip 毫米/月，soil 第一层体积比，vpd 千帕|原生格点按最近邻取值。用月均气温与露点计算 max(0,e(T)−e(Td))，e(x)=0.6108 exp(17.27x/(237.3+x))，非逐时 VPD 平均|
|USGS/SRTMGL1_003 约 30 m|elevation 米，slope 度，asin、acos 无量纲|先计算坡度与坡向正弦、余弦，再按像元重叠面积加权平均|

16 天与 8 天产品按合成期最后一天归月，年末截于 12 月 31 日。取月内合格景中位数，不插值。无合格观测的 CSV 哨兵 −9999 在本地转为 NaN。长表 year_month 为 YYYYMM。qa_flag 从最低位起按 ndvi、nirv、nbr、temp、precip、soil、vpd、burn、evi、dew 排列，置 1 表示该变量缺失，非原始 QA。

## 样本与结局

GEE 导出 QA 合格过火点及森林类型，使用两省全部 2001–2021 过火点按 8 邻域和日期相差不超过 16 天取连通分量，跨年、跨省合并。首火筛选在 GEE 和本地分步完成。GEE 按年度提供 NDVI 有效性，按像元本地复核前 36 个月无过火记录、历史完整、每个日历月有至少两次有效 NDVI。保留 2003 年剔除记录。按年份和空间瓦片以 sampleRegions 取样，CSV 保存在 data/raw/sw/annual。没有向 Drive 写入。候选及原始过火文件的 t0 是从 2001-01 起算的零基月号，最终队列表 t0 是 YYYYMM。

恢复比按火前同一日历月中位数计算，零分母记缺失。Phase 1.5 以连续第 3 个达标有效月为恢复确认月，最多跳过连续两个缺失月。火后 1–2 月的燃烧为延续；此后再烧若发生在确认当月或之前，优先记再烧。确认或再烧不晚于 L 的事件剔除，起点不晚于 L 而确认在其后的像元保留。onset_month 为达标序列首次有效月（YYYYMM），只用于描述，不进入建模。旧的起点规则队列归档于 data/legacy。event_type 为 0 删失、1 恢复、2 再烧，tau 为从 L 起算的月数。行政截止 2025-10，上限 60 月。NIRv 版本仅更换结局指标。无训练折、测试折或模型。

## 配对读取

以 cohort 文件的 seq_row 对齐 seq 和 mask 的第一维。NDVI 主阈值使用 seq_sw_L{L}.npy，其余以完整队列后缀命名。mask 为 True 表示缺失。通道依次为 NDVI、NIRv、NBR、NDVI 恢复比、气温、降水、土壤水、VPD、月份正弦、月份余弦、距火月数。1 月相位为 0。火前 36 月与火后 1 至 L 月拼接，跳过火灾月。气象按像元火前有效值均值和总体标准差标准化，零方差记缺失。缺失率按 1–5 类基线合格像元全时段统计，静态量按像元统计，云南雨季暂定 5–10 月。


## 缺失率

|变量|缺失|
|---|---|
| ndvi | 6.249% |
| nirv | 6.249% |
| nbr | 18.491% |
| temp | 0.000% |
| precip | 0.000% |
| soil | 0.000% |
| vpd | 0.000% |
| burn | 1.905% |
| evi | 6.249% |
| dew | 0.000% |
| acos | 0.000% |
| asin | 0.000% |
| elevation | 0.000% |
| slope | 0.000% |
| dNBR | 4.451% |

云南雨季 13.778%，其余月份 1.188%。
