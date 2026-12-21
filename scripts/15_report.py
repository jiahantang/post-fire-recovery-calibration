from pathlib import Path
import json, yaml, sys
partial = "--interim" in sys.argv
import numpy as np, pandas as pd

cfg = yaml.safe_load(Path("configs/phase15.yaml").read_text())
p = Path("reports")


def csv(k):
    return pd.read_csv(p / f"{k}.csv")


def table(header, rows):
    return (
        "|"
        + header
        + "|\n|"
        + "---|" * (header.count("|") + 1)
        + "\n"
        + "\n".join("|" + "|".join(map(str, r)) + "|" for r in rows)
    )


c = csv("reburn_census")
regions = ["R0"] + c[(c.group == cfg["rank"]) & (c.region != "R0")].nlargest(
    2, "n24"
).region.tolist()
splits = []
final = []
for code in regions:
    if partial and code=="R4": continue
    for group in ["forest", "plus8"]:
        key = (
            ("sw" if code == "R0" else code)
            + "_L6_theta0.90"
            + ("" if group == "forest" else "_plus8")
        )
        d = pd.read_parquet(f"data/processed/cohort_{key}.parquet")
        skey = key.split("_theta")[0] if group == "forest" else key
        seq = np.load(f"data/processed/seq_{skey}.npy", mmap_mode="r")
        mask = np.load(f"data/processed/mask_{skey}.npy", mmap_mode="r")
        assert (
            seq.shape == mask.shape == (len(d), 42, 11)
            and (d.seq_row == np.arange(len(d))).all()
        )
        assert d.tau.between(1, 60).all() and d.pixel_id.is_unique
        for j in range(0, len(d), 8192):
            a = seq[j : j + 8192]
            assert np.all(
                a[:, :, -1] == np.r_[np.arange(-36, 0), 1:7]
            ) and np.array_equal(mask[j : j + 8192], ~np.isfinite(a))
        ids = np.sort(d.event_id.unique())
        rb = d[d.event_type == 2].groupby("event_id").size().reindex(ids, fill_value=0)
        fold = []
        for seed in cfg["seeds"]:
            for i, part in enumerate(
                np.array_split(np.random.default_rng(seed).permutation(ids), 5)
            ):
                r = rb.loc[part]
                row = [
                    code,
                    group,
                    seed,
                    i + 1,
                    len(part),
                    int(r.sum()),
                    int((r > 0).sum()),
                ]
                fold.append(row[-2:])
                splits.append(row)
        n1 = int((d.event_type == 1).sum())
        n2 = int((d.event_type == 2).sum())
        final.append(
            [
                code,
                group,
                len(d),
                n1,
                n2,
                len(d) - n1 - n2,
                len(ids),
                int((rb > 0).sum()),
                *np.min(fold, axis=0),
            ]
        )
pd.DataFrame(
    splits,
    columns=[
        "region",
        "group",
        "seed",
        "fold",
        "groups",
        "reburn_pixels",
        "reburn_groups",
    ],
).to_csv(p / "group_folds.csv", index=False)
pd.DataFrame(
    final,
    columns=[
        "region",
        "group",
        "N",
        "recovery",
        "reburn",
        "censored",
        "fires",
        "fires_reburn",
        "min_pixels",
        "min_groups",
    ],
).to_csv(p / "feasibility.csv", index=False)
print(final)
names = []
for code, area in cfg["regions"].items():
    sub = json.loads(Path(f"data/raw/census/{code}.json").read_text())["names"]
    names.append(f"- {code} {area[0]} — " + "、".join(sub))
census = []
for row in c.to_dict("records"):
    hits = [
        f"{row['n' + i]} ({row['p' + i]:.3%})" for i in ["12", "24", "36", "60", "all"]
    ]
    census.append(
        [
            row["region"],
            row["group"],
            row["N"],
            row["events"],
            *hits,
            row["e24"],
            row["eall"],
        ]
    )
sel = []
for code in regions[1:]:
    for group, values in json.loads(
        Path(f"data/raw/{code}/selection.json").read_text()
    ).items():
        sel.append([code, group, *values])
x = pd.read_parquet("data/interim/cross.parquet")
dist = "、".join(
    f"{k} 月 {v} 人" for k, v in x.naive_tau.value_counts().sort_index().items()
)
ratio = csv("ratio_summary")
comp = csv("comparison")


def fmt(values):
    return [f"{v:.3f}" for v in values]


flow = json.loads(Path("data/raw/sw/flow.json").read_text())
st = flow["forest"]["stages"]
other = flow["plus8"]["stages"]
relaxed = json.loads((p / "relax.json").read_text())["relaxed"]
excl = json.loads((p / "exclusion.json").read_text())
static = csv("static_comparison")
qa = csv("R6_check").failure
body = f"""# DeepRecover Phase 1.5 ｜ 确认月、再烧与选区

主分析为 L=6、θ=0.90、IGBP 1–5。forest 指 1–5，plus8 指 1–5 加 8。按主口径普查排名选取 {regions[1]} 和 {regions[2]}。以下均为样本诊断，无模型训练。区域决策留给作者。

## A　确认月修正

旧代码先用起点判定 early，再给非入组事件临时赋行政截尾上限 min(60, 末月−2−landmark)，随后排除 early 行。{len(x)} 个跨界样本若按起点算，{int((x.naive_tau <= 0).sum())} 个 τ≤0（{dist}）。临时值在 {x.old_tmp.min()}–{x.old_tmp.max()} 月，旧表中实际存入 0 行，不能算作删失。新表保留全部跨界样本，τ 为 {x.new_tau.min()}–{x.new_tau.max()} 月。

时间改为第 3 个达标有效月，缺失超过两月重置，确认同月再烧优先。只排除 L 及以前已确认恢复或已再烧者。保留原行政截尾 2025-10 和预测上限，确认晚于截尾的不计入恢复。onset_month 为真实起点 YYYYMM，仅观察到恢复才填写，含缺失时按有效月回推，仅供描述。输入通道未增加，排除 t₀，保留火前 36 月和火后 1–6 月（敏感性分析至相应 L）。主设定 10,267 个候选中，L 及以前已确认恢复 4,247 个、已再烧 5 个，剩余 6,015 个。旧表在 data/legacy，新表在 data/processed，旧 Phase 1 报告和图保持原样。

中位时间为从 landmark 起恢复 Aalen–Johansen CIF 首次达到 50% 的月数，NR 表示未达到。风险集同时变化，不能将中位数之差解释为单纯推迟两月。

{table("设定|旧 N|旧恢复|旧再烧|旧删失|旧中位月|新 N|新恢复|新再烧|新删失|新中位月", comp.itertuples(index=False, name=None))}

### R0 在预测当月的 NDVI 恢复比

{table("结局|N|缺失|均值|标准差|P10|P25|中位|P75|P90|≥0.90 占比", [[r.group, r.N, r.missing, *fmt(r[3:-1]), f"{r.above:.2%}"] for r in ratio.itertuples(index=False)])}

分母仅为恢复比可观测者。后两行拆分上一组。恢复组当月恢复比较高，且缺失结构不同。已连续达标一至两月者距离确认更近，因此下一阶段应加入只用当月 R 的朴素基线。删失只代表尚未观察到恢复。

## B　R0 唯一像元逐级损失

{table("规则|本步净剔除|剩余", [[k, (st[i - 1] - v if i else 0), v] for i, (k, v) in enumerate(zip(["2003–2021 至少一次过火", "历史完整（2003 年不足）", "火前 36 月无过火记录", "火前一年 IGBP 1–5", "各日历月至少两年有效"], st))] + [["其他", 0, st[-1]]])}

最大损失为林类，放宽至含第 8 类后该步余 {other[3]}（增加 {other[3] - st[3]}），基线合格 {other[4]}（增加 {other[4] - st[4]}）。另单独放宽基线至每月一年，林类仍为 1–5，得到 {relaxed}（增加 {relaxed - st[-1]}）。均未替换主设定。

## C　七区首火与再烧

仅对 MCD64A1 和 MCD12Q1 061 在 GEE 上计算首火及下一次过火月份，下载汇总字段后按唯一像元与事件键计数，普查未下载月度序列。采用 Phase 1 过火 QA、前一年林类及完整 36 月无火历史，最早可用首火为 2004-01。跳过火后 1–2 月；不要求 NDVI、未恢复或 landmark 入组。事件键为 0.1° 经度格 × 纬度格 × 首火月。R0 沿用原始 GEE 点表范围，分瓦片栅格化与原表在边界相差两个像元，已按原始过火表逐像元对齐。其余区域按 GAUL 掩膜取样。

FAO/GAUL/2015/level1 实际选择如下。R6 的外贝加尔边疆区按旧行政单元合并。葡萄牙与西班牙含该国图层内全部一级行政区。

{chr(10).join(names)}

各窗口列为再烧像元数（占全部首火像元比例）。全期截至 2025-12。2021 年首火未必有完整 60 月，所以 60 月为实际观测比例，不能当成校正删失的风险。末两列为贡献再烧的不同首火事件数。[完整 CSV](reburn_census.csv) 中 n、p、e 分别表示人数、比例和来源事件数。

{table("区域|口径|首火像元|首火事件|12 月|24 月|36 月|60 月|全期|24 月事件|全期事件", census)}

![七区再烧比例](../figures/reburn_census.png)

按主森林口径 24 月再烧像元数排序，排除 R0。若以扩展口径排序，前两区为 {"、".join(c[(c.group == "plus8") & (c.region != "R0")].nlargest(2, "n24").region)}。两口径有重复像元，不相加。

{table("区域|口径|普查首火|含 NDVI 筛选|抽样后候选", sel)}

加入基线后重新寻找第一场合格火灾。超过 30 万者按年份、事件排序后在层内随机化、系统抽到 20 万，种子 42。完整流程以全部过火像元的 8 邻域和日期差 ≤16 天连接事件。R6 在首个森林候选未通过基线的像元中随机抽查 1,000 行，用逐月中位数独立复算，全部未通过，1、2、3、12 月分别有 {qa[0]}、{qa[1]}、{qa[2]}、{qa[11]} 行不足两年。月份可重叠，说明全年基线门槛对冬季缺测敏感。早期经纬度换算误用 90° 原点，已隔离错误批次，按原生 70° 原点重取并核验每个候选的火灾年月与 BurnDate。

## D　R0 全随访剔除

截至 2025-12 共有 {excl["removed"]} 个像元再烧，其中 {excl["after"]} 个发生在已确认恢复后，{excl["late"]} 个首次再烧晚于 60 月预测窗。两类可重叠。删去这些像元会使恢复 CIF 降低。差值为保留组减全队列，单位为百分点。按全队列 event_id 等概率有放回抽取与原事件数等量的簇，两组共享重复权重，1,000 次配对 bootstrap 的百分位 95% 区间，种子 42。

{table("月|全队列|剔除后|差值|95% 区间", [[r.month, f"{r.full:.3%}", f"{r.kept:.3%}", f"{r.diff_pp:.3f}", f"[{r.low_pp:.3f}, {r.high_pp:.3f}]"] for r in csv("bias_ci").itertuples()])}

静态量为非缺失均值（标准差）。植被类型为 IGBP 1–5 的组内占比，按顺序列出。火前 NDVI 为 36 个月有效值均值。

{table("组|N|dNBR|缺失数|高程 m|坡度 °|火前 NDVI|林类组成", [[r.group, r.N, *[f"{r.dNBR:.3f} ({r.dNBR_sd:.3f})", r.dNBR_missing], *[f"{getattr(r, k):.3f} ({getattr(r, k + '_sd'):.3f})" for k in ["elevation", "slope", "preNDVI"]], " / ".join(f"{getattr(r, 'IGBP' + str(i)):.1%}" for i in range(1, 6))] for r in static.itertuples()])}

剔除组平均海拔更低、混交林占比更高，未来再烧剔除会改变样本组成。差值用于描述选择偏差，不能解释为再烧的因果效应。

## 按事件数的可行性判断

{table("区域|口径|最终 N|恢复|再烧|删失|起始火灾|贡献再烧的火灾|单折最少再烧像元|单折最少来源火灾", final)}

将去重 event_id 排序后分别用种子 42–46 打乱，按事件数均分五折。末两列为全部 25 个测试折各指标的最小值，详见 [逐折明细](group_folds.csv)。仅诊断可行性，未使用测试折调参，不代表空间分块验证结果。单折为零时无法稳定计算该折再烧判别指标。少数火灾中大量像元也不能替代独立火灾。请作者根据独立来源、最小折支持量及生态代表性决定主区。

## 复现

使用仓库环境，先按 Phase 1 提交 2d70952 生成原始缓存并将旧 processed 复制到 data/legacy。保留旧缓存时不要再次覆盖 legacy。使用下列 PowerShell 命令。区间、种子与地图代码见 configs/phase15.yaml 和 configs/phase1.yaml。数据字段见 docs/data_card.md，以本报告的确认月为准。

~~~powershell
. .\\scripts\\env.ps1
$env:PYTHONPATH="$PWD"
& $py -m pytest -q
& $py scripts/03_build_cohort.py
& $py scripts/validate.py
& $py scripts/15_r0.py
& $py -m src.data.census
& $py scripts/15_census.py
& $py scripts/15_screen.py
& $py scripts/15_checkscreen.py
foreach ($region in 'R6','R4') {{
    & $py scripts/15_select.py $region
    & $py scripts/02_gee_timeseries.py $region
    & $py scripts/15_cohorts.py $region
}}
& $py scripts/15_report.py
~~~
"""
if partial:
    body="> 进度版。R4 仍在下载，尚无其完整队列统计，仅列已完成的区域。\n\n"+body
(p / "phase1_5_report.md").write_text(body, encoding="utf8")
