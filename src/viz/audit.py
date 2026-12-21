from pathlib import Path
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def curves(d, H=60):
    counts = np.zeros((H + 1, 3), int)
    np.add.at(counts, (d.tau.values, d.event_type.values), 1)
    risk = counts.sum(1)[::-1].cumsum()[::-1]
    hazard = counts[:, 1:] / np.maximum(risk[:, None], 1)
    survival = np.cumprod(1 - hazard.sum(1))
    cif = np.cumsum(
        np.r_[
            1.0,
            survival[:-1],
        ][:, None]
        * hazard,
        axis=0,
    )
    km = 1 - np.cumprod(1 - hazard[:, 0])
    return np.c_[cif, km]


def plots(d, H):
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "font.size": 10,
        }
    )
    names = ["Censored", "Recovery", "Reburn"]
    colors = ["#718197", "#007c70", "#ba4927"]
    fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for i, a in enumerate(ax):
        g = d[d.event_type == i]
        a.hist(g.tau, bins=np.arange(0.5, H + 1), color=colors[i])
        a.set_title(f"{names[i]}  (n = {len(g):,})", loc="left")
        a.set_ylabel("Pixels")
    ax[-1].set_xlabel("Months since landmark")

    def save(name):
        plt.savefig(f"figures/{name}.png", dpi=150)
        plt.close()

    save("durations")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for k, g in d.groupby("LC_Type1"):
        c = curves(g, H)
        for i, a in enumerate(ax):
            a.step(range(H + 1), c[:, i], where="post", label=f"IGBP {k}  (n={len(g)})")
            a.set(
                title=names[i + 1],
                xlabel="Months since landmark",
                ylabel="Cumulative incidence",
            )
    for axis in ax:
        axis.relim()
        axis.autoscale_view()
        axis.set_ylim(bottom=0)
    ax[0].legend(fontsize=8)
    save("cif")
    fig, a = plt.subplots(figsize=(8, 4), layout="constrained")
    c = curves(d, H)
    for j, label, style in [
        (2, "1 - KM (reburn censored)", "--"),
        (0, "Aalen-Johansen", "-"),
    ]:
        a.step(
            range(H + 1),
            c[:, j],
            where="post",
            label=label,
            ls=style,
            color=colors[j or 1],
        )
    a.legend()
    a.set(xlabel="Months since landmark", ylabel="Recovery probability", ylim=(0, None))
    inset = a.inset_axes([0.57, 0.17, 0.39, 0.31])
    inset.step(range(H + 1), 100 * (c[:, 2] - c[:, 0]), where="post", color="#97451a")
    inset.set_title("1 − KM minus CIF (percentage points)", fontsize=8)
    inset.tick_params(labelsize=7)
    save("bias")


def report(cfg, flow, stats, d, shape, miss, missing_burn, invalid_base):
    H = cfg["horizon"]
    plots(d, H)
    s = pd.DataFrame(stats)
    r = s.query("L==6 and theta==0.9 and index=='ndvi' and group=='forest'").iloc[0]
    counts = d.event_type.value_counts()
    sizes = d.groupby("event_id").size()
    sizes.value_counts().sort_index().rename_axis("pixels").rename("events").to_csv(
        "reports/event_sizes.csv"
    )
    tab = []
    for row in s.query("L==6 and index=='ndvi' and group=='forest'").itertuples():
        g = pd.read_parquet(f"data/processed/cohort_{row.key}.parquet")
        c = curves(g, H)
        med = np.flatnonzero(c[:, 0] >= 0.5)
        tab.append(
            f"| {row.theta:.2f} | {len(g)} | {med[0] if len(med) else '未达到'} | {g.loc[g.event_type == 1, 'tau'].median():g} |"
        )
    lines = []
    for k, v in flow.items():
        p = v["stages"]
        a = s.query("L==6 and theta==0.9 and index=='ndvi' and group==@k").iloc[0]
        lines.append(
            "| "
            + ("1–5" if k == "forest" else "1–5、8")
            + " | "
            + str(p[0])
            + " | "
            + " | ".join(f"{x} (−{prev - x})" for prev, x in zip(p, p[1:]))
            + f" | {a.early1} | {a.early2} | {a.N} |"
        )
    missing = "\n".join(
        f"| {k} | {v:.3%} |" for k, v in miss.items() if k not in ["rain", "dry"]
    )
    counts_text = "，".join(
        f"{name} {counts.get(i, 0)}（{counts.get(i, 0) / len(d):.2%}）"
        for i, name in enumerate(["删失", "恢复", "再烧"])
    )
    c = curves(d, H)
    diffs = "\n".join(
        f"| {j} | {c[j, 0]:.3%} | {c[j, 2]:.3%} | {(c[j, 2] - c[j, 0]) * 100:.3f} |"
        for j in [12, 24, 36, 48]
    )
    card = Path("docs/data_card.md")
    card.write_text(
        Path("docs/card_source.md").read_text(encoding="utf8")
        + "\n\n## 缺失率\n\n|变量|缺失|\n|---|---|\n"
        + missing
        + f"\n\n云南雨季 {miss['rain']:.3%}，其余月份 {miss['dry']:.3%}。\n",
        encoding="utf8",
    )

    rare = d.loc[d.event_type == 2, "event_id"].nunique()
    plus = pd.read_parquet(
        "data/processed/cohort_" + s.loc[s.group == "plus8", "key"].iloc[0] + ".parquet"
    )
    text = f"""# DeepRecover Phase 1 | 云南与四川

主设定使用 IGBP 1–5、L=6、NDVI 阈值 0.90。最终 {len(d):,} 个像元，{counts_text}。序列与缺失掩码形状均为 {shape}。主表为 data/processed/cohort_{r.key}.parquet，对应 seq_{cfg["region"]}_L6.npy 与 mask_{cfg["region"]}_L6.npy。

**再烧评估受限。** 主设定再烧像元只分布在 {rare} 场起始火灾中。加入第 8 类后有 {int((plus.event_type == 2).sum())} 个再烧结局。按起始火灾分组做五折时可能出现没有再烧事件的测试折，建议先复核终点与研究范围。独立核验脚本从长表逐月复算主队列成员、结局和时间。下文曲线接近不能推断其他地区再烧影响也小。

## 从过火到入组

按 2003–2021 年有合格过火记录的唯一像元逐步筛选，括号为该步净剔除。像元早期不合格但后续合格时保留，取第一场合格火。最后两项排除数按回溯首月和再烧月判定。

|森林口径|起始|历史完整|36 月无过火记录|火前林类|基线有效|排除已恢复|排除已再烧|最终|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

若按火灾记录计，历史不足 {flow["forest"]["history_records"]} 条（2003 年），火前过火 {flow["forest"]["gap_records"]} 条，林类不符 {flow["forest"]["land_records"]} 条，NDVI 基线不足 {flow["forest"]["ndvi_records"]} 条。候选数未触发抽样。主设定有 {r.cross} 个恢复起点不晚于 landmark、确认在其后，已计入恢复排除。该口径用于回顾性筛选，实时预测时无法预知这部分排除。

## 事件与时间

入组后共 {len(sizes)} 场火灾。每场像元数最小值、中位数、P90、最大值分别为 {sizes.min()}、{sizes.median():g}、{sizes.quantile(0.9):g}、{sizes.max()}。完整频数见 [event_sizes.csv](event_sizes.csv)。删失时间包含行政截尾与预测上限。

![结局分布](../figures/durations.png)

![按林类的 Aalen–Johansen 曲线](../figures/cif.png)

![再烧当删失与竞争风险](../figures/bias.png)

同月结局共享月初风险集，结局先于当月删失。下表为描述性差异，未进行显著性检验。

|月|恢复 CIF|1−KM|差值（百分点）|
|---|---:|---:|---:|
{diffs}

## 阈值敏感性

固定 L=6。时间均从 landmark 起算。CIF 首次达到 50% 表示总体中位时间，已恢复者的中位数受随访和竞争事件选择影响。各行风险集随阈值变化。

|阈值|样本数|CIF 中位月|已恢复者中位月|
|---|---:|---:|---:|
{chr(10).join(tab)}

其余组合、NIRv 与扩展口径详见 [cohort_counts.csv](cohort_counts.csv)。主设定随机检查 {r.checks} 行真实输入，验证月份偏移与截断。详见 [数据卡](../docs/data_card.md)。

## 缺失与解释限制

分母为 1–5 类通过基线筛选者的全部月记录，静态量按像元计算。云南 5–10 月 NDVI 缺失 {miss["rain"]:.3%}，其余月份 {miss["dry"]:.3%}。基线筛选已影响这些比例，不能外推至全省。

|变量|缺失|
|---|---:|
{missing}

火前窗口中至少一月 BurnDate 无有效观测的像元有 {missing_burn} 个。无过火记录无法证明未过火。存在非正 NDVI 月基线的有 {invalid_base} 个。连续缺失可延迟确认，统一减两月仍可能漏掉末期恢复。跨界确认可能引入风险集选择偏差。遥感复合期按结束月归档以避免越界，未模拟产品发布延迟。

## 工程与待决定事项

GEE 曾触发并发限制及地形重投影内存错误，采用重试和缩小地形计算块。省界为已被新版替代的 GAUL 2015，保留版本以复现。请作者审阅是否维持森林 1–5、0.90 阈值、雨季月份和 QA 口径，是否需要对火前过火观测不全及跨界确认做敏感性分析，结合事件数量判断分层样本是否充足。未进行建模。

## 复现

在项目根目录 PowerShell 使用已授权环境。配置见 configs/phase1.yaml。若修改区域或 QA、时间范围，使用新的 region 名称隔离缓存。

~~~powershell
. .\\scripts\\env.ps1
$env:PYTHONPATH = "$PWD"
& $py scripts/inspect_gee.py
& $py scripts/01_gee_candidates.py
& $py scripts/02_gee_timeseries.py
& $py -m pytest -q
& $py scripts/03_build_cohort.py
& $py scripts/validate.py
~~~
"""
    Path("reports/phase1_report.md").write_text(text, encoding="utf8")
