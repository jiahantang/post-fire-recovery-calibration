from pathlib import Path
import pandas as pd, numpy as np

r = Path("reports")


def read(name):
    return pd.read_csv(r / f"phase4_{name}.csv")


out = []


def add(s):
    out.append(s.strip())


def table(header, rows):
    rows = list(rows)
    assert all(len(x) == header.count("|") + 1 for x in rows)
    add(
        "|"
        + header
        + "|\n|"
        + "---|" * (header.count("|") + 1)
        + "\n"
        + "\n".join("|" + "|".join(map(str, row)) + "|" for row in rows)
    )


def val(x):
    return f"{x:.4f}"


def pp(x):
    return f"{x:+.2f}"


def ci(x, y, d=5):
    return f"[{x:.{d}f}, {y:.{d}f}]"


def delta(a, d=5):
    return f"{a.delta:+.{d}f} {ci(a.delta_low, a.delta_high, d)}"


def name(m):
    return m + "-36" if m in ["B6", "B7"] else m


fix = read("main_fix")
tm = read("temporal")
local = read("au_cv")
zero = read("au_zeroshot")
km = read("au_rq3_nonparam")
rq = read("au_rq3_models")
ig = read("ig_check")
counts = read("counts")
runs = read("runs")
metrics = ["IBS", "C", "AUC12", "ICI12"]
add("# DeepRecover Phase 4 · 时域补正、外推与归因")
add("## 1　设计变更记录")
add(
    "2026-12-19 在运行前提交 1f695c3。论文检验火后早期卫星时序能否提供超出人工特征的预测价值。Phase 3 的 GRU、PMF 头和 Dynamic-DeepHit 与主架构接近或更好，不主张 Transformer 最优。全部消融和 landmark 比较仅作探索。外推固定 B4 梯度提升、B6 DeepHit、B7 Logistic-Hazard、DDH、A2 Transformer、A6 GRU、A8 PMF，七个模型全部列出。外推中 B6、B7 均使用 36 月头。"
)
add("## 2　补正主比较")
add(
    "西南主设定沿用原 6,015 个像元及 folds_R0.csv。B6、B7 的输出从 60 月改为 36 月，36 月后的恢复在第 36 月右删失，第 36 月的恢复仍计为事件。继续使用 pycox、30 次 Optuna TPE、种子 42–46 及训练折内分组验证。A2 沿用 Phase 3 折外生存函数。"
)
table(
    "口径|A2 减参照|指标|A2|参照|配对差值及 95% CI",
    [
        [
            a.protocol,
            a.reference,
            a.metric,
            f"{a.estimate:.5f}",
            f"{a.estimate - a.delta:.5f}",
            delta(a),
        ]
        for a in fix[fix.model == "A2"].itertuples()
    ],
)
x = fix.query("model=='A2' and metric=='IBS' and protocol=='corrected'").iloc[0]
assert x.delta_high < 0
add(
    f"**补正后仍支持时序模型有额外价值。** 配对 ΔIBS 为 {delta(x)}，区间上端严格小于零，结论没有翻转。C 与 AUC12 上升，ICI12 差值的区间包含零，未显示校准改善。这一比较对齐了训练时域，模型的输入、网络与优化过程仍有区别。"
)
table(
    "版本|IBS ↓|C ↑|AUC12 ↑|ICI12 ↓",
    [
        [m, *[val(a.set_index("metric").loc[q, "estimate"]) for q in metrics]]
        for m, a in fix.groupby("model", sort=False)
        if m != "A2"
    ],
)
add(
    "按折等权平均，折内按 event_id 成组有放回重采样 1,000 次，共享抽样权重并取百分位区间。原比较四项差值和区间已与 Phase 3 存档核对。所有区间均基于固定预测，未重新进行模型训练。见[完整主比较](phase4_main_fix.csv)。"
)
add("## 3　西南时间外推")
add(
    "火灾年截至 2015 年的 4,744 个像元训练，2016 年起的 1,271 个像元测试。重复 pixel_id 为 0。内层仅使用训练期，按火灾与空间块连通分量留出 20% 的组。ICI 采用预测十分位组内 KM 插值。偏差为平均预测恢复概率减 1 − KM，单位为百分点。"
)
table(
    "模型|IBS|C|AUC12|ICI12|偏差12|ΔIBS 及 95% CI",
    [
        [
            m,
            *[val(a.set_index("metric").loc[q, "estimate"]) for q in metrics],
            pp(a.set_index("metric").loc["bias12_pp", "estimate"]),
            delta(a[a.metric == "IBS"].iloc[0]),
        ]
        for m, a in tm.groupby("model", sort=False)
    ],
)
table(
    "相对 B7-36|ΔC|ΔAUC12|ΔICI12|Δ偏差12（百分点）",
    [
        [
            m,
            *[
                delta(a.set_index("metric").loc[q], 2 if q == "bias12_pp" else 4)
                for q in metrics[1:] + ["bias12_pp"]
            ],
        ]
        for m, a in tm.groupby("model", sort=False)
        if m != "B7-36"
    ],
)
add(
    "A2 在该次时间划分的 IBS 较 B7-36 低 0.02857，平均低估 3.22 个百分点。B7-36 低估 13.04 个百分点。这里只做一次时间外推，置信区间反映测试火灾的重采样变异。[全部配对结果](phase4_temporal.csv)"
)
add("## 4　澳大利亚东南")
add(
    "每场起始火灾最多 300 像元。主样本 42,697，气象全缺 524 个。敏感性分析使用已保存的 42,173 个匹配像元。零样本模型不变，本地敏感性分析在原折上同时移除训练和测试中的全缺者，固定相应主折内部选定的参数和轮次，重新拟合预处理与模型。"
)
add("### 4.1　零样本迁移和校准")
add(
    "每个模型取西南五折各自的内层最优设置，对每个超参数及轮次在五组间排名，取各排名到中位秩的绝对距离总和最小的一组，并列取折号较小者。选用实际搜索过的完整设置。用全部西南样本和种子 42–46 重拟合，平均五条生存曲线。仅使用西南拟合标准化及填补统计，保留各像元自身火前基准。未用澳大利亚数据选模或再校准。"
)
for key, label in [("au", "主队列"), ("weather", "排除气象全缺")]:
    a = zero[zero["sample"] == key]
    table(
        label + "|IBS|C|AUC12|ICI6|偏差6|ICI12|偏差12|ICI24|偏差24",
        [
            [
                name(x.model),
                val(x.IBS),
                val(x.C),
                val(x.AUC12),
                val(x.ICI6),
                pp(x.bias6_pp),
                val(x.ICI12),
                pp(x.bias12_pp),
                val(x.ICI24),
                pp(x.bias24_pp),
            ]
            for x in a.itertuples()
        ],
    )
add(
    "主队列 12 月 KM 恢复概率为 80.50%，西南为 58.24%。七个模型直接迁移都低估了澳大利亚的 12 月恢复概率，幅度达 14.63–29.32 个百分点。A2 的 C 仍为 0.7924，但低估 28.93 个百分点。跨区使用需要单独验证绝对概率，不能仅依据排序。"
)
add("### 4.2　本地五折与迁移损失")
add(
    "火灾与约 50 km 空间块的连通分量整体分配，未拆分大火。下表主列是五折等权均值。迁移损失为同一测试折上零样本 IBS 减本地 IBS，两者共享澳大利亚 P0 训练折的删失权重。正值表示本地训练改善。澳大利亚本地训练在各训练折内按连通分量留出 20% 的组，30 次 Optuna 内层调参。深度模型用五个种子重拟合，B4 本地拟合用种子 42。第 4.1 节的独立零样本 IBS 使用西南训练集估计删失分布，不能直接减去本表的五折均值。另列按折样本量加权的结果，反映大小折不均衡的影响。"
)
for key, label in [("au", "主队列"), ("weather", "排除气象全缺")]:
    a = local[local["sample"] == key]
    w = a[a.aggregation == "pixel_weighted"].set_index("model")
    table(
        label + "|本地 IBS|C|AUC12|ICI12|偏差12|迁移损失及 95% CI|加权 IBS|加权损失",
        [
            [
                name(x.model),
                val(x.IBS),
                val(x.C),
                val(x.AUC12),
                val(x.ICI12),
                pp(x.bias12_pp),
                val(x.transfer_loss) + " " + ci(x.low, x.high, 4),
                val(w.loc[x.model, "IBS"]),
                val(w.loc[x.model, "transfer_loss"]),
            ]
            for x in a[a.aggregation == "fold_mean"].itertuples()
        ],
    )
a = local[(local["sample"] == "au") & (local.aggregation == "fold_mean")]
add(
    f"主队列中有 {(a.transfer_loss > 0).sum()} 个模型的本地 IBS 低于匹配的零样本 IBS，其中 {(a.low > 0).sum()} 个模型的迁移损失区间完全高于零。移除气象全缺者后，各模型本地五折平均 IBS 的绝对变化均小于 0.003。A2 本地平均偏差为 +0.73 个百分点，零样本偏差为 −28.93 个百分点。两者汇总方式不同，按像元加权的本地偏差另见 CSV。本地训练是经验对照，不能当作理论上限。[零样本](phase4_au_zeroshot.csv) · [本地训练](phase4_au_cv.csv) · [逐折指标](phase4_au_folds.csv)"
)
add("## 5　RQ3 未来条件筛选")
add("### 5.1　非参数结果")
add(
    "P0 完整，P1 剔除截至 2025-12 任意再烧，P2 仅留已观测恢复，P1+P2 同时执行。各组均按 KM 首次达到 50% 的月份计算中位数。概率列为百分数，差值为相对相同地区 P0 的百分点变化，区间按原队列火灾成组配对抽样 1,000 次。"
)
rows = []
for (policy, region), part in km.groupby(["policy", "region"], sort=False):
    a = part.iloc[0]
    rows.append(
        [
            region,
            policy,
            a.n,
            a.events,
            int(a["median"]),
            *[f"{100 * x.prob:.2f} ({pp(x.delta_pp)})" for x in part.itertuples()],
            ci(part.iloc[1].low, part.iloc[1].high, 2),
        ]
    )
table(
    "区域|口径|像元|火灾|中位月|6 月（差）|12 月（差）|24 月（差）|12 月差 95% CI",
    sorted(rows, key=lambda a: a[1]),
)
add(
    "澳大利亚 9,749 个随访期再烧像元中，恢复前 40 个，恢复后 9,671 个，另有 38 个未记录到恢复且再烧未成为观察窗内结局。drop_before、drop_after、drop_other 分别只剔除这三类。仅剔除恢复后再烧令 12 月估计下降 1.87 个百分点，剔除恢复前再烧仅改变 +0.05 个百分点。两地 P1 下降的主要来源一致。澳大利亚 P2 的偏差小于西南，两种筛选叠加时偏差可能相互抵消。[三时点全部区间](phase4_au_rq3_nonparam.csv)"
)
add("### 5.2　训练人群变化")
add(
    "P1、P2 仅改变训练和内层验证人群，测试均使用相同的 P0 像元、标签与评估权重。中位差为平均预测生存曲线降至 0.5 的月份减 KM 中位月。表内为折均值。"
)
table(
    "区域|模型|训练|C|IBS|ICI12|偏差12 及 95% CI（百分点）|中位差（月）",
    [
        [
            x.region,
            x.model,
            x.policy,
            val(x.C),
            val(x.IBS),
            val(x.ICI12),
            pp(x.bias12_pp) + " " + ci(x.low_pp, x.high_pp, 2),
            pp(x.median_bias),
        ]
        for x in rq.sort_values(["model", "policy", "region"]).itertuples()
    ],
)
for m in ["A2", "B4"]:
    a = rq[rq.model == m].pivot(index="policy", columns="region", values="bias12_pp")
    add(
        f"{m} 相对 P0 的 12 月偏差变化（百分点）为澳大利亚 P1 {pp(a.R4.P1 - a.R4.P0)}、P2 {pp(a.R4.P2 - a.R4.P0)}，西南 P1 {pp(a.R0.P1 - a.R0.P0)}、P2 {pp(a.R0.P2 - a.R0.P0)}。"
    )
add(
    "区间对应各口径偏差本身。训练样本变化会同时改变内层划分与拟合结果，不能把模型偏差与 KM 人群差直接等同。[两地模型结果](phase4_au_rq3_models.csv)"
)
add("## 6　西南折外归因与合理性检查")
add(
    "仅解释西南主设定 6,015 个折外像元。按原参数、轮次与种子逐折重拟合，最大预测复现差小于 0.000001。Captum 积分梯度以第 12 月累计恢复概率为目标，使用 32 点 Gauss–Legendre 积分。梯度计算使用 FP32，循环网络关闭 cuDNN 以支持评估模式反向传播。先对五个种子的有符号归因求均值，再取绝对值、沿非展示维度求和并跨像元平均。"
)
add(
    "反事实基线为每个像元火前 36 月中相同日历月的有效均值，应用到全部 42 个月。没有同月值时保留缺失标记，整月缺测位置保持不变。时间编码、地形、植被类型和火灾日期固定，dNBR 设为原单位的 0 并按训练折缩放。静态组只反映 dNBR 和对应缺失标记，无法衡量固定地形等变量的独立贡献。火灾月未输入。"
)
table(
    "模型|火后序列占比|月份 ρ|通道 ρ|像元×月份 ρ|像元×通道 ρ|完整性误差中位|误差 P95|FP32 预测 MAE",
    [
        [
            x.model,
            f"{100 * x.post_share:.1f}%",
            val(x.rho_month),
            val(x.rho_channel),
            val(x.rho_pixel_month),
            val(x.rho_pixel_channel),
            f"{x.median_abs_error:.6f}",
            f"{x.p95_abs_error:.6f}",
            f"{x.fp32_mae:.6f}",
        ]
        for x in ig.itertuples()
    ],
)
add(
    "在每个参数张量内部独立随机置换权重，重复完整归因，报告绝对归因与随机版本的 Spearman 相关。完整性误差是有符号归因总和与预测概率差之差的绝对值。火后占比只计算序列部分。三个模型的最高月份均为 +6，最高通道均为 R(t)。但 **A6 月份排序在打乱后仍几乎相同，DDH 通道排序也高度相关，这两项排序不可信**。A2 月份相关 0.597，亦不能排除近期输入、基线和网络结构带来的影响。不能以归因证明生态机制。"
)
for title, file in [
    ("月度绝对归因", "ig_by_month"),
    ("通道绝对归因", "ig_by_channel"),
    ("IGBP 与 dNBR 三分位分组", "ig_by_group"),
    ("补充图，A2 最后一层 CLS 对各月的平均注意力", "attention_A2"),
]:
    add(f"![{title}](../figures/{file}.png)")
add(
    "分组按西南总体 dNBR 三分位，仅作事后描述，缺失者单列。分面纵轴各自缩放。注意力按头、种子和像元平均，仅供补充。[月份](phase4_ig_month.csv) · [通道](phase4_ig_channel.csv) · [分组](phase4_ig_group.csv) · [随机化核查](phase4_ig_check.csv)"
)
add("## 7　测试折规模")
table(
    "方案|折|训练像元|测试像元|测试起始火灾|恢复|删失",
    [
        [x.protocol, x.fold, x.n_train, x.n_test, x.events, x.recovered, x.censored]
        for x in counts.itertuples()
    ],
)
add(
    "fix 为西南时域补正，ig 共用该划分，time 为时间外推，zero 为全量零样本测试，au 和 weather 为澳大利亚主队列及气象敏感性。zero_weather 为同一 weather 测试折并集上的零样本敏感性。P1、P2 沿用 au 测试折。[运行记录](phase4_runs.csv)"
)
add("## 8　异常与待决定事项")
add(
    "澳大利亚有 47 个不可拆分的火灾与空间块连通分量，前两折各仅一个分量。最大折含 26,236 个像元，最小折 1,566 个。保留防泄漏约束后，按 20% 组内留出的验证样本比例也不固定。区间按火灾聚类，未涵盖整片空间区域共同变化的不确定性。论文需明确五折等权与像元加权对应的目标人群。"
)
add(
    "B4 沿用 scikit-survival 梯度提升，在整数月汇总风险集以加速 Cox 损失与梯度，已用含并列时间的测试核对原实现。共完成 72 组内层搜索、2,160 次试验，114 个预测任务和 15 个折级归因任务，44 项测试通过。部分气象与光谱窗口全缺，按训练折填补及缺失指示处理。未基于外推结果进行再校准或模型筛选。是否进一步验证跨区校准、保留哪些探索性归因图待作者决定。未调用 GEE，未进入 Phase 5。"
)
add("### 复现顺序")
add("在项目根目录运行，依赖 Phase 2 与 Phase 3 存档。各训练命令自动跳过已有成功任务。")
add("""~~~powershell
. ./scripts/env.ps1
$env:PYTHONPATH="$PWD"
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
& $py scripts/40_prepare.py
& $py scripts/41_train.py fix:B7:P0 fix:B6:P0
foreach ($model in 'B4','B6','B7','DDH','A2','A6','A8') {
    & $py scripts/41_train.py "time:${model}:P0" "zero:${model}:P0" "au:${model}:P0"
}
& $py scripts/41_train.py au:B4:P1 au:B4:P2 au:A2:P1 au:A2:P2
& $py scripts/46_weather.py
& $py scripts/42_ig.py A2 A6 DDH
& $py scripts/43_nonparam.py
& $py scripts/44_eval.py
& $py scripts/45_ig_summary.py
& $py scripts/47_audit.py
& $py scripts/48_report.py
& $py -m pytest -q
~~~""")
(r / "phase4_report.md").write_text("\n\n".join(out) + "\n", encoding="utf8")
