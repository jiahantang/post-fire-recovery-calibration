from pathlib import Path
import pandas as pd
import numpy as np

r = Path("reports")


def read(name):
    return pd.read_csv(r / f"phase3_{name}.csv")


b = read("baseline_check")
main = read("main")
pair = read("paired")
land = read("landmark").sort_values(["L", "model"])
rq = read("rq3").sort_values(["model", "policy"])
tr = read("training")
out = []


def add(s):
    out.append(s.strip())


def table(header, rows):
    add(
        "|"
        + header
        + "|\n|"
        + "---|" * (header.count("|") + 1)
        + "\n"
        + "\n".join("|" + "|".join(map(str, row)) + "|" for row in rows)
    )


def interval(x):
    return f"[{x.low:.5f}, {x.high:.5f}]"


def stat(m, q):
    return main[(main.model == m) & (main.metric == q)].iloc[0]


def delta(m, q):
    return pair[(pair.model == m) & (pair.metric == q)].iloc[0]


def desc(x):
    return f"{x['mean']:.4f} ± {x.sd:.4f}"


def fmt(x):
    return f"{x:.4f}"


add("# DeepRecover Phase 3 · 中国西南森林恢复")
add("## 0　Phase 2 补充")
add("### 空间五折校准")
add(
    "ICI 越小越好。偏差为平均预测恢复概率减去 1 − KM 生存率，单位为百分点。每折分别计算后等权平均。"
)
table(
    "模型|ICI6|偏差6|ICI12|偏差12|ICI24|偏差24",
    [
        [x.model, *[f"{v:+.3f}" if i % 2 else fmt(v) for i, v in enumerate(x[1:7])]]
        for x in b.itertuples(index=False)
    ],
)
add(
    "B6 的空间 C 最高，三个时点的 ICI 点估计也最低。12 月 B6 与 B7 的平均偏差方向不同。这里比较的是模型表现，无法从中单独识别排序损失的影响。"
)
add("### 时间外推与空间五折")
table(
    "模型|空间 C|时间 C|空间 IBS|时间 IBS|空间 ICI12|时间 ICI12",
    [[x.model, *map(fmt, x[7:])] for x in b.itertuples(index=False)],
)
add(
    "时间外推沿用火灾年 ≤ 2015 训练、≥ 2016 测试。B4 的时间外推 ICI12 最低。B7 的 ICI12 从 0.0379 升到 0.0810。时间测试只有一次划分，不参与本阶段选模。"
)
x = delta("A2", "IBS")
decision = "时序模型有额外价值" if x.high < 0 else "未显示显著优势"
add("## 1　预先指定的主比较")
add(
    f"**{decision}。** A2 的 IBS 为 {stat('A2', 'IBS')['mean']:.5f}，B7 为 {stat('B7', 'IBS')['mean']:.5f}。A2 − B7 的 ΔIBS 为 **{x.delta:+.5f}**，配对 95% CI 为 **{interval(x)}**。"
)
add(
    "提交 5773059 在训练前锁定了判据。只有区间上端严格小于零才支持额外价值。B7 是 Phase 2 按内部验证 IBS 选定的 Logistic-Hazard。次要指标与消融不改变判定。"
)
table(
    "模型减 B7|指标|差值|配对 95% CI",
    [
        [m, q, f"{delta(m, q).delta:+.5f}", interval(delta(m, q))]
        for m in ["A2", "A3", "DDH"]
        for q in ["IBS", "C", "AUC12", "ICI12"]
    ],
)
add(
    "云南和四川，IGBP 1–5，θ=0.90，L=6。6,015 个像元进入风险集，恢复按第三次有效达标确认，再烧按删失处理。时间从 landmark 次月起计。沿用 Phase 2 的 folds_R0.csv，检查文件哈希以及火灾和约 50 km 空间块不跨折。按折内 event_id 有放回抽样 1,000 次，各模型共享抽样次数与顺序，每次取五折均值，再取 2.5% 和 97.5% 分位。区间反映给定折外预测的火灾抽样变异，未重新训练模型。已重算并核对 B7 的全部配对抽样值。"
)
add("## 2　主表与消融")
names = dict(
    B0="KM",
    B1="R(L) Cox",
    B2="Cox PH",
    B3="随机生存森林",
    B4="梯度提升",
    B5="DeepSurv",
    B6="DeepHit",
    B7="Logistic-Hazard",
    DDH="Dynamic-DeepHit",
    A1="仅序列",
    A2="Transformer + 静态",
    A3="A2 + 人工特征",
    A4="无气象",
    A5="仅火前序列及静态，去 dNBR",
    A6="GRU",
    A7="TCN",
    A8="PMF 头",
)
table(
    "模型|输入或结构|IBS ↓|Antolini C ↑|AUC12 ↑|ICI12 ↓",
    [
        [m, n, *[desc(stat(m, q)) for q in ["IBS", "C", "AUC12", "ICI12"]]]
        for m, n in names.items()
    ],
)
add(
    "表中为五折均值 ± 样本标准差。IBS 用训练人群估计删失分布，按 IPCW 在 1–36 月积分。ICI 对预测概率十分位的组内 KM 观测值线性插值后取平均绝对误差。详见[各指标与置信区间](phase3_main.csv)和[配对差值](phase3_paired.csv)。"
)
add("### 相对 A2 的变化")
table(
    "设置|IBS 差值|C 差值",
    [
        [
            m,
            *[
                f"{stat(m, q)['mean'] - stat('A2', q)['mean']:+.5f}"
                for q in ["IBS", "C"]
            ],
        ]
        for m in names
        if m.startswith("A") and m != "A2"
    ],
)
add(
    "A3 将人工特征与静态特征去重后一起编码。A4 移除全部四个气象通道和对应标记。A5 保留地形、植被类型及火灾日期，去掉所有火后观测和依赖火后 NBR 的 dNBR，仍在同一 L=6 风险集评估。以上差值为探索性描述。\n\nA2 和 A3 相对 B7 的 IBS 区间均完全低于零。A3 加入人工特征后未进一步降低 IBS。A5 的 IBS 增加 0.04741，是预测表现下降最多的消融，说明火后早期信息对预测很重要。删除气象的 A4 与 A2 很接近。A8 的 IBS 点估计最低，A6 和 DDH 也低于 A2，因此主结果不能证明 Transformer 优于其他时序架构。A2 的 12 月 ICI 比 B7 高 0.00473，差值区间含零，未见校准改善。"
)
add(
    "![DeepRecover 校准](../figures/cal_deeprecover.png)\n\n![Dynamic-DeepHit 校准](../figures/cal_ddh.png)"
)
add(
    "校准图将五折预测合并后重新分十分位，横轴为预测恢复概率，纵轴为组内 1 − KM。表中 ICI 按折计算。"
)
add("## 3　Landmark 敏感性")
table(
    "L|像元|起始火灾|模型|IBS|C|IBS 降低量|C 提升量",
    [
        [x.L, x.N, x.events, x.model, *map(fmt, [x.IBS, x.C, x.gain_IBS, x.gain_C])]
        for x in land.itertuples()
    ],
)
add(
    "提升均相对同一 L 的 B1，正数表示更好。L=3 和 12 按火灾与空间块的连通分量各自生成 folds_R0_L3.csv 和 folds_R0_L12.csv。随 L 增大，已确认恢复者退出风险集，三个队列不能视为同一人群在不同观测长度下的配对结果。A2 在三个 L 下的 IBS 点估计均低于 B7，相对 B1 的改善在 L=6 最大。L=12 时 DDH 的 IBS 最低。"
)
add("## 4　RQ3 训练筛选偏差")
add(
    "P0 为完整训练人群，P1 去掉全随访期有再烧者，P2 只留观察到恢复者。内层划分在各自训练人群中完成。所有测试折均使用完整 P0 及正确标签，评估权重使用相同的 P0 训练折。B4 沿用 Phase 2 预测。"
)
table(
    "模型|口径|C|IBS|ICI12|12 月偏差（百分点）|95% CI|中位时间差（月）|可估折数",
    [
        [
            x.model,
            x.policy,
            *map(fmt, [x.C, x.IBS, x.ICI12]),
            f"{x.bias12_pp:+.2f}",
            f"[{x.low_pp:.2f}, {x.high_pp:.2f}]",
            f"{x.median_bias:+.2f}",
            x.median_folds,
        ]
        for x in rq.itertuples()
    ],
)
add(
    "中位差取每折平均预测生存曲线首次降至 0.5 的月份减 KM 中位月，再跨折平均。区间按火灾重采样，同步重新计算预测均值及 KM。下图的误差线对应各口径自身的偏差。"
)
add("![两种模型的 12 月校准偏差](../figures/rq3_models_compare.png)")
for m in ["A2", "B4"]:
    v = rq[rq.model == m].set_index("policy").bias12_pp
    add(
        f"{m} 相对 P0 的 12 月偏差变化为 P1 {v.P1 - v.P0:+.2f} 个百分点、P2 {v.P2 - v.P0:+.2f} 个百分点。"
    )
add(
    "P2 令两种模型的平均预测都向高恢复概率移动，两者的 IBS 同时变差。A2 从低估转为轻度高估，其 P2 偏差区间含零。P1 对两种模型的影响方向不同。\n\n## 5　参数规模与训练开销"
)


def span(s):
    if s.isna().all():
        return "—"
    return str(int(s.min())) if s.min() == s.max() else f"{s.min():.0f}–{s.max():.0f}"


table(
    "L|口径|模型|参数或系数|树数|调参及重拟合总秒数|其中重拟合及预测秒数",
    [
        [
            l,
            p,
            m,
            span(v.parameters),
            span(v.trees),
            f"{v.seconds.sum():.1f}",
            f"{v.fit_seconds.sum():.1f}",
        ]
        for (l, p, m), v in tr.groupby(["L", "policy", "model"], sort=False)
    ],
)
add(
    "神经网络按单个拟合模型的可训练标量计，Cox 按回归系数计。KM 没有固定维度的回归参数，树模型报告树数。范围反映折间差异。各项为五折进程墙钟秒数之和，并行任务共享硬件，不能将总和当作实际等待时间。[逐折明细](phase3_training.csv)"
)
add(
    "主模型将火前 36 个月及火后 6 个月拼接，跳过火灾月。保留像元火前基准，光谱与恢复比按训练子集标准化，静态缺失按训练子集中位数填补。逐通道标记缺失，全部测量缺失的月份屏蔽注意力键。两层四头 Transformer 取 CLS，宽度 64，dropout 0.2，使用可学习位置与相对火灾月编码。静态和融合各用两层 MLP。离散风险按右删失似然训练，36 月以后的恢复仅贡献存活至 36 月的概率。"
)
add(
    "新增 95 个折级任务，每个 30 次 Optuna TPE 搜索，共 2,850 次。内层按空间与火灾连通分量随机留出 20% 组，种子 42。新序列模型采用 AdamW、BF16 混合精度和验证 IBS 早停，耐心 15，最多 50 轮。按最佳轮次在整个外层训练折重新拟合，种子 42–46，平均生存函数。B1 仅重拟合一次，B7 复用 Phase 2 的优化与轮次搜索。"
)
add("## 6　异常与待决定事项")
add(
    "1. B7 保留 Phase 2 的 60 月训练头，取前 36 月评估。新模型按要求直接训练 36 月。主比较包含输入和训练时域的共同变化，不能单独归因于编码器。\n2. Dynamic-DeepHit 为固定 landmark、单事件的 PyTorch 适配，未验证与官方 TensorFlow 实现逐值等价。见[对应关系及未实现部分](../docs/ddh_reimplementation.md)。\n3. B1 调参中有候选出现低方差和收敛警告。按入选参数复跑 10 个内层拟合与 10 个最终拟合，均仅有 pandas 兼容性提醒，最终预测与存档一致。见[逐折核查](phase3_cox_check.csv)。L=12 仅有 3 个 R 缺失样本，其缺失指示系数不宜解读。\n4. 部分人工特征遇到空窗口。B7 的只读 NumPy 数组触发张量转换警告，训练仅索引读取输入。缺测保留标记，检查折外预测有限且单调。\n5. 消融及不同 L 的比较用于描述，未做多重检验调整。论文如何呈现探索性结果待作者决定。本阶段未调用 GEE，未进行解释性分析或澳大利亚外推。"
)
add("### 复现")
add(
    "在项目根目录使用 Phase 2 环境与本地数据。训练脚本跳过已成功的折，独立重跑需保留原始预测的备份并使用空的 Phase 3 运行目录。"
)
add("""~~~powershell
. ./scripts/env.ps1
$env:PYTHONPATH="$PWD"
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
& $py scripts/30_prepare.py
& $py scripts/31_train.py A2:6:P0 DDH:6:P0 A1:6:P0 A3:6:P0 A4:6:P0 A5:6:P0 A6:6:P0 A7:6:P0 A8:6:P0 A2:6:P1 A2:6:P2
& $py scripts/31_train.py B1:3:P0 B7:3:P0 A2:3:P0 DDH:3:P0 B1:12:P0 B7:12:P0 A2:12:P0 DDH:12:P0
& $py -m pytest -q
& $py scripts/32_eval.py
& $py scripts/33_audit.py
& $py scripts/35_check_cox.py
& $py scripts/34_report.py
~~~""")
(r / "phase3_report.md").write_text("\n\n".join(out) + "\n", encoding="utf8")
