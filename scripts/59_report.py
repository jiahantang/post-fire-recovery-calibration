from pathlib import Path
import pandas as pd, numpy as np, json
from src.eval.recal import cfg

r = Path("reports")
d = pd.read_csv(r / "phase5_recal_summary.csv")
raw = pd.read_csv(r / "phase5_recal.csv")
p = pd.read_csv(r / "phase5_p2_censoring.csv")


def name(m):
    return m + "-36" if m in ("B6", "B7") else m


out = []


def add(s):
    out.append(s.strip())


def table(header, rows):
    rows = list(rows)
    assert all(len(v) == header.count("|") + 1 for v in rows)
    add(
        "|"
        + header
        + "|\n|"
        + "---|" * (header.count("|") + 1)
        + "\n"
        + "\n".join("|" + "|".join(map(str, v)) + "|" for v in rows)
    )


def sub(z, m, method, pct):
    return d[
        (d.region == z) & (d.model == m) & (d.method == method) & (d.pct == pct)
    ].iloc[0]


def central(z):
    rows = []
    for m in cfg["models"]:
        for pct in (1, 5, 10):
            v = sub(z, m, "cox", pct)
            rows.append(
                [
                    name(m),
                    str(pct) + "%",
                    int(v.n_valid),
                    f"{v.ICI12:.4f}",
                    f"{v.bias12_pp:+.2f} [{v.bias12_pp_low:+.2f}, {v.bias12_pp_high:+.2f}]",
                    f"{v.IBS:.4f}",
                    f"{v.C:.4f}",
                ]
            )
    table("模型|火灾比例|有效次数|ICI12|偏差12（百分点）及重复分位区间|IBS|C", rows)


def contrast(z):
    rows = []
    for m in cfg["models"]:
        cols = [name(m)]
        for q in ["zero", "offset", "cox"] + (["local"] if z == "R4" else []):
            a = sub(z, m, q, 5)
            cols.append(f"{a.ICI12:.4f} / {a.bias12_pp:+.2f}")
        rows.append(cols)
    table(
        "模型|原始|只更新基线|更新基线和斜率" + ("|本地折外" if z == "R4" else ""), rows
    )


add("# DeepRecover Phase 5 · 概率再校准与论文材料")
add("## 1　设计变更记录")
add(
    "运行前在 53155a6 锁定设计。主线为排序表现好并不保证概率准确。两类证据是以未来为条件的筛选和跨区迁移。时序增益作配套结果，所有消融和 landmark 分析均为探索性。随机化检验限制了积分梯度的证据强度，仅保留在补充材料。"
)
add(
    "**主要发现**　澳大利亚使用 5% 的本地火灾同时更新基线与斜率后，七个模型的 12 月平均偏差中位数都落在 −1.10 至 +0.54 个百分点之间。仅更新基线仍低估 9.26–27.42 个百分点。以 A2 为例，完整再校准的偏差中位数接近零，但重复间范围较宽，不能保证任取 5% 都足够。"
)
add(
    "关于筛选，P1 下移、P2 上移是两地非参数结果。模型训练改变后的 P1 偏差方向并不统一。例如，西南 A2 的偏差由 −2.94 变为 −1.92 个百分点，B4 由 +1.11 变为 +0.79 个百分点。C 变化较小并不等于完全不变。西南 A2 在 P0 与 P2 训练下，C 从 0.8814 变为 0.8726，偏差从 −2.94 变为 +1.44 个百分点。时域补正后的西南空间比较中，A2 相对 B7-36 的 ΔIBS 为 −0.00818，95% CI [−0.01095, −0.00524]。见 Fig 8 及[模型层面数据](phase4_au_rq3_models.csv)。"
)
add("## 2　澳大利亚跨区再校准")
add(
    "冻结 Phase 4 西南训练的七个模型，B6 和 B7 使用 36 月头。按 event_id 随机排列后取最接近目标比例的整数场火灾，同一种子按前缀嵌套，方法和模型共享划分。随机种子 0–19。其余整场火灾用于测试。5% 对应 101 场火灾，20 次的校准像元中位数为 2,109，实际范围 1,094–2,996。"
)
add(
    "每个模型以第 12 月恢复概率截到 [10⁻⁷, 1−10⁻⁷] 后的 logit 为唯一分数 r。使用校准集可观察的完整随访和右删失标签，Breslow 处理并列时间。按 S(t)=exp(−H₀(t)exp(βr)) 输出第 1–36 月生存函数。offset 固定 β=1，Cox 联合更新 β 和基线。原预测保留各自整条曲线，Cox 改用固定分数排序，所以即使斜率为正，Antolini C 也可能改变。"
)
add(
    "IBS 按月在 1–36 积分。各方法共享原西南训练人群的删失权重，ICI 根据测试集预测十分位与组内 KM 插值计算。平均偏差是平均预测恢复概率减去 1 − KM。各列先逐次算指标再取中位数，括号为 20 次抽样中有效重复的 2.5% 和 97.5% 分位数，**不属于参数置信区间**。"
)
central("R4")
add("### 5% 校准集对照 · ICI12 / 偏差百分点")
contrast("R4")
add(
    "A2 原始偏差 −28.83，固定斜率 −22.20，联合更新 −0.52 个百分点，后者分位区间为 [−9.33, +7.24]。IBS 从 0.207 降至 0.097，C 从 0.793 降至 0.779。排序没有同步改善。七个模型的斜率中位数介于 0.213 与 0.509，固定斜率 1 的方法没有校正风险分数的尺度。校准集比例增加时各指标不保证单调变化。"
)
add(
    "本地参照取 Phase 4 各像元已有的空间折外预测，在同一批剩余像元上合并评分。它使用了更多本地训练标签，各测试像元的预测来自不同折模型。此处与 Phase 4 五折等权汇总的样本、删失权重和汇总方式均有区别，不能用两个汇总表直接作差。"
)
add("![学习曲线](../figures/paper/fig7.png)")
add("## 3　西南时间外推敏感性")
add(
    "训练期截至 2015 年。对 2016 年起的 211 场火灾、1,271 个像元重复同一流程，5% 为 11 场。无另行训练的时间测试期本地参照。"
)
central("R0")
add("### 5% 校准集对照 · ICI12 / 偏差百分点")
contrast("R0")
add(
    "B7-36 在相同留出集上的偏差中位数由 −13.02 变为 −0.07 个百分点，但联合更新后分位区间为 [−22.38, +10.65]。ICI12 从 0.1295 降至 0.1077，IBS 从 0.1324 升至 0.1350，C 从 0.8471 降至 0.8149。均值偏差接近零不能说明整个概率分布校准良好。"
)
add(
    "1% 与 2% 分别只有 2、4 场校准火灾。完整 Cox 的 140 个模型与种子组合中，两个比例分别有 37、2 次无法估计有限斜率。直接检查每个恢复时刻的风险集是否在两个方向都有可比较分数，避免数值舍入将完全分离误判为有限解。未用测试信息补拟合，失败行保留原因且指标留空。澳大利亚无失败。"
)
add(
    "[逐次结果](phase5_recal.csv) · [五档比例及两种校准法的所有指标与分位数](phase5_recal_summary.csv) · [5% 校准分组点](phase5_curves.csv)"
)
add("## 4　删失与只看已恢复者的偏差")
table(
    "地区|随访|删失比例|P0 恢复率|P2 恢复率|差值及 95% 区间（百分点）",
    [
        [
            x.region,
            "原始" if x.scenario == "observed" else str(x.cutoff) + " 月",
            f"{x.censor_pct:.2f}%",
            f"{x.P0:.2%}",
            f"{x.P2:.2%}",
            f"{x.bias_pp:+.2f} [{x.low:.2f}, {x.high:.2f}]",
        ]
        for x in p.itertuples()
    ],
)
add(
    "按指令列出的五个固定上限统一截断，截断月内的事件保留。随机性来自按起始火灾有放回抽样 200 次。截断到 12 月时，P2 中每个人都已在 12 月内恢复，因而 P2 恢复率必为 100%。这是筛选定义造成的上限。两个真实地区不是随机试验，不能将地区差异完全归因于删失比例。Table 5 沿用此前 1,000 次重采样，Fig 9 使用本次 200 次，区间端点会略有不同。"
)
add("![删失模拟](../figures/paper/fig_p2_censoring.png)")
add("## 5　图表清单")
figs = [
    "样本点按起火年份着色，Natural Earth 仅作底图，原 GAUL 研究范围不变。",
    "设计草稿，时间轴与四条示意轨迹不代表真实观测。",
    "两地区四种口径的 KM 恢复曲线。",
    "比较只剔除恢复前、恢复后或全部再烧的影响。",
    "西南空间与时间外推相对 B7-36 的配对差及区间，各面板横轴范围不同。",
    "西南合并折外校准及澳大利亚 5% 留出对照，澳大利亚按分位组分别取 20 次横纵坐标中位数。",
    "按火灾比例绘制 Cox 学习曲线及同一测试集参照。",
    "两地改变训练口径后偏差与排序的对照。",
    "固定随访上限与两地原始删失点。",
    "探索性消融均值及折间标准差。",
    "探索性 landmark 比较，保留历史 B7 的 60 月头。",
    "积分梯度与权重打乱检验，不能据此断言生态机制。",
    "A2 注意力仅作描述。",
    "澳大利亚空间折的像元与火灾数。",
]
for i, desc in enumerate(figs, 1):
    tag = str(i) if i <= 9 else "S" + str(i - 9)
    file = "fig_p2_censoring" if i == 9 else "fig" + tag
    add(
        f"- Fig {tag}　[PNG](../figures/paper/{file}.png) · [PDF](../figures/paper/{file}.pdf) · [脚本](../scripts/paper/fig{tag}.py)　{desc}"
    )
for tag, desc in zip(
    ["1", "2", "3", "4", "5", "S1", "S2", "S3"],
    [
        "数据来源和变量。",
        "两地逐级排除的像元数。",
        "西南空间主结果及折间标准差。",
        "时间外推与澳大利亚匹配留出比较。",
        "两地非参数 RQ3。",
        "探索性消融。",
        "探索性 landmark 分析。",
        "西南搜索空间与逐折参数，外推参数另见 phase5_transfer_params.csv。",
    ],
):
    add(
        f"- Table {tag}　[CSV](../tables/paper/table{tag}.csv) · [LaTeX](../tables/paper/table{tag}.tex) · [Markdown](../tables/paper/table{tag}.md)　{desc}"
    )
add("## 6　数字与复现检查")
n = len(json.loads(Path("paper/numbers.json").read_text(encoding="utf8")))
add(
    f"[数字登记表](../paper/numbers.json) 共 {n:,} 条。数据行从 1 开始，不含表头。登记字段包含来源、行列、单位、脚本、可用区间。每一条均核对源值与区间端点，并从逐次结果复算中位数及分位数。已核对 4,900 条实验记录、7 个删失设定与 2,761 份再校准矩阵。"
)
add(
    "复现包包含 [README](../README.md)、精确环境锁、冻结预测、[数据字典](../data/release/DATA_DICTIONARY.md)、16 个带校验和的处理后文件、脚本和结果。测试检查了各月生存率、Cox 与独立实现一致性、火灾划分、图件格式和数字。在解压目录使用本机锁定环境独立运行离线流程，49 项测试通过。复算的逐次结果、汇总、删失模拟、空间比较、24 个表格文件、14 张 PNG 及数字登记表与原件逐字节相同。PDF 检查字体和矢量结构，未要求创建时间等元数据一致。未在全新机器重装环境。PNG 为 300 dpi，PDF 使用矢量和 Arial 字体。"
)
add("## 7　异常与待决定事项")
add(
    "1. 旧配置及 Phase 0 报告出现 GEE 项目 ID，旧报告和登记表有机器绝对路径。现使用 GEE_PROJECT 和相对路径。未改写历史提交，分发应使用不含历史的复现压缩包。静态检查不能保证历史仓库可公开。\n2. 未在本阶段调用 GEE 或重新训练深度模型。地区边界图使用 Natural Earth 制图数据。数据许可见[核实清单](../data/release/LICENSE_NOTES.md)，GAUL 的授权与非商业限制仍需作者确认。未对外发布。\n3. 作者需补全 CITATION.cff 作者与引用信息，修改 Fig 2 草稿，按期刊模板编译 LaTeX 表。当前只验证片段结构，未做整篇论文排版。\n4. 小样本时间漂移校准不稳定，概率改善要同时报告重复分位区间。不能用重叠抽样的分位带替代独立验证。"
)
(r / "phase5_report.md").write_text("\n\n".join(out) + "\n", encoding="utf8")
