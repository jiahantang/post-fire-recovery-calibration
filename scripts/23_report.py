from pathlib import Path
import numpy as np,pandas as pd
p=Path('reports')
read=lambda k:pd.read_csv(p/(k+'.csv'))
def tab(cols,rows):
 return '|'+cols+'|\n|'+'---|'*(cols.count('|')+1)+'\n'+'\n'.join('|'+'|'.join(map(str,r))+'|' for r in rows)
def f(x):return f'{x:.4f}' if pd.notna(x) else '未达到'
def ci(a,b):return f'[{a:.4f}, {b:.4f}]'
def desc(r):return f'{r["mean"]:.4f} ± {r.sd:.4f} {ci(r.low,r.high)}'
def diff(r):return f'{r.difference:+.4f} {ci(r.diff_low,r.diff_high)}'
rq=read('rq3_nonparametric')
plus=read('rq3_nonparametric_plus8')
names=['P0','P1','P2','P1+P2']
labels={'drop_before':'仅剔除确认前再烧','drop_after':'仅剔除恢复后再烧','drop_other':'仅剔除其余再烧'}
s=read('baseline_summary')
best=s.reference.iloc[0]
b=s.set_index(['model','metric'])
time=read('temporal').set_index('model')
models=['B'+str(i)+'_P0' for i in range(8)]
titles=['KM','R6 Cox','Cox PH','RSF','梯度提升','DeepSurv','DeepHit','Logistic-Hazard']
e=read('rq3_models').set_index('model')
pool=read('pooled_predictions').set_index('model')
timing=read('training_seconds').set_index(['model','protocol'])
m=read('rq3_mechanism')
rx=read('R4_summary')
meta=read('run_index')
bins=read('tertiles')
mi=read('feature_missing')
a=read('competing_appendix')
folds=read('folds_summary')
raw=read('baseline_folds')
def bias(r):return f'{r.difference_pp:+.3f} [{r.low:.3f}, {r.high:.3f}]'
def rowprob(df,groups):
 return [[labels.get(r.group,r.group),r.month,f'{r.prob:.3%}',bias(r)] for r in df.itertuples() if r.group in groups]
def thin(t):
 return t.replace('_P0','')
def ordered(df):return df[df.month==12]
def delta(name,y):
 a=pd.read_parquet('runs/p2_'+name+'/bootstrap.parquet')[y]
 ref=pd.read_parquet('runs/p2_B1_P0/bootstrap.parquet')[y]
 d=a-ref
 point=b.loc[(name,y),'mean']-b.loc[('B1_P0',y),'mean']
 return f'{point:+.4f} {ci(*np.quantile(d,[.025,.975]))}'
design=Path('docs/SPEC.md').read_text(encoding='utf8').split('## 设计变更记录 2026-12-19')[-1].strip()
features={'ndvi_mean':'火前 NDVI 均值','ndvi_trend':'NDVI 月趋势','ndvi_amp':'月气候态极差','ndvi_cv':'NDVI 变异系数','nirv_mean':'火前 NIRv 均值','dNBR':'火烈度','min_ratio':'火后最低有效恢复比','min_month':'首次最低比所在火后月','R6':'landmark NDVI 恢复比','R_slope':'第 4–6 月恢复比月斜率','nirv_ratio':'landmark NIRv 比','rain_anom':'同期累计雨量距平 mm','temp_anom':'同期均温距平 °C','vpd_max':'火后最大 VPD kPa','soil':'当月表层土壤水','elevation':'高程 m','slope':'坡度 °','aspect_sin':'坡向正弦','aspect_cos':'坡向余弦','fire_sin':'火灾月正弦','fire_cos':'火灾月余弦','fire_year':'火灾年份'}
q12=ordered(rq).set_index('group')
summary=f"""# DeepRecover Phase 2 ｜ 单事件恢复基线与未来筛选偏差

**核心结果**　按内部验证 IBS 预先定义的选择规则，参照模型为 {thin(best)}。在空间五折中，B1 的 Antolini C 为 {b.loc[('B1_P0','C'),'mean']:.4f}，IBS 为 {b.loc[('B1_P0','IBS'),'mean']:.4f}。{thin(best)} 相对 B1 的 ΔC 为 {delta(best,'C')}，ΔIBS 为 {delta(best,'IBS')}。C 越高越好，IBS 越低越好。区间反映已拟合模型的火灾簇抽样不确定性。

12 月时，P1 相对完整队列的差为 {bias(q12.loc['P1'])} 个百分点，P2 为 {bias(q12.loc['P2'])} 个百分点。两种筛选改变的目标人群不同，不能把方向相反的误差视为互相抵消。

## 设计变更记录 2026-12-19

{design}

## A　四种样本口径

从 landmark 起计月。P0、P1 使用 KM 分布分位数。P2 及叠加口径只计算已恢复者的算术均值和中位数，曲线等于经验分布。删失不等于未恢复。下表列出起始火灾数和恢复事件数，二者计量单位不同。

{tab('口径|像元|起始火灾|恢复|25 分位|中位|75 分位|已恢复均值',[[r.group,r.N,r.fires,r.recoveries,r.q25 if r.group in names[:2] else '—',f'{r.median:g}',r.q75 if r.group in names[:2] else '—',f'{r.mean:.2f}' if np.isfinite(r.mean) else '—'] for r in ordered(rq).itertuples() if r.group in names])}

![四条恢复曲线](../figures/rq3_km_compare.png)

差值为各口径减 P0，以百分点表示。抽取完整队列起始火灾簇，有放回抽取 1,000 次，四组共用抽样权重。括号内为百分位 95% 区间。P0 自比为 0。

{tab('口径|月|恢复概率|差值 [95% CI]',rowprob(rq,names))}

**加入 IGBP 8 的敏感性分析**　仅在队列和非参数层面放宽林类，未改变主模型训练口径。完整结果见 [扩展口径](rq3_nonparametric_plus8.csv)。

{tab('口径|N|12 月概率|差值 [95% CI]',[[r.group,r.N,f'{r.prob:.3%}',bias(r)] for r in ordered(plus).itertuples() if r.group in names])}

### P1 机制

761 个全随访再烧像元中，8 个是主队列记录的确认前再烧，690 个在确认恢复后再烧，另 63 个在主分析截尾后再烧，未据此判断恢复先后。三个单独剔除实验的 KM 差值不要求相加等于 P1。

{tab('单独剔除|月|恢复概率|差值 [95% CI]',rowprob(rq,labels))}

{tab('人群|N|观测恢复|KM 中位月|恢复者均值月|恢复者中位月|平均 dNBR（缺失）|平均海拔 m|IGBP 1–5 占比',[[label,r.N,r.observed,r.KM50,f'{r.obs_mean:.2f}',r.obs_median,f'{r.dNBR:.3f} ({r.missing})',f'{r.elevation:.1f}',' / '.join(f'{getattr(r,"lc"+str(i)):.1%}' for i in range(1,6))] for label,r in zip(['恢复后再烧','其余'],m.itertuples())])}

恢复后再烧组必须先恢复，且越早恢复，留给再烧的观察时间通常越长。该组恢复更快、地势更低，混交林更多。单独剔除该组导致的下降超过 P1 总下降，符合未来信息筛选机制。该比较不能解释为再烧的因果效应。

[分层热力图表](rq3_strata.csv) 按 P0 全队列非缺失值定义三分位，仅用于描述，不进入训练。dNBR 切点为 {bins.dNBR.iloc[1]:.4f}、{bins.dNBR.iloc[2]:.4f}，海拔为 {bins.elevation.iloc[1]:.1f}、{bins.elevation.iloc[2]:.1f} 米。缺失值另列。空层不估计，稀疏层请结合 N 和火灾数解读。

## B　输入特征与边界

文件为 data/processed/features_R0_L6_theta0.90.parquet，pixel_id 仅作键。火前 −36 至 −1 月与火后 1 至 6 月，不含火灾月。R 比值以火前同一日历月中位数为分母。趋势为有效观测对真实月偏移的最小二乘斜率，少于两次观测时缺失。季节振幅采用 12 个月气候态中位数的最大值减最小值。CV 采用总体标准差除以均值。气象距平为火后六个月与火前三年同一组日历月的差。dNBR 为火前三月中位数减火后两月最小值，已与原表逐行核对。

{tab('字段|含义|缺失率',[[key,features.get(key,'IGBP '+key[-1]+' 类指示'),f'{rate:.3%}'] for key,rate in mi.itertuples(index=False,name=None)])}

每次拟合均只在相应训练子集估计中位数、缺失指示、常数列筛除及标准化。B1 只把 R6 作为原始预测变量，按统一规则带有其缺失指示。R6 缺失不能解释为零。目标、未来再烧标记、恢复起点、像元和事件编号均不进入模型。

## C　统一评估

MODIS 原生坐标划分约 50 km 方块，将被同一火灾连接的区块合并后按样本量分配五折。固定清单为 data/processed/folds_R0.csv。时间外推按火灾年份 ≤2015 训练，≥2016 测试，允许早期火灾继续随访，属于起火年份外推，不模拟 2015 年底已知标签。

{tab('折|训练 N|测试 N|测试恢复|测试删失|测试火灾|交叠火灾',folds.itertuples(index=False,name=None))}

空间指标为五折等权平均 ± 折间样本标准差。每折内部按事件与区块连通组划出约 20% 的组作验证，所以验证像元数不一定是 20%。有可调参数的模型每个训练任务各做 30 次 Optuna TPE，最小化验证 IBS。固定种子 42 调参，随后用全部外层训练样本重拟合；神经网络在相同选定参数下以 42–46 五个种子重拟合并平均生存函数。B0 没有可调参数，直接估计 KM。B1、B2 在 lifelines 中调 L2，B3、B4 使用 scikit-survival。B5–B7 使用 pycox 模型与 PyTorch 优化，B5 对离散同月事件使用 Breslow 整体风险集，B6 使用单事件 DeepHit 排序和似然，B7 使用 LogisticHazard。完整搜索空间见 scripts/20_fit.py、src/models/baselines.py 和 [运行索引](run_index.csv)。

Antolini C 比较 36 月以内已恢复者和观察时间严格更长者在事件月的生存率，预测并列给半分。删失分布由外层 P0 训练折逆 KM 估计，IPCW Brier 和累积病例/动态对照 AUC 均沿用它。IBS 为第 1–36 月梯形积分除以 35。校准按预测恢复概率十分位切分，相同预测保留在同一组，空组不画。组内观测为 1−KM。ICI 用各组平均预测和观测值构建分段线性校准曲线，两端延用端点，计算个体绝对误差均值。另提供分组 ECE。与 scikit-survival 核对时采用固定风险排序、无时间并列的序列，使普通 C 和动态 C 可比。C 差为 0，Brier 最大绝对差约 1.7×10⁻¹⁶，均低于 0.001。另测交叉风险曲线与配对簇重抽样。

### 主结果

{tab('模型|Antolini C|IBS|12 月 AUC|12 月 ICI',[[f'B{i} {title}',*[desc(b.loc[(n,j)]) for j in ['C','IBS','AUC12','ICI12']]] for i,(n,title) in enumerate(zip(models,titles))])}

[逐指标均值、标准差与区间](baseline_summary.csv) · [逐折结果](baseline_folds.csv) · [五种子结果](seed_metrics.csv) · [校准分组](calibration_bins.csv)

{tab('模型|Brier 3|6|12|24|36|AUC 3|6|12|24|36',[[thin(n),*[f(b.loc[(n,k+str(j)),'mean']) for k in ['BS','AUC'] for j in [3,6,12,24,36]]] for n in models])}

### 与验证集最佳基线的配对比较

参照模型仅按五个内部验证 IBS 均值选出。各折独立按起始火灾有放回抽样，折内同一次抽样同时应用于所有模型，共 1,000 次。以下是本行减参照的均值和百分位 95% 区间，P 为双侧 bootstrap 符号比例加一修正，未作多重比较校正。未重训模型或重估删失权重，校准采用原分箱。不能将区间解释为包含重训、重新选模的不确定性。

{tab('模型|验证 IBS|ΔC|P|ΔIBS|P',[[thin(n),('无调参' if n=='B0_P0' else f(raw[(raw.model==n)&(raw.fold!='time')].valid_ibs.mean())),diff(b.loc[(n,'C')]),f(b.loc[(n,'C'),'p_pair']),diff(b.loc[(n,'IBS')]),f(b.loc[(n,'IBS'),'p_pair'])] for n in models])}

B6 的空间 C 和 IBS 点估计略优于 B7，但两项配对差值区间均跨零。B7 相对 B1 的两个区间均不含零，表明 landmark 恢复比虽有较强预测力，完整人工特征与非线性模型仍有额外预测价值。这个对比同时改变了特征和模型，不能归因于网络架构或原始序列。表中参照行的自比 P 值没有检验意义。

### 时间外推与耗时

时间外推仅一个测试集。训练时间按进程墙钟秒计，含调参、重拟合及生成预测，多个任务可能并行，不能相加视作实际等待时长。括号内为最终拟合及生成预测秒数。各时长的时间外推结果见 [时间外推](temporal.csv)。

{tab('模型|时间 C|时间 IBS|时间 AUC12|时间 ICI12|空间五折合计秒|时间外推秒',[[thin(n),*[f(time.loc[n,j]) for j in ['C','IBS','AUC12','ICI12']],*[f'{timing.loc[(n,k),"seconds"]:.1f} ({timing.loc[(n,k),"fit_seconds"]:.1f})' for k in ['spatial','temporal']]] for n in models])}

时间测试中 B7 的排序表现较强，但其 12 月 ICI 高于 B6 与 B4，训练年份外推时应另看校准。空间折的恢复人数及独立火灾数差异明显。全体折中未出现同一事件同时进入训练和测试的情况。

### 12 月空间折外校准

合并空间折外预测后重新分组，仅用于展示，指标按折计算。B0 在每个折内是常数预测，图中多个点来自折间基线差异。

{chr(10).join(f'![B{i} 12 月校准](../figures/cal_B{i}.png)' for i in range(8))}

## E　改变训练人群，完整 P0 测试

仅改变外层训练样本和相应内部验证子集，各策略分别调参。P2 去掉所有删失，观测恢复均视为完整事件。预测中位月为平均预测生存曲线首次降至 0.5 的月份，差值减去同一测试折 KM 中位月。12 月偏差为预测均值减观察恢复概率，单位百分点。主列按五折等权平均，另列合并 OOF 的偏差与中位月差。超过 36 月写未达到。

{tab('模型|训练|C|IBS|12 月偏差|中位月差|合并偏差|合并月差',[[n[:2],n[3:],f(e.loc[n,'C']),f(e.loc[n,'IBS']),f(100*e.loc[n,'bias12']),f(e.loc[n,'median_bias']),f(100*pool.loc[n,'bias12']),f(pool.loc[n,'median_bias'])] for n in [f'B{k}_P{j}' for k in [2,4] for j in range(3)]])}

P2 在 B2 和 B4 上都使 12 月预测向更高的恢复概率移动。B4 的 12 月偏差从 {100*e.loc['B4_P0','bias12']:.2f} 升至 {100*e.loc['B4_P2','bias12']:.2f} 个百分点，而 C 的变化仅为 {e.loc['B4_P2','C']-e.loc['B4_P0','C']:+.4f}。仅看排序容易遗漏绝对概率偏差。P1 在这两个模型上的影响较小，不能把非参数曲线的差直接当作模型偏差。各策略单独调参，差值也包括训练规模和重新选参的影响。

## 澳大利亚东南外推准备

完整表保留全部 1,200 个气象全缺像元。其中一场火灾有 476 个全缺像元，因此不可能在限额表中保留全部缺测像元。固定种子 42，在各起始火灾内等概率不放回抽样，气象缺失不作为剔除依据；另从同一抽样表剔除全缺像元，并在未限额原表上生成剔除全部 1,200 个的配对版本。原始序列不填补。输出位于 data/processed，按 R4_full_weather、R4_cap 和 R4_cap_weather 后缀配对 cohort、seq、mask。未用 R4 拟合或评估模型。

{tab('版本|像元|火灾|全缺|最小|P25|中位|P75|P90|最大',[[r.version,r.N,r.events,r.missing,r.minimum,r.q25,r.median,r.q75,round(r.p90,1),r.maximum] for r in rx.itertuples()])}

{chr(10).join(f'[{r.version} 每场像元数频数](R4_sizes_{r.version}.csv)' for r in rx.itertuples())}

## 附录与待决定事项

沿用确认月队列，48 月 1−KM 减 Aalen–Johansen 恢复 CIF 为 {a.diff_pp.iloc[47]:.4f} 个百分点。旧标签的 0.061 个百分点不可直接复用。详见 [逐月差异](competing_appendix.csv)。非参数消融没有训练竞争风险网络。

本轮 68 个任务中，62 个有可调参数，共 1,860 次已完成试验。28 项单元测试通过。已核对测试行号、所有 36 列输出和神经网络五种子平均值。部分 NBR 或短窗恢复比没有可用观测，运行时产生空切片警告。保留缺失并按折内规则处理。

请审阅 B1 的解释力、空间与时间结果是否一致、P1 和 P2 选择机制及外推区限额。R0 缺测可能与季节和地形有关，模型比较未解决非随机缺测。结果限于通过基线及 landmark 筛选的像元。Phase 3 尚未启动。

## 复现

项目根目录执行下列 PowerShell 命令。训练脚本跳过已完成任务，严格重跑时在独立干净的项目副本使用相同 Phase 1.5 数据。每个 runs/p2_B编号_口径/oof_surv.parquet 以 pixel_id 为索引，S1–S36 为生存函数，折和时间任务另有子目录。模型运行与指标详见 runs/registry.csv。未请求 GEE。

~~~powershell
. .\\scripts\\env.ps1
$env:PYTHONPATH="$PWD"
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
& $py -m src.data.p2
& $py scripts/20_external.py
& $py scripts/20_rq.py
& $py scripts/20_rq.py --plus8
& $py -m pytest -q -s
foreach ($k in 0..7) {{
    foreach ($s in '0','1','2','3','4','time') {{ & $py scripts/20_fit.py "${{k}}:P0:$s" }}
}}
foreach ($k in 2,4) {{
    foreach ($policy in 'P1','P2') {{ foreach ($s in 0..4) {{ & $py scripts/20_fit.py "${{k}}:${{policy}}:$s" }} }}
}}
& $py scripts/21_evaluate.py
& $py scripts/22_audit.py
& $py scripts/23_report.py
~~~
"""
(p/'phase2_report.md').write_text(summary,encoding='utf8')

