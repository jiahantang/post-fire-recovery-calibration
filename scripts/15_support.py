"""Supplement report with the observed fold diagnostics and missing weather counts."""
from pathlib import Path
import pandas as pd,numpy as np
p=Path('reports')
f=pd.read_csv(p/'feasibility.csv')
counts=[]
for row in f.itertuples():
    region='sw' if row.region=='R0' else row.region
    suffix='_theta0.90_plus8' if row.group=='plus8' else ''
    a=np.load(f'data/processed/seq_{region}_L6{suffix}.npy',mmap_mode='r')
    # A meteorological channel is unavailable for the whole 42-month window.
    unavailable=np.concatenate([(~np.isfinite(a[i:i+4096,:,4:8])).all(axis=1) for i in range(0,len(a),4096)])
    counts.append([row.region,row.group,len(a),unavailable.any(1).sum(),*unavailable.sum(0)])
w=pd.DataFrame(counts,columns=['region','group','N','any_channel','temp','precip','soil','vpd'])
w.to_csv(p/'weather_coverage.csv',index=False)
print(w.to_string(index=False))
def explain(r):
    if r.min_groups==0:return f'{r.region} 的主口径存在没有再烧的测试折。'
    return f'{r.region} 的主口径每折至少有 {r.min_pixels} 个再烧像元、{r.min_groups} 个独立起始火灾。'
text=''.join(explain(r) for r in f[f.group=='forest'].itertuples())
r4=pd.read_parquet('data/processed/cohort_R4_L6_theta0.90.parquet')
sizes=r4.loc[r4.event_type==2,'event_id'].value_counts()
text+=f' R4 主口径的 {sizes.sum()} 个再烧像元中，{sizes.iloc[0]} 个（{sizes.iloc[0]/sizes.sum():.1%}）来自同一场起始火灾（event_id {sizes.index[0]}）。R4 的独立来源相对更多，但单场火灾对结果影响可能很大。扩展口径经过抽样，不能直接用其绝对数量判断放宽林类的效应。'
text+='\n\nR4 合并时出现全缺失气象通道的标准化警告。以下人数表示至少一条标准化气象通道 42 个月均缺失（原值缺失或基线无有效标准差）。保留掩码，未据此排除样本。各变量详见 [weather_coverage.csv](weather_coverage.csv)。\n\n'
text+='|区域|口径|人数|占比|\n|---|---|---:|---:|\n'+'\n'.join(f'|{r.region}|{r.group}|{r.any_channel}|{r.any_channel/r.N:.3%}|' for r in w.itertuples())
text+='\n\nR0 逐月复算主队列全部标签。R6 对两口径全部候选、R4 每口径随机 1,000 个候选，按原始 CSV 独立核验入组、结局、时间与恢复起点。两区所有候选的首火日期与月表一致。\n\n'
file=p/'phase1_5_report.md'
body=file.read_text(encoding='utf8')
if 'weather_coverage.csv' not in body:
    body=body.replace('## 复现',text+'## 复现').replace('& $py scripts/15_report.py','& $py scripts/15_report.py\n& $py scripts/15_support.py')
    file.write_text(body,encoding='utf8')
