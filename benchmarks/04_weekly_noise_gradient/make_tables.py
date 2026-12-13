"""Make readable 7 by 10 tables of weekly effects for the complete benchmark."""
from pathlib import Path
import pandas as pd
out=Path(__file__).resolve().parent/'report'
df=pd.read_csv(out/'overall.csv')
noisy=df[df.sigma>0]
groups=[('delta_best_w4','第 4 周发现差距增加量'),('delta_best_w7','第 7 周发现差距增加量'),('delta_observed','按最高读数报告时的差距增加量'),('delta_posterior','按 GP 后验均值报告时的差距增加量'),('next_overlap','下一批与无噪声选择的重合数'),('delta_hit1','距最优不超过 1 个百分点的达标率变化（百分点）')]
text=['# 单周加噪的影响','表中各列标记唯一加噪的周次。差距变化相对同一任务、算法和种子下的无噪声回放，单位为产率百分点；正值表示损失增加。三类反应家族等权，12 种算法组合等权。重合数的上限是 10，第 7 周之后没有下一批。']
for m,label in groups:
    table=noisy.pivot(index='sigma',columns='pulse_week',values=m).sort_index()
    if m=='delta_hit1':table=table*100
    text+=['## '+label,'| 噪声标准差 | '+' | '.join(f'第 {i} 周' for i in range(1,8))+' |','|---:|'+'---:|'*7]
    for sigma,row in table.iterrows():
        vals=['—' if pd.isna(x) else f'{x:.2f}' if abs(x)>=0.005 else '0.00' for x in row]
        text.append('| '+str(sigma)+' | '+' | '.join(vals)+' |')
    text.append('')
(out/'各周对照.md').write_text('\n'.join(text),encoding='utf-8')
