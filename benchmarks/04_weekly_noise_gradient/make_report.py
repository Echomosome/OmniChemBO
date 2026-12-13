"""Create a self-contained Chinese results viewer and validate source overlap."""
from run import BASE,SOURCE,CASES,OLD_CASES
import json,zipfile
import numpy as np
import pandas as pd
from pathlib import Path
out=BASE/'report'
overall=pd.read_csv(out/'overall.csv')
by=pd.read_csv(out/'by_algorithm.csv')
with zipfile.ZipFile(SOURCE) as archive:
    old=pd.read_csv(archive.open('report/summary.csv'))
keys=['init','gp','acq','case']
paired=by.merge(old,on=keys)
assert len(paired)==12*22
errs={}
for left,right in [('best_w4','gap_w4'),('best_w7','gap_w7'),('observed','observed_gap'),('posterior','posterior_gap'),('hit1_x','hit1_y')]:
    err=np.max(np.abs(paired[left]-paired[right]))
    errs[left]=float(err)
    assert err<2e-5
audit=json.loads((out/'audit.json').read_text())
audit.update(reused_scenarios=22,new_scenarios=49,reused_summary_rows=len(paired),maximum_absolute_differences=errs)
(out/'audit.json').write_text(json.dumps(audit,indent=2))
data=pd.concat([overall.assign(setup='总体'),by.assign(setup=by.gp+' / '+by.acq+' / '+by.init)])
cols=['setup','sigma','pulse_week','next_overlap','overlap_lo','overlap_hi']
for m in ['best_w'+str(i) for i in range(1,8)]+['observed','posterior','hit1']:
    cols.extend([m,'delta_'+m,'delta_'+m+'_lo','delta_'+m+'_hi'])
js=data[cols].to_json(orient='records',double_precision=6,force_ascii=False)
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单周产率噪声回放实验</title>
<style>*{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;color:#132f38;background:#f5f5ee;margin:0}main{max-width:1140px;margin:auto;padding:36px 24px}h1{font-size:34px;margin:0}h2{font-size:21px}label{display:inline-grid;gap:4px;margin:0 16px 8px 0;font-size:14px}select{padding:7px;font:inherit;border:1px solid #7a969b;background:white;border-radius:4px}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}td,th{padding:6px;text-align:center;border-bottom:1px solid #d2d9d4}th{background:#e5eeea}td:focus,td:hover{outline:2px solid #347a7a}#detail{min-height:1.6em;font-weight:600}.tbl{overflow:auto}p{max-width:90ch}small{color:#425d62}</style><main>
<h1>单周产率噪声的影响</h1>
<p>每条轨迹只扰动一周的 10 个产率读数。列表示加噪周，行表示高斯噪声标准差，单位为产率百分点。每种设置都与同任务、同种子、同算法的无噪声轨迹配对。</p>
<label>算法组合<select id="setup"></select></label><label>指标<select id="metric"><option value="best_w7">第 7 周发现差距</option><option value="best_w4">第 4 周发现差距</option><option value="observed">按最高实测读数报告的差距</option><option value="posterior">按最高 GP 后验均值报告的差距</option><option value="hit1">第 7 周距最优不超过 1 pp 的比例</option><option value="next_overlap">紧接下一批的重合数</option></select></label><label>显示<select id="mode"><option value="delta">相对无噪声的变化</option><option value="abs">绝对水平</option></select></label>
<p id="desc"></p><div class="tbl"><table><thead><tr><th>标准差</th>TABLEHEAD</tr></thead><tbody id="body"></tbody></table></div><p id="detail" aria-live="polite">选择表内数值查看配对区间。</p>
<h2>如何解读</h2><p>发现差距等于全表最高产率减去已做实验中最高的原表产率。报告差距按指定规则从 70 个已测条件中挑一个，再用原表给这个条件评分。差距的变化为正表示变差。重合数为 0–10，第 7 周之后没有下一批。</p><p>每个组合、每种日程覆盖 28 个任务，每任务重复 32 个种子。先在各反应家族内等权平均任务，再等权平均三个家族。“总体”额外等权平均 12 种算法组合。区间使用固定任务上的 5,000 次配对种子块 bootstrap，未经多重比较校正。</p></main>
<script>const data=DATA;const $=id=>document.getElementById(id); const groups=[...new Set(data.map(r=>r.setup))];for(const g of groups){$('setup').add(new Option(g,g))}
const fmt=x=>x==null?'—':x.toFixed(2);
function render(){const group=$('setup').value,m=$('metric').value,ov=m==='next_overlap',delta=$('mode').value==='delta'&&!ov; $('mode').disabled=ov;const scale=m==='hit1'?100:1;const rows=data.filter(x=>x.setup===group),base=rows.find(x=>x.sigma===0);const key=delta?'delta_'+m:m;const ci=ov?'overlap':'delta_'+m;const units=ov?'个':m==='hit1'?($('mode').value==='delta'?'个百分点':'%'):'个产率百分点';$('desc').textContent=ov?'下一批与无噪声对照共有多少个条件。数值越低，选点变化越大。':'无噪声对照为 '+fmt(base[m]*scale)+(m==='hit1'?'%':' 个产率百分点')+'。当前单元格单位为'+units+'。';$('body').replaceChildren();$('detail').textContent='选择表内数值查看配对区间。';const sigmas=[...new Set(rows.filter(r=>r.sigma>0).map(r=>r.sigma))].sort((a,b)=>a-b);for(const s of sigmas){const tr=document.createElement('tr');tr.innerHTML='<th>'+s+'</th>';for(let w=1;w<=7;w++){const r=rows.find(x=>x.sigma===s&&x.pulse_week===w);const td=document.createElement('td');td.textContent=r[key]==null?'—':fmt(r[key]*scale);if(r[key]!=null){td.tabIndex=0;const val=ov?r[m]:r['delta_'+m];const txt='第 '+w+' 周，噪声标准差 '+s+'。'+(ov?'下一批重合数':'相对无噪声的变化')+' '+fmt(val*scale)+'，95% 配对区间 ['+fmt(r[ci+'_lo']*scale)+', '+fmt(r[ci+'_hi']*scale)+']。';td.title=txt;td.onfocus=td.onclick=()=>{$('detail').textContent=txt};}tr.append(td)}$('body').append(tr)}}for(const id of ['setup','metric','mode'])$(id).onchange=render;render();</script></html>"""
(out/'结果.html').write_text(html.replace('TABLEHEAD',''.join(f'<th>第 {i} 周</th>' for i in range(1,8))).replace('const data=DATA','const data='+js),encoding='utf-8')
