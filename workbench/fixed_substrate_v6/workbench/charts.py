import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go

TEAL='#238478';AMBER='#d99842';INK='#243b50';GRAY='#dce3e9'


def grid(frame,observations,pending,truth=None):
    from .conditions import hover
    descriptions=hover(frame)
    ids=frame.experiment_id.astype(str).tolist();w=math.ceil(math.sqrt(len(ids)))
    seen={r['experiment_id']:r['yield'] for r in observations};pending=set(pending)
    fig=go.Figure()
    if truth is not None:
        fig.add_trace(go.Scatter(x=[i%w for i in range(len(ids))],y=[i//w for i in range(len(ids))],mode='markers',
            marker={'size':24,'symbol':'square','color':[truth[i] for i in ids],'colorscale':'Viridis','colorbar':{'title':'参考产率 %'}},
            text=[f'{descriptions[i]}<br>参考产率：{truth[i]:.2f}%' for i in ids],hovertemplate='%{text}<extra></extra>',name='评测器答案'))
    else:
        for name,color,pred in [('未测',GRAY,lambda i:i not in seen and i not in pending),('本批待揭晓',AMBER,lambda i:i in pending),('已测',TEAL,lambda i:i in seen)]:
            ix=[j for j,i in enumerate(ids) if pred(i)]
            fig.add_trace(go.Scatter(x=[j%w for j in ix],y=[j//w for j in ix],mode='markers',name=name,
                marker={'size':24,'symbol':'square','color':color},
                text=[descriptions[ids[j]]+(f'<br>已测产率：{seen[ids[j]]:.2f}%' if ids[j] in seen else '<br>模型尚未获得产率') for j in ix],
                hovertemplate='%{text}<extra></extra>'))
    fig.update_layout(height=370,margin={'l':15,'r':15,'t':15,'b':10},legend={'orientation':'h','y':1.15},
                      plot_bgcolor='white',paper_bgcolor='white',font={'color':INK})
    fig.update_xaxes(visible=False,range=[-1,w]);fig.update_yaxes(visible=False,autorange='reversed',scaleanchor='x')
    return fig


def convergence(series,evaluator=False,goal=None,weekly=False):
    fig=go.Figure()
    for i,(name,events) in enumerate(series.items()):
        r=[e for e in events if e['kind']=='reveal']
        fig.add_trace(go.Scatter(x=[e['round']+1 if weekly else e['n'] for e in r],y=[e['normalized_gap'] if evaluator else e['best_observed'] for e in r],
                                name=name,mode='lines+markers',line={'shape':'hv','width':2.5,'color':[TEAL,'#4277b5',AMBER,'#9467bd'][i%4],'dash':['solid','dash','dot','dashdot'][i%4]}))
    if goal is not None and not evaluator:
        fig.add_hline(y=goal,line_dash='dash',line_color='#b53939',annotation_text=f'候选池最高产率 Goal={goal:.2f}%')
        for v in [1,2,5]:fig.add_hline(y=goal-v,line_dash='dot',opacity=.3,annotation_text=f'Goal−{v}pp')
    fig.update_layout(height=340,margin={'l':35,'r':15,'t':15,'b':35},xaxis_title='周数（首周为初始化）' if weekly else '已完成实验数',
                      yaxis_title='归一化已试最好差距 ↓' if evaluator else '最高观测产率 / % ↑',
                      plot_bgcolor='#f8fafb',paper_bgcolor='white',legend={'orientation':'h','y':-0.27},font={'color':INK})
    return fig


def prediction_chart(pred,observations,pending):
    seen={r['experiment_id'] for r in observations};pending=set(pending)
    d=pd.DataFrame(pred);d=d[~d.ids.isin(seen)]
    fig=go.Figure()
    for label,color,mask in [('其他未测条件',GRAY,~d.ids.isin(pending)),('本批建议',AMBER,d.ids.isin(pending))]:
        g=d[mask];fig.add_trace(go.Scatter(x=g['mean'],y=g.sd,mode='markers',name=label,text=g.ids,
            marker={'color':color,'size':10},hovertemplate='%{text}<br>预测 %{x:.2f}%<br>标准差 %{y:.2f}pp<extra></extra>'))
    fig.update_layout(height=320,xaxis_title='预测产率 / %',yaxis_title='后验标准差 / pp',margin={'l':35,'r':15,'t':15,'b':40},
                      plot_bgcolor='#f8fafb',legend={'orientation':'h','y':1.15})
    return fig
