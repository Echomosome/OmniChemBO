"""Make a compact figure for the complete set of pulse weeks and noise strengths."""
from pathlib import Path
from itertools import product

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parent/"report"
overall = pd.read_csv(REPORT/"overall.csv")
terminal = pd.read_csv(REPORT/"final_reporting.csv")
panels = [
    (overall[overall.strategy=="exclude"],"through_next_gap_delta",
     "A  Use the pre-noise model for the next batch"),
    (overall[overall.strategy=="exclude"],"week7_gap_delta",
     "B  Exclude the flagged batch for the rest of the run"),
    (overall[overall.strategy=="defer"],"week7_gap_delta",
     "C  Skip the flagged readings for one recommendation"),
    (terminal[terminal.strategy=="discard_gp_at_end"],"gap_delta",
     "D  Exclude only when choosing the final condition"),
]
panels.insert(3,(overall[overall.strategy=="keep_once"],"week7_gap_delta",
     "D  Use the post-noise batch, then exclude the readings"))
panels[-1] = (panels[-1][0], panels[-1][1], panels[-1][2].replace("D  ","E  "))
frozen = terminal[terminal.strategy=="freeze_before_gp"].copy()
late = terminal[terminal.strategy=="discard_gp_at_end"].set_index("case")["gap"]
frozen["extra_gap"] = frozen["gap"]-frozen["case"].map(late)
panels.append((frozen,"extra_gap","F  Freeze the final choice before the noisy week"))
fig, axes = plt.subplots(3,2,figsize=(13.6,15.3),layout="constrained")
for ax,(frame,metric,title) in zip(axes.flat,panels):
    table = frame.pivot(index="sigma",columns="flagged_week",values=metric).sort_index()
    values = table.to_numpy()
    scale = max(np.nanmax(np.abs(values)), 0.01)
    im = ax.imshow(values,cmap="RdBu_r",aspect="auto",norm=TwoSlopeNorm(0,-scale,scale))
    ax.set(title=title,xticks=range(7),xticklabels=table.columns,yticks=range(len(table)),
           yticklabels=table.index,xlabel="Week receiving noise",ylabel="Noise SD (yield pp)")
    reference = "Gap change vs updating on all trusted readings (pp)" if metric=="extra_gap" else "Gap change vs using flagged readings (pp)"
    fig.colorbar(im,ax=ax,shrink=.82,label=reference)
    for row,col in product(range(len(table)),range(7)):
        v = values[row,col]
        rgb = im.cmap(im.norm(v))[:3] if np.isfinite(v) else (1,1,1)
        font_color = "white" if np.dot(rgb,[.299,.587,.114]) < .5 else "#16252a"
        label = f"{0. if abs(v)<.005 else v:.2f}" if np.isfinite(v) else "—"
        ax.text(col,row,label,ha="center",va="center",color=font_color,fontsize=8.2)
fig.savefig(REPORT/"compensation.png",dpi=170)
