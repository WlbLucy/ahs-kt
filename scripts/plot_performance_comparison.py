"""Plot only complete reproduced mean±SD entries from the thesis comparison table."""
from pathlib import Path
import ast,re,json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
R=Path(__file__).resolve().parents[1];O=R/'reports/2026-11-23/figures'
cn=FontProperties(family='DejaVu Sans')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.linewidth':.65,'svg.fonttype':'path','pdf.fonttype':42})
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--data',default='reports/2026-11-23/performance_comparison_data.json');parser.add_argument('--out',default='reports/2026-11-23/figures');args=parser.parse_args()
O=Path(args.out);O.mkdir(parents=True,exist_ok=True)
data={}
for row in json.loads(Path(args.data).read_text()):
 data.setdefault(row['dataset'],[]).append({k:v for k,v in row.items() if k!='dataset'})
order=['DKT','DKT+','DKVMN','DeepIRT','SKVMN','SAKT','SAINT','AKT','SimpleKT','ATKT','AT-DKT','qDKT-base','GKT','DIMKT','LBKT','DTransformer','Q-MCKT','AHS-KT','AHS-KT 改进','AHS-KT-S','AHS-KT-S2']
allrows=[]
for ds,items in data.items():
 items.sort(key=lambda r:order.index(r['model']) if r['model'] in order else 15)
 # Deduplicate additional improved model matches.
 items=list({r['model']:r for r in items}.values());n=len(items)
 fig,axs=plt.subplots(1,3,figsize=(6.5,max(4.1,n*.29+1.0)),sharey=True)
 fig.subplots_adjust(left=.20,right=.99,bottom=.10,top=.93,wspace=.18)
 for j,(ax,metric,lim) in enumerate(zip(axs,['AUC','ACC','RMSE'],[1.25,1.25,.70])):
  means=np.array([r['mean'][j] for r in items]);sds=np.array([r['sd'][j] for r in items]);best=(np.min(means) if j==2 else np.max(means));yy=np.arange(n)
  for i,r in enumerate(items):
   name=r['model'];color='#5D88BC' if name.startswith('AHS-KT') else '#F0D8D8' if name=='LBKT' else '#B4A8CC' if name=='DIMKT' else '#D8F0F0' if name in ['AKT','SimpleKT','Q-MCKT'] else '#CCD8F0'
   win=abs(means[i]-best)<1e-9
   ax.barh(i,means[i],height=.64,color=color,edgecolor='#303030' if win else '#8A99A7',linewidth=1.0 if win else .4,zorder=2)
   ax.errorbar(means[i],i,xerr=sds[i],fmt='none',ecolor='#303030',capsize=2,lw=.7,zorder=3)
   ax.text(lim*.99,i,f'{means[i]:.4f}',ha='right',va='center',fontsize=9.4,fontweight='bold' if win else 'normal',color='#303030',zorder=4)
  ax.set_xlim(0,lim);ax.set_ylim(n-.5,-.7);ax.set_title(metric+(' ↓' if j==2 else ' ↑'),fontproperties=FontProperties(family='DejaVu Sans',size=11),pad=10)
  ax.set_xticks([0,.5,1] if j<2 else [0,.25,.5]);ax.tick_params(axis='x',labelsize=8.5);ax.grid(axis='x',color='#D5DADF',lw=.5,ls='--',zorder=0);ax.tick_params(axis='y',length=0);ax.spines[['top','right']].set_visible(False)
 axs[0].set_yticks(range(n),[r['model'].replace('AHS-KT 改进','AHS-KT residual') for r in items])
 for label,r in zip(axs[0].get_yticklabels(),items):
  label.set_fontsize(10);label.set_fontweight('bold' if r['model'].startswith('AHS-KT') else 'normal')
  if '改进' in r['model']:label.set_text('AHS-KT residual')
 name='fig4-performance-'+{'2009':'as09','2012':'as12','Junyi':'junyi'}[ds]
 for ext in ['png','svg','pdf']:fig.savefig(O/(name+'.'+ext),dpi=350,bbox_inches='tight',facecolor='white')
 plt.close(fig)
 for r in items:allrows.append({'dataset':ds,**r})
 print(ds,n,[r['model'].replace('AHS-KT 改进','AHS-KT residual') for r in items])
