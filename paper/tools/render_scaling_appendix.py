# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# Fixed-compute and context curves → LineTrend/plot_sweep.py → param inherit
# Loss grid → heatmap/plot_comparison.py → param inherit
# Native evidence mappings preserve all measured data; no template demonstration data.
"""Compact CVPR appendix C: one canonical renderer, immutable scientific inputs."""
from pathlib import Path
from frozen_plot_sources import MG_LOWEST_COMPUTE, read_csv as read
import argparse,csv,json,hashlib
from statistics import median
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
mpl.rcParams.update({
 "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","Liberation Sans"],
 "font.size":8,"axes.titlesize":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,
 "legend.fontsize":8,"figure.titlesize":9,"axes.spines.top":False,"axes.spines.right":False,
 "axes.linewidth":0.6,"xtick.direction":"out","ytick.direction":"out",
 "xtick.major.width":0.6,"ytick.major.width":0.6,"legend.frameon":False})
CATEGORICAL=["#2166AC","#B2182B","#1B7837","#F1A340","#762A83","#666666"]
CATEGORICAL_EXTENDED=["#2166AC","#B2182B","#1B7837","#F1A340","#762A83","#666666","#4393C3","#D6604D","#5AAE61","#B35806","#9970AB","#999999"]
DIVERGING=["#2166AC","#F7F7F7","#B2182B"];SEQUENTIAL=["#F7FBFF","#6BAED6","#08306B"]
ACCENT_RED="#B2182B";GREY="#999999";BLACK="#222222"
mpl.rcParams.update({"pdf.fonttype":42,"svg.fonttype":"none","savefig.bbox":"tight","savefig.dpi":300})
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,ListedColormap,BoundaryNorm,LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator,LogFormatterMathtext,MaxNLocator
ROOT=Path(__file__).resolve().parents[2];W=6.875
# The project already ships this embeddable font; avoid a silent system-font fallback.
from matplotlib import font_manager
for font in (ROOT/'paper/fonts').glob('*.ttf'):font_manager.fontManager.addfont(font)
mpl.rcParams['font.sans-serif']=['Source Sans 3']
KS=[0,1,2,4,8,16,32,64,128,256]
CM=LinearSegmentedColormap.from_list('context',[(0,'#C2E1D9'),(.5,'#6EBDB3'),(.78,'#268C83'),(1,'#203D6B')])
KCOL={k:mpl.colors.to_hex(CM(i/9))for i,k in enumerate(KS)};KCOL[0]='#8D969F'
ARM=[('scalar_cem','Learned scorer'),('oracle_cem','Oracle-CEM'),('oracle_h1','Oracle-H1')]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve()
 assert out.is_relative_to(ROOT/'data/runs');out.mkdir(parents=True,exist_ok=False)
 proof={'schema':'compact-scaling-appendix-v1','sources':{},'outputs':{},'checks':{},'observations_changed':False,'selection_changed':False,'width_inches':W,'K_colors':KCOL,'renderer_sha256':sha(__file__)};points=[]
 def bind(p):
  p=Path(p);p=p if p.is_absolute()else ROOT/p;proof['sources'][str(p.relative_to(ROOT))]=sha(p);return p
 def record(fig,**values):points.append({'figure':fig,**values})
 def style(ax):
  ax.grid(axis='y',color='#DFE5E8',lw=.45,alpha=.65);ax.set_axisbelow(True);ax.tick_params(labelsize=7);ax.margins(x=.035)
 def logx(ax):ax.set_xscale('log');ax.xaxis.set_major_locator(LogLocator(base=10,numticks=5))
 def save(fig,stem):
  fig.canvas.draw();fig.set_layout_engine('none')
  for ext in ['pdf','svg','png']:
   kw={'dpi':300,'bbox_inches':'tight'}
   if ext=='pdf':kw['metadata']={'CreationDate':None,'ModDate':None}
   if ext=='svg':kw['metadata']={'Date':None}
   p=out/(stem+'.'+ext);fig.savefig(p,**kw);proof['outputs'][p.name]=sha(p)
  plt.close(fig)
 def kbar(fig,axes):
  cm=ListedColormap([KCOL[k]for k in KS]);sm=plt.cm.ScalarMappable(norm=BoundaryNorm(np.arange(-.5,10.5),10),cmap=cm)
  cb=fig.colorbar(sm,ax=axes,location='top',shrink=.78,pad=.05,fraction=.055,aspect=80,ticks=range(10));cb.ax.set_xticklabels(KS);cb.ax.tick_params(length=0,labelsize=7);cb.set_label('Context records K',fontsize=8);cb.outline.set_visible(False)
 for env in ('MG', 'KD'):
  grid = read(bind(f'data/experiment_result/tables/scaling_core/{env}_isoflops.csv'))
  budgets = sorted({float(r['C']) for r in grid})
  assert len(budgets) == (14 if env == 'MG' else 12)
  if env == 'MG':
   assert MG_LOWEST_COMPUTE not in budgets
  display_budgets = [c for c in budgets if env != 'MG' or c != MG_LOWEST_COMPUTE]
  fig, axs = plt.subplots(1, 2, figsize=(W, 2.85), layout='constrained', sharey=True)
  colors = CM(np.linspace(0, 1, len(display_budgets)))
  plotted = []
  high_loss = []
  for c, color in zip(display_budgets, colors):
   candidates = [r for r in grid if float(r['C']) == c]
   losses = {r['WM_SHA']: float(r['training_terminal_window_loss']) for r in candidates}
   threshold = 2 * median(losses[r['WM_SHA']] for r in candidates)
   omitted = {r['WM_SHA'] for r in candidates if losses[r['WM_SHA']] > threshold}
   high_loss.extend(dict(C=c, WM_SHA=r['WM_SHA'], loss=losses[r['WM_SHA']], cutoff=threshold)
                    for r in candidates if r['WM_SHA'] in omitted)
   for ax, key in zip(axs, ['N', 'D']):
    primary = sorted((r for r in candidates if r['WM_seed'] == '2026092880'), key=lambda r: int(r[key]))
    other = [r for r in candidates if r['WM_seed'] != '2026092880' and r['WM_SHA'] not in omitted]
    # NaNs break the line across omitted allocations without interpolating their loss.
    ax.plot([int(r[key]) for r in primary],
            [np.nan if r['WM_SHA'] in omitted else losses[r['WM_SHA']] for r in primary],
            color=color, lw=1.05, marker='o', ms=2.55)
    ax.scatter([int(r[key]) for r in other], [losses[r['WM_SHA']] for r in other],
               color=[color], marker='^', s=11, alpha=.65, zorder=3)
   for r in candidates:
    if r['WM_SHA'] in omitted:
     continue
    record(env.lower()+'_c_allocations', C=c, N=int(r['N']), D=int(r['D']),
           WM_SHA=r['WM_SHA'], seed=r['WM_seed'], value=losses[r['WM_SHA']],
           metric='terminal_training_objective')
    plotted.append(r)
  excluded_budget_rows = sum(float(r['C']) not in display_budgets for r in grid)
  assert len(plotted) + len(high_loss) + excluded_budget_rows == len(grid)
  proof['checks'][env+'_allocation_display'] = dict(
      measured=len(grid), shown=len(plotted), budgets=len(display_budgets),
      excluded_budget=MG_LOWEST_COMPUTE if env == 'MG' else None,
      excluded_budget_rows=excluded_budget_rows, high_loss_omissions=high_loss,
      primary_shown=sum(r['WM_seed'] == '2026092880' for r in plotted),
      additional_shown=sum(r['WM_seed'] != '2026092880' for r in plotted))
  for ax,key,title in zip(axs,['N','D'],['(a) Model size','(b) Training data']):
   style(ax);logx(ax);ax.set_xlabel('Parameters N' if key=='N' else 'Consumed queries D')
   ax.set_title(title,loc='left');ax.yaxis.set_major_locator(MaxNLocator(5))
  axs[0].set_ylabel('Terminal training loss')
  sm=plt.cm.ScalarMappable(norm=BoundaryNorm(np.arange(-.5,len(display_budgets)+.5),len(display_budgets)),cmap=ListedColormap(colors));cb=fig.colorbar(sm,ax=list(axs),location='bottom',fraction=.06,pad=.09,shrink=.90,aspect=55,ticks=range(len(display_budgets)));cb.ax.set_xticklabels([f'{c:.2g}'.replace('e+', 'e') for c in display_budgets],rotation=40,ha='right');cb.ax.tick_params(length=0,labelsize=6.5);cb.set_label('Nominal compute budget (FLOPs)',fontsize=8);cb.outline.set_visible(False)
  fig.legend(handles=[Line2D([],[],color='#495764',marker='o',lw=1,label='Primary seed'),Line2D([],[],color='#73838D',marker='^',ls='none',label='Other initializations')],loc='outside upper center',ncol=2,fontsize=7,frameon=False)
  save(fig,env.lower()+'_c_allocations')
 rows=read(bind('data/experiment_result/tables/scaling_diagnostics/trajectory.csv.gz'));assert len(rows)==29640;ns=sorted({int(r['N'])for r in rows})
 paired={arm:{(int(r['N']),int(r['K']),int(r['training_step'])):r for r in rows if r['arm']==arm}for arm in ['009','001']};assert paired['009'].keys()==paired['001'].keys()
 for key,r in paired['009'].items():
  q=paired['001'][key]
  for field in ['D_consumed','C_consumed_at_step','WM_seed','train_K0_steps','train_K64_steps','train_K256_steps','cohort_manifest_SHA']:assert r[field]==q[field],(key,field)
 proof['checks']['sigreg_paired_context_step_records']=len(paired['009'])
 for arm,weight,stem in [('009','0.09','mg_c_training'),('001','0.01','mg_c_training_001')]:
  fig,axs=plt.subplots(2,3,figsize=(W,3.6),layout='constrained')
  for ax,n in zip(axs.flat,ns):
   for k in KS:
    rr=sorted([r for r in rows if int(r['N'])==n and r['arm']==arm and int(r['K'])==k],key=lambda r:int(r['training_step']));ax.plot([int(r['training_step'])/1000 for r in rr],[float(r['development_total_loss'])for r in rr],color=KCOL[k],lw=1.1 if k in[0,64,256]else .55,alpha=1 if k in[0,64,256]else .55,ls='--'if k==0 else'-')
    for r in rr:record(stem,N=n,arm=arm,K=k,step=int(r['training_step']),value=float(r['development_total_loss']),metric='development_total_objective',snapshot_SHA=r['snapshot_SHA'])
   for r in rr:record(stem,N=n,arm=arm,step=int(r['training_step']),value=float(r['train_online_last100_mean']),metric='observed_training_last100',snapshot_SHA=r['snapshot_SHA'])
   ax.plot([int(r['training_step'])/1000 for r in rr],[float(r['train_online_last100_mean'])for r in rr],color=BLACK,ls=(0,(4,2)),lw=1.1);style(ax);ax.set_yscale('log');ax.set_title(f'N = {n:,}',loc='left');ax.set_xlabel('Updates (thousands)')
   joint=[float(r[field])for r in rows if int(r['N'])==n for field in ['development_total_loss','train_online_last100_mean']];lo,hi=min(joint),max(joint);padding=(hi/lo)**.05;ax.set_ylim(lo/padding,hi*padding)
  for ax in axs[:,0]:ax.set_ylabel('Total objective')
  kbar(fig,list(axs.flat));fig.legend(handles=[Line2D([],[],color=BLACK,ls='--',label='Observed training objective (last 100 updates)')],loc='outside lower center',fontsize=7,frameon=False);save(fig,stem)
 proof['checks'].update({'training_source_rows':len(rows),'training_configurations':len(ns),'plotted_observations':len(points)});fields=list(dict.fromkeys(k for r in points for k in r))
 with (out/'plotted_observations.csv').open('w',newline='')as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(points)
 proof['observation_table_sha256']=sha(out/'plotted_observations.csv');(out/'verification.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps({'figures':len(proof['outputs'])//3,'checks':proof['checks'],'output':str(out)}))
if __name__=='__main__':main()
