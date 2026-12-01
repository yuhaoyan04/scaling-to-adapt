# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# Prediction matrices -> heatmap/plot_comparison.py -> param inherit
# Training/confirmation/control curves -> LineTrend/plot_sweep.py -> param inherit
# Templates contain unrelated hardcoded protein data; preserve native vector output.
"""Verified additions to appendix C; never modify experiment observations."""
from pathlib import Path
from frozen_plot_sources import MG_LOWEST_COMPUTE, read_csv
import argparse, csv, hashlib, json
import matplotlib as mpl
mpl.use('Agg')
# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})
# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"
# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, LogLocator

ROOT = Path(__file__).resolve().parents[2]
for font in (ROOT/'paper/fonts').glob('*.ttf'):
    font_manager.fontManager.addfont(font)
mpl.rcParams['font.sans-serif'] = ['Source Sans 3']
W = 6.875  # Official CVPR two-column text width, rather than journal dimensions.
KS = [0,1,2,4,8,16,32,64,128,256]
SPLITS = ['train', 'validation', 'development']
TITLES = ['train', 'val', 'test']
CM = LinearSegmentedColormap.from_list('yellow_blue', ['#FFF2B2','#C1DAB9','#65A7B7','#326C99','#102C60'])
KCM = LinearSegmentedColormap.from_list('context', ['#C2E1D9','#6EBDB3','#268C83','#203D6B'])
KCOL = {k:mpl.colors.to_hex(KCM(i/9)) for i,k in enumerate(KS)}
KCOL[0] = '#8D969F'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    out = ap.parse_args().output.resolve()
    assert out.is_relative_to(ROOT/'data/runs')
    out.mkdir(parents=True, exist_ok=False)
    proof = dict(schema='appendix-C-current-v1', sources={}, outputs={}, checks={},
                 observations_changed=False, width_inches=W, selection_changed=False,
                 scale_notes={}, plotted_values=[])
    def bind(name):
        p = ROOT/name
        proof['sources'][name] = sha(p)
        return p
    def read(name):
        return read_csv(bind(name))
    def save(fig, name):
        fig.canvas.draw()
        fig.set_layout_engine('none')
        for ext in ['pdf','svg','png']:
            kw = dict(dpi=300, bbox_inches='tight')
            if ext == 'pdf': kw['metadata'] = {'CreationDate':None,'ModDate':None}
            if ext == 'svg': kw['metadata'] = {'Date':None}
            p = out/(name+'.'+ext)
            fig.savefig(p, **kw)
            proof['outputs'][p.name] = sha(p)
        plt.close(fig)
    def record(**r): proof['plotted_values'].append(r)
    def style(ax):
        ax.grid(axis='y', color='#DFE5E8', lw=.45, alpha=.6)
        ax.set_axisbelow(True)
        ax.margins(x=.025)
    def compute(ax):
        style(ax)
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.set_xlabel('Pretraining compute (FLOPs)')
    packet = json.loads(bind('data/experiment_result/provenance/SCALING_STRICT_MINIMUM_ACCURACY.json').read_text())
    assert packet['complete'] and packet['models'] == 26 and packet['missing_cells'] == 0
    rows = packet['rows']
    assert len(rows) == 260 and packet['K'] == KS
    selections = {}
    for env, expected in [('MG',14),('KD',12)]:
        rr = [r for r in rows if r['environment'] == env]
        cs = sorted({float(r['C']) for r in rr})
        lu = {(float(r['C']),int(r['K'])):r for r in rr}
        assert len(cs)==expected and len(lu)==expected*10
        scan = read(f'data/experiment_result/tables/scaling_core/{env}_isoflops.csv')
        selected = []
        for c in cs:
            cand = [r for r in scan if float(r['C'])==c and r['WM_seed']=='2026092880']
            best = min(cand, key=lambda r:(float(r['training_terminal_window_loss']),int(r['N']),int(r['D'])))
            r = lu[c,0]
            assert r['WM_SHA'] == best['WM_SHA']
            for k in KS:
                q = lu[c,k]
                assert q['WM_SHA']==r['WM_SHA']
                for sp in SPLITS:
                    assert int(q[sp+'_queries'])==8192
                    assert float(q[sp+'_accuracy'])==int(q[sp+'_correct'])/8192
                    assert float(q[sp+'_prediction_loss'])>0
            selected.append(r)
        if env == 'MG':
            assert MG_LOWEST_COMPUTE not in cs
        selections[env] = [lu[c,0] for c in cs]
        proof['checks'][env] = dict(budgets=expected, scan_candidates=len(scan),
            primary_candidates=sum(r['WM_seed']=='2026092880' for r in scan),
            strict_minima_verified=len(selected), displayed_budgets=len(cs), same_as_dense_representatives=sum(r['same_as_frozen_primary']=='True' for r in selected))
        # All K and splits for the budgets shown in the main-text comparisons.
        fig = plt.figure(figsize=(W,7.04 if env=='MG' else 6.80), layout='constrained')
        gs = fig.add_gridspec(3,4,width_ratios=[1,1,1,.055])
        metrics = [('total_loss','Total loss',1,'.2f'),
                   ('prediction_loss',r'Prediction MSE ($10^{-3}$)',1000,'.0f'),
                   ('accuracy','State accuracy (%)',1,'.0f')]
        for mi,(metric,title,display_scale,precision) in enumerate(metrics):
            aa = [np.array([[float(lu[c,k][sp+'_'+metric])*(100 if metric=='accuracy' else 1) for k in KS] for c in cs]) for sp in SPLITS]
            lo,hi = min(a.min() for a in aa),max(a.max() for a in aa)
            norm = LogNorm(lo,hi) if metric!='accuracy' else Normalize(lo,hi)
            proof['scale_notes'][env+'_'+metric] = dict(min=float(lo),max=float(hi),normalization='log'if metric!='accuracy'else'linear',shared_across_splits=True)
            for j,(sp,a) in enumerate(zip(SPLITS,aa)):
                ax = fig.add_subplot(gs[mi,j])
                im = ax.pcolormesh(np.arange(11)-.5,np.arange(len(cs)+1)-.5,a,cmap=CM,norm=norm,edgecolors='white',linewidth=.2)
                ax.set_ylim(len(cs)-.5,-.5)
                ax.set_title(f'({chr(97+3*mi+j)}) {TITLES[j]}',loc='left')
                ax.set_xticks(range(10),KS,fontsize=6.5,rotation=45)
                ax.set_xlabel('Context records K')
                ax.tick_params(length=0)
                if j==0:
                    ax.set_yticks(range(len(cs)),[f'{float(lu[c,0]["actual_C"]):.2e}'.replace('e+','e')for c in cs],fontsize=6)
                    ax.set_ylabel(env+' compute (FLOPs)')
                else: ax.set_yticks([])
                for s in ax.spines.values():s.set_visible(False)
                for i, c in enumerate(cs):
                    for col, k in enumerate(KS):
                        value = a[i,col]
                        rgb = np.asarray(CM(norm(value))[:3])
                        linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
                        text_color = 'black' if linear @ [0.2126,0.7152,0.0722] > .179 else 'white'
                        ax.text(col, i, format(value * display_scale, precision), color=text_color,
                                ha='center', va='center', fontsize=6.1)
                        r=lu[c,k]
                        record(figure=env.lower()+'_c_strict_prediction',environment=env,C=float(r['actual_C']),K=k,split=sp,WM_SHA=r['WM_SHA'],metric=metric,value=float(r[sp+'_'+metric]))
            cb = fig.colorbar(im,cax=fig.add_subplot(gs[mi,3]))
            ticks = np.geomspace(lo,hi,4) if metric!='accuracy' else np.linspace(lo,hi,4)
            cb.set_ticks(ticks)
            cb.ax.set_yticklabels([format(v * display_scale, precision) for v in ticks])
            cb.ax.minorticks_off();cb.outline.set_visible(False)
            cb.set_label(title+(' · log scale'if metric!='accuracy'else''))
        save(fig,env.lower()+'_c_strict_prediction')
    # Actual-step MSE: every recorded state, both weights, all six configurations.
    dyn=read('data/experiment_result/tables/scaling_diagnostics/trajectory.csv.gz')
    assert len(dyn)==29640
    ns=sorted({int(r['N'])for r in dyn})
    quarter=read('data/experiment_result/tables/scaling_diagnostics/quarter_trends.csv')
    fig,axs=plt.subplots(4,3,figsize=(W,6.35),layout='constrained')
    spstyles=[('train','#2166AC','--','train'),('validation','#208D82',':','val'),('development','#B77828','-','test')]
    for ai,arm in enumerate(['009','001']):
        for ni,n in enumerate(ns):
            ax=axs[2*ai+ni//3,ni%3]
            rr=sorted([r for r in dyn if r['arm']==arm and int(r['N'])==n and r['K']=='256'],key=lambda r:int(r['training_step']))
            assert len(rr)==len({r['training_step']for r in rr})
            for sp,col,ls,label in spstyles:
                xx=[int(r['training_step'])/1000 for r in rr];yy=[float(r[sp+'_prediction_MSE'])for r in rr]
                ax.plot(xx,yy,color=col,ls=ls,lw=1.1,label=label)
                for r,y in zip(rr,yy):record(figure='mg_c_mse_training',arm=arm,N=n,K=256,step=int(r['training_step']),snapshot_SHA=r['snapshot_SHA'],split=sp,metric='prediction_MSE',value=y)
            style(ax);ax.set_xlabel('Training step (thousands)')
            ax.set_title(f'({chr(97+6*ai+ni)}) N={n:,} · λ={float(rr[0]["sigreg_weight"]):.2f}',loc='left',fontsize=7.4)
            ax.set_yscale('log');ax.yaxis.set_major_locator(LogLocator(base=10,numticks=3));ax.yaxis.set_minor_locator(LogLocator(base=10,subs=[]))
            ax.set_ylabel('Latent MSE'if ni%3==0 else'')
            ax.xaxis.set_major_locator(MaxNLocator(4))
            if arm=='009':
                qr=next(q for q in quarter if q['arm']==arm and int(q['N'])==n and q['K']=='256')
                for sp in SPLITS:
                    lastq=[float(r[sp+'_prediction_MSE'])for r in rr if int(r['training_step'])>.75*int(r['endpoint_steps'])]
                    assert np.isclose(np.mean(lastq),float(qr[sp+'_prediction_MSE_quarter4_mean']),rtol=1e-12)
        # Share scale within each regularizer arm; never clip early states.
        aa=[float(r[sp+'_prediction_MSE'])for r in dyn if r['arm']==arm and r['K']=='256'for sp in SPLITS]
        for ax in axs[2*ai:2*ai+2].flat:ax.set_ylim(min(aa)/1.2,max(aa)*1.2)
    fig.legend([Line2D([],[],color=c,ls=ls,lw=1.3)for _,c,ls,_ in spstyles],[label for *_,label in spstyles],loc='outside upper center',ncol=3,fontsize=7.5)
    save(fig,'mg_c_mse_training')
    qr=[r for r in quarter if r['arm']=='009'and r['K']=='256']
    assert len(qr)==6
    proof['checks']['late_quarter_trends']=dict(configurations=6,train_decreasing=sum(float(r['train_prediction_MSE_late_delta'])<0 for r in qr),validation_decreasing=sum(float(r['validation_prediction_MSE_late_delta'])<0 for r in qr),development_increasing=sum(float(r['development_prediction_MSE_late_delta'])>0 for r in qr))
    # Compact model identities and predeclared-window trend table, for manuscript use.
    table=['\\begin{tabular}{@{}rrrrr@{\\hspace{1.7em}}rrrrr@{}}','\\toprule',
           '\\multicolumn{5}{c}{MG} & \\multicolumn{5}{c}{KD} \\\\',
           '\\cmidrule(r){1-5}\\cmidrule(l){6-10}',
           '$C$ (FLOPs) & $N$ & $D$ & Updates & $L^*$ & $C$ (FLOPs) & $N$ & $D$ & Updates & $L^*$ \\\\','\\midrule']
    for i in range(max(map(len, selections.values()))):
        cells=[]
        for env in ['MG','KD']:
            if i>=len(selections[env]):cells+=['']*5;continue
            r=selections[env][i];c=f'{float(r["actual_C"]):.2e}'.replace('e+','e')
            cells += [c,f'{int(r["N"]):,}',f'{int(r["D"]):,}',f'{int(r["WM_steps"]):,}',f'{float(r["training_terminal_window_loss"]):.4f}']
        table.append(' & '.join(cells)+' \\\\')
    table+=['\\bottomrule','\\end{tabular}']
    (out/'scaling_strict_models.tex').write_text('\n'.join(table)+'\n')
    table=['\\begin{tabular}{@{}rrrrr@{}}','\\toprule','$C$ (FLOPs) & $N$ & train & val & test \\\\','\\midrule']
    for r in sorted(qr,key=lambda r:int(r['N'])):
        vals=[100*(float(r[sp+'_prediction_MSE_quarter4_mean'])/float(r[sp+'_prediction_MSE_quarter3_mean'])-1)for sp in SPLITS]
        c=f'{float(r["C"]):.2e}'.replace('e+','e')
        table.append(f'{c} & {int(r["N"]):,} & '+ ' & '.join(f'{v:+.1f}\\%'for v in vals)+' \\\\')
    table+=['\\bottomrule','\\end{tabular}']
    (out/'scaling_late_mse.tex').write_text('\n'.join(table)+'\n')
    for n in ['scaling_strict_models.tex','scaling_late_mse.tex']:proof['outputs'][n]=sha(out/n)
    # Numerical forecasts keep all failures and are not new-budget evidence.
    for name in ['mg_budget_prediction','kd_budget_prediction']:
        rr=read('data/experiment_result/tables/scaling_support/'+name+'.csv')
        proof['checks'][name]=dict(rows=len(rr),absolute_percentage_errors=[100*abs(float(r['observed_loss'])-float(r['predicted_loss']))/abs(float(r['observed_loss']))for r in rr])
    proof['checks']['prediction_cells']=len([r for r in proof['plotted_values']if r['metric']in ['accuracy','prediction_loss','total_loss']])
    proof['checks']['strict_WMs']=26
    proof['checks']['training_states']=len({(r['arm'],r['N'],r['training_step'])for r in dyn})
    proof['renderer_SHA']=sha(__file__)
    (out/'VERIFICATION.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(output=str(out),figures=3,checks={k:v for k,v in proof['checks'].items()if 'budget_prediction'not in k})))

if __name__=='__main__':main()
