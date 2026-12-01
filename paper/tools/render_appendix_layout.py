# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# Confirmation and endpoint curves -> LineTrend/plot_sweep.py -> param inherit
# Training/confirmation/control curves -> LineTrend/plot_sweep.py -> param inherit
# Templates contain unrelated hardcoded protein data; preserve native vector output.
"""Compact CVPR appendix display derivatives; immutable experiment observations."""
from pathlib import Path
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
TITLES = ['Training queries', 'Source validation', 'Development']
CM = LinearSegmentedColormap.from_list('yellow_blue', ['#FFF2B2','#C1DAB9','#65A7B7','#326C99','#102C60'])
KCM = LinearSegmentedColormap.from_list('context', ['#C2E1D9','#6EBDB3','#268C83','#203D6B'])
KCOL = {k:mpl.colors.to_hex(KCM(i/9)) for i,k in enumerate(KS)}
KCOL[0] = '#8D969F'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    out=ap.parse_args().output.resolve();assert out.is_relative_to(ROOT/'data/runs')
    out.mkdir(parents=True,exist_ok=False)
    proof=dict(sources={},outputs={},values=[],observations_changed=False,width_inches=W)
    def read(name):
        from frozen_plot_sources import resolve_source
        p=resolve_source(name);proof['sources'][name]=sha(p);return list(csv.DictReader(p.open()))
    def save(fig,name):
        fig.canvas.draw();fig.set_layout_engine('none')
        for ext in ['pdf','svg','png']:
            kw=dict(dpi=300,bbox_inches='tight')
            if ext=='pdf':kw['metadata']={'CreationDate':None,'ModDate':None}
            if ext=='svg':kw['metadata']={'Date':None}
            p=out/(name+'.'+ext);fig.savefig(p,**kw);proof['outputs'][p.name]=sha(p)
        plt.close(fig)
    for env in ['MG','KD']:
        rr=read(f'data/experiment_result/tables/scaling_support/{env.lower()}_replication.csv')
        rr=[r for r in rr if r.get('evidence_class')in ['registered_four_budget_confirmation','retrospective_high_compute_extension']]if env=='MG'else[r for r in rr if r['test_rule']=='all']
        cs=sorted({float(r['C'])for r in rr});fig,ax=plt.subplots(figsize=(W/2-.12,2.2),layout='constrained')
        for k in ([64,256]if env=='MG'else KS):
            yy=[];sd=[]
            for c in cs:
                a=[r for r in rr if float(r['C'])==c and int(r['K'])==k];assert len(a)==3
                v=[]
                for r in a:
                    b=next(q for q in rr if q['C']==r['C']and q['wm_seed']==r['wm_seed']and q['K']=='0')
                    assert b['WM_SHA']==r['WM_SHA']
                    g=100*(float(r['accuracy'])-float(b['accuracy']));v.append(g)
                    proof['values'].append(dict(figure=env.lower()+'_c_confirmation_gain',C=c,K=k,seed=r['wm_seed'],WM_SHA=r['WM_SHA'],gain_pp=g))
                yy.append(np.mean(v));sd.append(np.std(v,ddof=1))
            stop=4 if env=='MG'else len(cs)
            ax.errorbar(cs[:stop],yy[:stop],yerr=sd[:stop],color=KCOL[k],ls='--'if k==0 else'-',lw=1.25 if k in [0,64,256]else .7,marker='o',ms=2.6,capsize=1.8,label=f'K={k}')
            if env=='MG':
                ax.plot(cs[3:],yy[3:],ls=':',color=KCOL[k],lw=1.25,marker='o',ms=2.6)
                ax.errorbar(cs[4:],yy[4:],yerr=sd[4:],fmt='none',color=KCOL[k],capsize=1.8)
        ax.set_xscale('log');ax.set_xlabel('Pretraining compute (FLOPs)');ax.set_ylabel('Accuracy gain over K=0 (pp)')
        ax.axhline(0,color=GREY,lw=.5);ax.grid(axis='y',color='#DFE5E8',lw=.45);ax.set_axisbelow(True)
        fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',ncol=2 if env=='MG'else 5,fontsize=6.5,handlelength=1.2,columnspacing=.7)
        if env=='MG':ax.set_ylim(-2,max(yy)+10)
        else:ax.set_ylim(-2,82)
        save(fig,env.lower()+'_c_confirmation_gain')
    # Endpoint diagnostic remains the same 24 paired values per metric, at one-column size.
    rr=read('data/experiment_result/tables/scaling_diagnostics/endpoint_representation.csv')
    lu={(r['arm'],int(r['N']),int(r['K'])):r for r in rr};ns=sorted({int(r['N'])for r in rr})
    fig,axs=plt.subplots(2,2,figsize=(W/2-.12,2.85),layout='constrained')
    for ax,metric,title in zip(axs.flat,['MSE','within_group_target_variance','copy_ratio','gain'],['(a) Prediction MSE','(b) Latent variance','(c) MSE / copy MSE','(d) Context gain (%)']):
        vals={}
        for arm,col,mark in [('009','#2166AC','o'),('001','#B77828','s')]:
            yy=[]
            for n in ns:
                r=lu[arm,n,256]
                v=float(r[metric])if metric in ['MSE','within_group_target_variance']else float(r['MSE'])/float(r['identity_baseline_MSE'])if metric=='copy_ratio'else 100*(1-float(r['MSE'])/float(lu[arm,n,0]['MSE']))
                yy.append(v);proof['values'].append(dict(figure='mg_c_representation_compact',arm=arm,N=n,metric=metric,value=v,WM_SHA=r['WM_SHA']))
            vals[arm]=yy;ax.plot(range(6),yy,color=col,marker=mark,ms=3,ls='none')
        for i in range(6):ax.plot([i,i],[vals['009'][i],vals['001'][i]],color='#CAD3D9',lw=.7,zorder=0)
        ax.set_title(title,loc='left',fontsize=6.8);ax.set_xticks(range(6),[f'{n/1000:.0f}'for n in ns],fontsize=6.5)
        ax.set_xlabel('N (thousands)',fontsize=6.8);ax.tick_params(axis='y',labelsize=6.5)
        if metric in ['MSE','within_group_target_variance']:ax.set_yscale('log');ax.yaxis.set_major_locator(LogLocator(base=10,numticks=3))
        if metric=='copy_ratio':ax.axhline(1,color=GREY,lw=.7,ls='--')
        if metric=='gain':ax.axhline(0,color=GREY,lw=.7,ls='--')
    fig.legend([Line2D([],[],color='#2166AC',marker='o',ls='none'),Line2D([],[],color='#B77828',marker='s',ls='none')],['SIGReg 0.09','SIGReg 0.01'],loc='outside upper center',ncol=2,fontsize=6.8)
    save(fig,'mg_c_representation_compact')
    # All numeric table entries come directly from finalized ICL core tables.
    def core(n):return read('data/experiment_result/tables/icl_core/'+n+'.csv')
    rr=core('mg_parameter');order=['repeat_1','repeat_2','repeat_3','rotate_90','rotate_180','rotate_270','wind_north','wind_south','wind_west','wind_east','field_column_split','reflect_horizontal','row_gate']
    names=['One-step motion','Two-step motion','Three-step motion',r'Rotation $90^\circ$',r'Rotation $180^\circ$',r'Rotation $270^\circ$','North wind','South wind','West wind','East wind','Column-split wind','Horizontal reflection','Row gate']
    baseline=read('data/experiment_result/tables/icl_core/mg_retrieval_baseline.csv')
    tab=[r'\begin{tabular}{@{}lrrrrrrrrr@{}}',r'\toprule',r'\multirow{2}{*}{Target} & \multicolumn{2}{c}{WM accuracy} & Retrieval & \multicolumn{2}{c}{Scalar-CEM SR} & \multicolumn{2}{c}{Oracle-CEM SR} & \multicolumn{2}{c}{Oracle-greedy SR} \\',r' & $K=0$ & $256$ & $256$ & $0$ & $256$ & $0$ & $256$ & $0$ & $256$ \\',r'\midrule']
    for rule,name in zip(order,names):
        vv=[]
        for m in ['accuracy','SR_scalar_cem','SR_oracle_cem','SR_oracle_h1']:
            for k in [0,256]:
                r=next(q for q in rr if q['test_rule']==rule and q['context_condition']=='correct'and int(q['K'])==k)
                v=float(r[m+'_mean']);vv.append(f'{100*v:.1f}')
                proof['values'].append(dict(table='parameter_holdouts',target=rule,K=k,metric=m,value=v))
            if m=='accuracy':
                a=[q for q in baseline if q['held_rule']==rule and q['K']=='256'];assert len(a)==3
                current=json.loads(r['accuracy_per_seed'])
                for q in a:assert abs(float(q['WM'])-float(current[q['seed']]))<1e-13 and float(q['WM'])>float(q['retrieval'])
                v=float(np.mean([float(q['retrieval'])for q in a]));vv.append(f'{100*v:.1f}')
                proof['values'].append(dict(table='parameter_holdouts',target=rule,K=256,metric='matched_retrieval_accuracy',value=v,source_scope='retrospective,same finalized WM cohort and queries'))
        tab.append(name+' & '+' & '.join(vv)+r' \\')
    tab += [r'\bottomrule',r'\end{tabular}'];(out/'parameter_holdouts.tex').write_text('\n'.join(tab)+'\n')
    tab=[r'\begin{tabular}{@{}llrrrr@{}}',r'\toprule',r'\multirow{2}{*}{Environment} & \multirow{2}{*}{Held-out parameter} & \multicolumn{2}{c}{Successor retrieval (\%)} & \multicolumn{2}{c}{Scalar-CEM SR (\%)} \\',r' & & $K=0$ & $256$ & $K=0$ & $256$ \\',r'\midrule']
    for env,abbreviation in [('c2d_parameter',r'\CtwoDabbr'),('pointmass',r'\PointMassname'),('reacher',r'\Reachername')]:
        rr=core(env);rules=sorted({r['test_rule']for r in rr})
        for index, rule in enumerate(rules):
            names={'scale_x_50':r'Horizontal scale $0.50$','scale_x_140':r'Horizontal scale $1.40$','drift_n_250':r'North drift $0.25$','drift_e_250':r'East drift $0.25$','field_rot_p60':r'Local rotation $+60^\circ$','field_rot_m60':r'Local rotation $-60^\circ$'}
            name=names.get(rule,r'Force gain $-4$'if 'gain_m400'in rule else r'Force gain $+4$')
            vv=[]
            for m in ['accuracy','SR_scalar_cem']:
                for k in [0,256]:
                    r=next(q for q in rr if q['test_rule']==rule and q['context_condition']=='correct'and int(q['K'])==k)
                    a,b=100*float(r[m+'_mean']),100*float(r[m+'_sample_SD']);vv.append(f'{a:.1f} $\\pm$ {b:.1f}')
                    proof['values'].append(dict(table='continuous_transfer',environment=env,target=rule,K=k,metric=m,mean=a/100,SD=b/100))
            label = rf'\multirow{{{len(rules)}}}{{*}}{{{abbreviation}}}' if index == 0 else ''
            tab.append(label+' & '+name+' & '+' & '.join(vv)+r' \\')
        if env!='reacher':tab.append(r'\midrule')
    tab += [r'\bottomrule',r'\end{tabular}'];(out/'continuous_transfer.tex').write_text('\n'.join(tab)+'\n')
    for name in ['parameter_holdouts.tex','continuous_transfer.tex']:proof['outputs'][name]=sha(out/name)
    proof['renderer_SHA']=sha(__file__);(out/'VERIFICATION.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(figures=3,table_metric_cells=sum('table'in r for r in proof['values']),source_tables=len(proof['sources']),output=str(out))))

if __name__=='__main__':main()
