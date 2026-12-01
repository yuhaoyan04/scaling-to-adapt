# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# Prediction matrices -> heatmap/plot_comparison.py -> param inherit
# Training/confirmation/control curves -> LineTrend/plot_sweep.py -> param inherit
# Templates contain unrelated hardcoded protein data; preserve native vector output.
"""Primary scaling curves aligned to the latest supplied manuscript."""
from pathlib import Path
from frozen_plot_sources import MG_LOWEST_COMPUTE, read_csv
import argparse, csv, hashlib, json
from collections import defaultdict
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

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
for font in (PAPER/'fonts').glob('*.ttf'):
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
NAVIGATION_ARMS = [('scalar_cem', 'Scalar-CEM'), ('oracle_cem', 'Oracle-CEM'),
                   ('oracle_h1', 'Oracle-greedy')]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read_mg_navigation(path, models):
    """Shape the checked C.5 counts for the same plotting loop as C.6."""
    expected_models = {float(r['C']): r for r in models}
    arms = {arm for arm, _ in NAVIGATION_ARMS}
    result = {}
    observed = set()
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            c, k, arm = float(row['C']), int(row['K']), row['arm']
            model = expected_models[c]
            assert k in KS and arm in arms and (c, k, arm) not in observed
            observed.add((c, k, arm))
            assert row['WM_SHA'] == model['WM_SHA'] and row['split'] == 'test'
            assert float(row['actual_C']) == float(model['actual_C'])
            n, successes = int(row['episodes']), int(row['successes'])
            assert n == 320 and 0 <= successes <= n
            assert float(row['SR']) == successes / n
            values = result.setdefault((c, k), dict(C=c, actual_C=model['actual_C'], K=k, WM_SHA=model['WM_SHA']))
            values['SR_' + arm] = successes / n
            values['episodes_' + arm] = n
    assert observed == {(c, k, arm) for c in expected_models for k in KS for arm in arms}
    return list(result.values())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    out=ap.parse_args().output.resolve();assert out.is_relative_to(ROOT/'data/runs');out.mkdir(parents=True,exist_ok=False)
    proof=dict(sources={},outputs={},points=[],checks={},new_training=False,new_evaluations=False)
    def bind(n):
        p=ROOT/n;proof['sources'][n]=sha(p);return p
    def read(n):return read_csv(bind(n))
    def save(fig,n):
        fig.canvas.draw();fig.set_layout_engine('none')
        for ext in ['pdf','svg','png']:
            kw=dict(dpi=300,bbox_inches='tight')
            if ext=='pdf':kw['metadata']={'CreationDate':None,'ModDate':None}
            if ext=='svg':kw['metadata']={'Date':None}
            p=out/(n+'.'+ext);fig.savefig(p,**kw);proof['outputs'][p.name]=sha(p)
        plt.close(fig)
    def style(ax):
        ax.set_xscale('log');ax.grid(axis='y',color='#DFE5E8',lw=.45);ax.set_axisbelow(True);ax.margins(x=.025);ax.set_xlabel('Pretraining compute (FLOPs)')
    def klegend(fig,contexts):
        fig.legend([Line2D([],[],color=KCOL[k],ls='--'if k==0 else'-',lw=1.4)for k in contexts],[f'K={k}'for k in contexts],loc='outside upper center',ncol=len(contexts),fontsize=6.6,handlelength=1.1,columnspacing=.7)
    packet=json.loads(bind('data/experiment_result/provenance/SCALING_STRICT_MINIMUM_ACCURACY.json').read_text());rows=packet['rows'];assert packet['complete']and packet['missing_cells']==0
    lu={(r['environment'],float(r['C']),int(r['K'])):r for r in rows}
    for env,count in [('MG',14),('KD',12)]:
        cs=sorted({float(r['C'])for r in rows if r['environment']==env});assert len(cs)==count
        scan=read(f'data/experiment_result/tables/scaling_core/{env}_isoflops.csv')
        for c in cs:
            candidates=[r for r in scan if float(r['C'])==c and r['WM_seed']=='2026092880']
            chosen=min(candidates,key=lambda r:(float(r['training_terminal_window_loss']),int(r['N']),int(r['D'])))
            assert all(lu[env,c,k]['WM_SHA']==chosen['WM_SHA']for k in KS)
        if env == 'MG':
            assert MG_LOWEST_COMPUTE not in cs
        fig, axs = plt.subplots(1, 2, figsize=(W, 2.75), layout='constrained')
        bounds = [[], []]
        for k in KS:
            compute, accuracy_gains, mse_reductions = [], [], []
            for c in cs:
                r, baseline = lu[env,c,k], lu[env,c,0]
                # The paper's test split is the previously inspected held-out split
                # recorded as development in the frozen evaluator output.
                assert r['development_data_SHA'] == baseline['development_data_SHA']
                assert r['evaluation_seed'] == baseline['evaluation_seed']
                assert r['development_queries'] == baseline['development_queries'] == 8192
                accuracy_gain = 100 * (r['development_accuracy'] - baseline['development_accuracy'])
                mse_reduction = 100 * (1 - float(r['development_prediction_loss']) / float(baseline['development_prediction_loss']))
                actual_compute = float(r['actual_C'])
                compute.append(actual_compute)
                accuracy_gains.append(accuracy_gain)
                mse_reductions.append(mse_reduction)
                proof['points'].append(dict(
                    figure=env.lower()+'_primary_context_gain', environment=env, C=c, actual_C=actual_compute,
                    N=int(r['N']), D=int(r['D']), K=k, WM_SHA=r['WM_SHA'], split='test', queries=8192,
                    accuracy_gain_pp=accuracy_gain, MSE_gain_percent=mse_reduction))
            for ax, values, limits in zip(axs, (accuracy_gains, mse_reductions), bounds):
                ax.plot(compute, values, color=KCOL[k], ls='--' if k == 0 else '-',
                        lw=1.35 if k in [0,64,256] else .8, marker='o', ms=2.7 if k in [64,256] else 2)
                limits.extend(values)
            if k == 256:
                endpoints = dict(minimum_compute=accuracy_gains[0], maximum_compute=accuracy_gains[-1], peak=max(accuracy_gains))
        titles = ['(a) Successor-state accuracy benefit', '(b) Prediction-MSE benefit']
        ylabels = ['Accuracy gain over K=0 (pp)', 'MSE reduction from K=0 (%)']
        for ax, title, ylabel, limits in zip(axs, titles, ylabels, bounds):
            style(ax)
            ax.set_title(title, loc='left')
            ax.set_ylabel(ylabel)
            ax.axhline(0, color=GREY, lw=.5)
            lo, hi = min(limits), max(limits)
            span = max(5, hi-lo)
            ax.set_ylim(lo-.06*span, hi+.12*span)
        klegend(fig, KS)
        save(fig, env.lower()+'_primary_context_gain')
        proof['checks'][env+'_gain'] = dict(
            budgets=len(cs), context_lengths=len(KS), WM_seeds=1, K256_accuracy_gain=endpoints,
            split='test', recorded_split='development', queries_per_model_K=8192,
            plotted_metrics=['accuracy_gain_pp', 'MSE_gain_percent'])
    mg_models = [r for (env, c, k), r in lu.items() if env == 'MG' and k == 0]
    mg_data = (PAPER/'figures/mg_navigation_contexts.csv').relative_to(ROOT).as_posix()
    mg = read_mg_navigation(bind(mg_data), mg_models)
    proof['checks']['MG_navigation'] = dict(budgets=14, contexts=KS, points=len(mg)*len(NAVIGATION_ARMS),
                                             episodes_per_point=320, split='test', action_budget=60)

    kd = read('data/experiment_result/tables/scaling_core/KD_selected.csv')
    assert len(kd) == 120
    for r in kd:
        assert r['WM_SHA'] == lu['KD',float(r['C']),int(r['K'])]['WM_SHA']
    proof['checks']['KD_navigation'] = dict(budgets=12,contexts=10,points=360,strict_WM_identity_verified=True)

    for env, navigation_rows, contexts in [('MG', mg, KS), ('KD', kd, KS)]:
        name = env.lower()+'_primary_navigation'
        fig, axs = plt.subplots(1, 3, figsize=(W,2.6), layout='constrained')
        for i, (ax, (arm, title)) in enumerate(zip(axs, NAVIGATION_ARMS)):
            for k in contexts:
                rr = sorted((r for r in navigation_rows if int(r['K']) == k), key=lambda r: float(r['actual_C']))
                compute = [float(r['actual_C']) for r in rr]
                success = [float(r['SR_'+arm]) for r in rr]
                ax.plot(compute, [100*rate for rate in success], color=KCOL[k],
                        ls='--' if k == 0 else '-', marker='o', ms=2.2,
                        lw=1.2 if k in [0,64,256] else .75)
                for r, cost, rate in zip(rr, compute, success):
                    proof['points'].append(dict(figure=name,C=float(r['C']),actual_C=cost,K=k,arm=arm,
                                                WM_SHA=r['WM_SHA'],SR=rate,episodes=int(r['episodes_'+arm])))
            style(ax)
            ax.set_ylim(0,102)
            ax.set_title(f'({chr(97+i)}) {title}', loc='left')
            ax.set_ylabel('Success (%)' if i == 0 else '')
        klegend(fig, contexts)
        save(fig, name)
    assert proof['checks']['MG_gain']['K256_accuracy_gain']['maximum_compute']==34.48486328125
    assert proof['checks']['KD_gain']['K256_accuracy_gain']['maximum_compute']==75.6591796875
    proof['renderer_SHA']=sha(__file__);(out/'VERIFICATION.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(figures=4,checks=proof['checks'],output=str(out))))

if __name__=='__main__':main()
