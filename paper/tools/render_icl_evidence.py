# Asset confirmation: LineTrend/plot_sweep.py (inspected with results_sweep.png).
# Retain this established vector renderer and data mapping; refine color/legend only.
"""Render manuscript ICL evidence from the single frozen local catalog.
No training, model selection, interpolation, or replacement of observations.
All outputs go to a fresh data/runs directory before editorial installation.
"""
import argparse,csv,hashlib,json,math,re,statistics,textwrap
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, to_hex, to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[2]
KS=[0,1,2,4,8,16,32,64,128,256]
BLUE='#326A9B';TEAL='#268C83';ORANGE='#BD8437';PURPLE='#8665A2'
ARMS=[('SR_scalar_cem','Scalar-CEM',BLUE),('SR_oracle_cem','Oracle-CEM',TEAL),('SR_oracle_h1','Oracle-greedy',ORANGE)]
BLOCKS=['mg_parameter','context_relations','mg_pairs','mg_high_order','kd','c2d_parameter','c2d_composition','pointmass','reacher']
METRIC_RAMPS=(('#588BBE','#174876'),('#C88145','#853C21'))
NAVIGATION_COLORS={'SR_scalar_cem':'#175D55','SR_oracle_cem':'#398B74','SR_oracle_h1':'#698B63'}

def target_colors(n,start,end):
 # Smooth lightness/hue changes within a semantic category, never by outcome.
 m1=np.array([[.4122214708,.5363325363,.0514459929],
              [.2119034982,.6806995451,.1073969566],
              [.0883024619,.2817188376,.6299787005]])
 m2=np.array([[.2104542553,.7936177850,-.0040720468],
              [1.9779984951,-2.4285922050,.4505937099],
              [.0259040371,.7827717662,-.8086757660]])
 rgb=np.array([to_rgb(start),to_rgb(end)])
 linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
 lab=np.cbrt(linear@m1.T)@m2.T
 path=np.array([(1-t)*lab[0]+t*lab[1]for t in (np.linspace(0,1,n)if n>1 else [.5])])
 result=((path@np.linalg.inv(m2).T)**3)@np.linalg.inv(m1).T
 result=np.clip(result,0,1)
 srgb=np.where(result<=.0031308,result*12.92,1.055*result**(1/2.4)-.055)
 colors=[to_hex(c)for c in srgb]
 assert len(set(colors))==n
 return colors

def target_legend_order(block,keys):
 def family(k):
  r=k[1]
  if block=='mg_parameter':
   if r.startswith('repeat_'):return 'ochre'
   if r.startswith('rotate_'):return 'blue'
   if r.startswith('wind_'):return 'teal'
   return 'plum'
  if block=='mg_pairs':
   if 'rotate_'in r:return 'blue'if'wind'in r else'ochre'
   return 'teal'if'wind'in r else'plum'
  if block=='mg_high_order':return {3:'teal',4:'ochre',5:'plum'}[len(r.split('+'))]
  if block=='kd':return 'teal'if int(k[0][-1])<=2 else'ochre'
  if block=='c2d_parameter':
   if r.startswith('drift_'):return 'teal'
   return 'plum'if'rot'in r else'ochre'
  if block=='c2d_composition':return 'blue'if len(r.split('+'))==2 else'ochre'
  return 'teal'if'gain_m'in r else'clay'
 order=(['ochre','blue','teal','plum']if block=='mg_parameter'else
        ['teal','ochre','plum']if block=='mg_high_order'else
        ['teal','ochre']if block=='kd'else
        ['teal','plum','ochre']if block=='c2d_parameter'else
        ['blue','ochre','teal','plum','clay'])
 def within(k):
  r=k[1];m=re.search(r'(?:rotate|repeat)_(\d+)',r)
  if block=='kd':return (int(k[0][-1]),r,k[0])
  return (int(m[1])if m else 0,r,k[0])
 legend=[]
 for f in order:
  kk=sorted([k for k in keys if family(k)==f],key=within)
  if not kk:continue
  legend.extend(kk)
 assert set(legend)==set(keys)
 return [keys.index(k)for k in legend]

def legend_row_order(handles,ncol):
 # Matplotlib fills columns; transpose the input to give readers row-wise order.
 return [handles[i]for col in range(ncol)for i in range(col,len(handles),ncol)]

UNIFIED_MARKERS=('o','s','^','D','v','p','h')
METHOD_MARKERS={'SR_scalar_cem':'o','SR_oracle_cem':'s','SR_oracle_h1':'^'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(Path(p).open()))
def label(rule):
 names={'repeat_1':'One-step motion','repeat_2':'Two-step motion','repeat_3':'Three-step motion','rotate_90':'Rotation 90°','rotate_180':'Rotation 180°','rotate_270':'Rotation 270°','wind_north':'North wind','wind_south':'South wind','wind_west':'West wind','wind_east':'East wind','field_column_split':'Column-split wind','reflect_horizontal':'Horizontal reflection','row_gate':'Row gate','bounce':'Bounce','all':'All target pairs'}
 if rule in names:return names[rule]
 m=re.search(r'gain_([mp])(\d+)',rule)
 if m:return f'Force gain {"−"if m[1]=="m"else"+"}{int(m[2])/100:g}'
 names2={'repeat_3':'3-step','rotate_90':'Rot90','rotate_270':'Rot270','rotate_180':'Rot180','wind_south':'Wind-S','field_column_split':'Column field','bounce':'Bounce','reflect_horizontal':'Reflect-H','row_gate':'Row gate','rot_p40':'Rotation +40°','rot_m40':'Rotation −40°','scale_x_75':'X-scale .75','scale_y_75':'Y-scale .75','drift_n_150':'North drift .15','drift_w_150':'West drift .15','drift_e_150':'East drift .15','field_rot_p20':'Local rot +20°','field_rot_m20':'Local rot −20°','scale_x_50':'X-scale .50','scale_x_050':'X-scale .50','scale_x_140':'X-scale 1.40','drift_n_250':'North drift .25','drift_e_250':'East drift .25','field_rot_p60':'Local rot +60°','field_rot_m60':'Local rot −60°'}
 return '\n+ '.join(names2.get(x,x.replace('_',' '))for x in rule.split('+'))
def key(r):return r['setting'],r['test_rule']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output
 if not out.resolve().is_relative_to((ROOT/'data/runs').resolve()):raise ValueError('fresh data/runs output required')
 out.mkdir(parents=True,exist_ok=False);(out/'figures').mkdir();(out/'tables').mkdir();(out/'data').mkdir()
 from matplotlib import font_manager
 for font in (ROOT/'paper/fonts').glob('*.ttf'):font_manager.fontManager.addfont(font)
 plt.rcParams.update({'font.family':'Source Sans 3','font.size':8,'axes.titlesize':8.2,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7.3,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'paper-current-icl-20261116','savefig.facecolor':'white'})
 inputs={};tables={};checks=0;figs={};plotted=[];style_proof={}
 for name in BLOCKS:
  p=ROOT/'data/experiment_result/tables/icl_core'/f'{name}.csv';inputs[str(p.relative_to(ROOT))]=sha(p);tables[name]=read(p)
  for r in tables[name]:
   for m in ['accuracy','prediction_MSE','SR_scalar_cem','SR_oracle_cem','SR_oracle_h1']:
    values=json.loads(r.get(m+'_per_seed')or'{}')
    if not values:continue
    v=list(map(float,values.values()));n=len(v)
    expected={'mean':statistics.mean(v),'min':min(v),'max':max(v),'n':n}
    if n>1:expected['sample_SD']=statistics.stdev(v)
    for suffix,ex in expected.items():
     if r.get(m+'_'+suffix):assert math.isclose(float(r[m+'_'+suffix]),ex,rel_tol=1e-9,abs_tol=1e-12),(name,key(r),r['K'],m,suffix)
     checks+=1
 def save(fig,name,rows):
  if not(ROOT/'paper/figures'/(name+'.pdf')).is_file():
   plt.close(fig)
   for r in rows:plotted.append({'figure':name,**r})
   return
  fig.canvas.draw()
  for ext in ['pdf','svg','png']:
   kw={'bbox_inches':'tight'}
   if ext=='png':kw['dpi']=300
   else:kw['metadata']={'CreationDate':None,'ModDate':None}if ext=='pdf'else{'Date':None}
   fig.savefig(out/'figures'/f'{name}.{ext}',**kw)
  plt.close(fig);figs[name]={'files':{e:sha(out/'figures'/f'{name}.{e}')for e in ['pdf','svg','png']},'observations':len(rows)}
  for r in rows:plotted.append({'figure':name,**r})
 def axis(ax,ylabel='Accuracy / success (%)'):
  ax.set_xticks(range(10),['0','1','2','4','8','16','32','64','128','256'],rotation=45);ax.set_xlim(-.2,9.2);ax.set_xlabel('Context records, K');ax.set_ylabel(ylabel);ax.set_ylim(0,102);ax.grid(axis='y',color='#e5ebee',lw=.5);ax.set_axisbelow(True)
 def draw(ax,rr,m,color,ls='-',name=None,shade=True):
  rr=sorted([r for r in rr if r.get(m+'_mean')],key=lambda r:int(r['K']));x=[KS.index(int(r['K']))for r in rr];y=np.array([float(r[m+'_mean'])*100 for r in rr]);sd=np.array([float(r.get(m+'_sample_SD')or 0)*100 for r in rr]);ax.plot(x,y,color=color,ls=ls,lw=1.6,marker='o',ms=2.4,label=name)
  if shade:ax.fill_between(x,np.maximum(0,y-sd),np.minimum(100,y+sd),color=color,alpha=.09,lw=0)
  return [dict(setting=r['setting'],test_rule=r['test_rule'],context_condition=r['context_condition'],K=int(r['K']),metric=m,value=float(r[m+'_mean']),sample_SD=float(r.get(m+'_sample_SD')or 0),n=int(r[m+'_n']))for r in rr]
 def selected(name):return [r for r in tables[name]if r['context_condition']=='correct']
 def groups(name,aggregate=False):
  rr=selected(name);gg=defaultdict(list)
  for r in rr:
   if aggregate and r['test_rule']!='all':continue
   if not aggregate and r['test_rule']=='all':continue
   gg[key(r)].append(r)
  return gg
 def dual(name,stem,cols=3,aggregate=False,titlefun=None):
  gg=groups(name,aggregate);keys=sorted(gg);nr=math.ceil(len(keys)/cols);fig,axs=plt.subplots(nr,cols,figsize=(7,(1.52 if name=='mg_parameter'else 1.9)*nr),squeeze=False,layout='constrained');obs=[]
  for ax,k in zip(axs.flat,keys):
   rr=gg[k];axis(ax);ax.set_title(titlefun(k)if titlefun else label(k[1]));obs+=draw(ax,rr,'accuracy',BLUE,name='Successor accuracy');obs+=draw(ax,rr,'SR_scalar_cem',TEAL,'--',name='Scalar-CEM SR')
  for ax in list(axs.flat)[len(keys):]:ax.remove()
  if name=='mg_parameter':
   for ax in list(axs.flat)[:len(keys)]:ax.set_xticks([0,3,5,7,9],['0','4','16','64','256'])
  fig.legend([Line2D([],[],color=BLUE,lw=1.6),Line2D([],[],color=TEAL,ls='--',lw=1.6)],['Successor accuracy','Scalar-CEM success'],loc='outside upper center',ncol=2,frameon=False)
  save(fig,stem,obs)
 method_curves=[];method_summaries=[];method_details=[]
 # One experiment block per triptych; every target retains its own measured curve.
 def triptych(block,stem):
  gg=groups(block)
  if block=='kd':
   gg=defaultdict(list)
   for r in selected(block):
    if (r['setting'].endswith(('1','3'))and r['test_rule']=='repeat_1')or(r['setting'].endswith(('2','4'))and r['test_rule']=='all'):gg[key(r)].append(r)
  keys=sorted(gg);n=len(keys);compare=block in ['mg_parameter','mg_pairs','mg_high_order','kd','c2d_parameter','c2d_composition','reacher']
  base_arms=ARMS if block in ['mg_parameter','mg_pairs','mg_high_order','kd']else ARMS[:1]
  method_style={m:(NAVIGATION_COLORS[m],METHOD_MARKERS[m],'-')for m,_,_ in base_arms}
  comparison_arms=[(m,name,method_style[m][0])for m,name,_ in base_arms]
  legend_order=target_legend_order(block,keys)
  plotted_metrics=('accuracy','prediction_MSE')if compare else ('accuracy','prediction_MSE','SR_scalar_cem')
  ramps=METRIC_RAMPS if compare else (*METRIC_RAMPS,(NAVIGATION_COLORS['SR_oracle_cem'],NAVIGATION_COLORS['SR_scalar_cem']))
  metric_palettes=[]
  for ramp in ramps:
   shades=dict(zip(legend_order,target_colors(n,*ramp)))
   metric_palettes.append([shades[i]for i in range(n)])
  # Fix each plotting area in physical inches: wide panels, no tall axes.
  width=6.875;left=.49;right=.10;gap=.45;bottom=.43;panel_height=1.38
  panel_width=(width-left-right-2*gap)/3
  fig,axs=plt.subplots(1,3,figsize=(width,3.5))
  obs=[];handles=[];target_titles=[]
  for i,k in enumerate(keys):
   title=label(k[1]).replace('\n',' ')
   if block=='kd':
    z=int(k[0][-1]);title=f'KD{z}: '+('ordinary motion'if z in[1,3]else'four combinations')
   if block=='mg_high_order':title=f'{len(k[1].split("+"))}-way: '+title
   title=textwrap.fill(title,width=30)
   marker=UNIFIED_MARKERS[i%len(UNIFIED_MARKERS)];open_marker=i>=len(UNIFIED_MARKERS)
   handles.append(tuple(Line2D([],[],color=p[i],lw=1.15,ls='-',marker=marker,ms=2.9,
                               mfc='white' if open_marker else p[i],mew=.55)for p in metric_palettes))
   target_titles.append(title)
   for j,m in enumerate(plotted_metrics):
    ax=axs[j];rr=sorted(gg[k],key=lambda r:int(r['K']));assert len(rr)==10
    scale=1 if m=='prediction_MSE'else 100
    yy=[float(r[m+'_mean'])*scale for r in rr];assert all(math.isfinite(v)for v in yy)
    color=metric_palettes[j][i]
    ax.plot(range(10),yy,color=color,lw=1.2,ls='-',marker=marker,ms=2.5,
            mfc='white' if open_marker else color,mew=.55)
    obs.extend(dict(setting=r['setting'],test_rule=r['test_rule'],context_condition='correct',K=int(r['K']),metric=m,value=float(r[m+'_mean']),sample_SD=float(r.get(m+'_sample_SD')or 0),n=int(r[m+'_n']))for r in rr)
    if j==2:
     on=sorted([r for r in tables[block]if key(r)==k and r['context_condition']=='online'],key=lambda r:int(r['K']))
     assert [int(r['K'])for r in on]==[0,64,256]
     ax.plot([KS.index(int(r['K']))for r in on],[100*float(r[m+'_mean'])for r in on],ls='none',marker='D',ms=5,mfc='white',mec=color,mew=1.1,zorder=5)
     obs.extend(dict(setting=r['setting'],test_rule=r['test_rule'],context_condition='online',K=int(r['K']),metric=m,value=float(r[m+'_mean']),sample_SD=float(r.get(m+'_sample_SD')or 0),n=int(r[m+'_n']))for r in on)
  if compare:
   seeds=set.intersection(*[set(json.loads(r[m+'_per_seed']))for rr in gg.values()for r in rr for m,_,_ in comparison_arms])
   assert len(seeds)==3,(block,seeds)
   for m,name,c in comparison_arms:
    curve=[]
    for condition,ks in [('correct',KS),('online',[0,64,256])]:
     for k in ks:
      per={}
      for seed in sorted(seeds):
       values=[]
       for target in keys:
        r=next(r for r in tables[block]if key(r)==target and r['context_condition']==condition and int(r['K'])==k)
        values.append(float(json.loads(r[m+'_per_seed'])[seed]))
       per[seed]=statistics.mean(values)
      mean=statistics.mean(per.values());sd=statistics.stdev(per.values())
      row=dict(block=block,setting=block+' / all targets',test_rule='all',context_condition=condition,K=k,metric=m,value=mean,sample_SD=sd,n=len(seeds),n_targets=n,per_seed=json.dumps(per,sort_keys=True))
      method_curves.append(row);obs.append(row)
      if condition=='correct':curve.append(row)
      else:axs[2].plot(KS.index(k),100*mean,ls='none',marker='D',ms=4.5,mfc='white',mec=c,mew=1.0,zorder=5)
    xx=range(10);yy=np.array([100*r['value']for r in curve]);sd=np.array([100*r['sample_SD']for r in curve]);_,marker,line=method_style[m];axs[2].plot(xx,yy,color=c,lw=1.5,ls=line,marker=marker,ms=2.8,label=name);axs[2].fill_between(xx,np.maximum(0,yy-sd),np.minimum(100,yy+sd),color=c,alpha=.07,lw=0)
    target_curves=[[next(r for r in gg[t]if int(r['K'])==k)for k in KS]for t in keys]
    gains=[];down=[]
    for rr in target_curves:
     vv=[statistics.mean(float(json.loads(r[m+'_per_seed'])[seed])for seed in seeds)for r in rr];gains.append(vv[-1]-vv[0]);down.append(sum(max(0,a-b)for a,b in zip(vv,vv[1:])))
     method_details.extend(dict(block=block,setting=r['setting'],test_rule=r['test_rule'],K=int(r['K']),metric=m,per_seed=r[m+'_per_seed'],published_mean=r[m+'_mean'],published_n=r[m+'_n'])for r in rr)
    method_summaries.append(dict(block=block,metric=m,targets=n,matched_seeds=len(seeds),gain_pp=float(yy[-1]-yy[0]),positive_targets=sum(v>1e-12 for v in gains),macro_down_steps=sum(b<a-1e-10 for a,b in zip(yy,yy[1:])),macro_downward_variation_pp=sum(max(0,a-b)for a,b in zip(yy,yy[1:])),target_mean_downward_variation_pp=100*statistics.mean(down),mean_seed_SD_pp=float(np.mean(sd))))
   nav_handles=[Line2D([],[],color=c,lw=1.4,ls=method_style[m][2],marker=method_style[m][1],ms=2.8,label=name)for m,name,c in comparison_arms]
   nav_handles.append(Line2D([],[],color='#61717A',ls='none',marker='D',mfc='white',ms=3.6,label='Online'))
   axs[2].legend(handles=nav_handles,frameon=False,loc='best',fontsize=6,handlelength=1.8,labelspacing=.25,borderpad=.15)
  for j,ax in enumerate(axs):
   ax.set_xticks([0,3,5,7,9],['0','4','16','64','256']);ax.set_xlim(-.25,9.25);ax.set_xlabel('Initial context records, K'if j==2 else'Context records, K');ax.grid(axis='y',lw=.45,color='#e4e9ec');ax.set_axisbelow(True)
   ax.set_title(['(a) Successor accuracy','(b) Prediction loss','(c) Navigation success'][j],
                loc='left',fontweight='semibold',color=('#174876','#853C21','#175D55')[j])
   ax.set_ylabel(['Accuracy (%)','Next-latent MSE','Navigation SR (%)'if compare else'Scalar-CEM SR (%)'][j])
   if j==1:ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2),useMathText=True)
   else:
    lo,hi=ax.get_ylim();ax.set_ylim(max(0,lo),min(102,hi))
  if not compare:
   axs[2].legend(handles=[Line2D([],[],color='#61717A',ls='none',marker='D',mfc='white',ms=3.6,label='Online')],frameon=False,loc='best',fontsize=6)
  ncol=2 if n in [4,6]else min(3,n)
  legend_title=('Prediction targets · Blue for accuracy · Orange for loss' if compare else
                'Force gains · Blue for accuracy · Orange for loss · Green for navigation')
  legend_labels={'labels':legend_row_order([target_titles[i]for i in legend_order],ncol),
                 'handler_map':{tuple:HandlerTuple(ndivide=None,pad=.25)}}
  legend=fig.legend(title=legend_title,title_fontsize=6.7,handles=legend_row_order([handles[i]for i in legend_order],ncol),loc='upper center',bbox_to_anchor=(.51,1.01),ncol=ncol,frameon=False,fontsize=6.8,columnspacing=1.4,handlelength=2.9 if compare else 4.2,**legend_labels)
  fig.canvas.draw();legend_height=legend.get_window_extent().height/fig.dpi
  height=bottom+panel_height+.31+legend_height+.07
  fig.set_size_inches(width,height)
  for j,ax in enumerate(axs):
   ax.set_position([(left+j*(panel_width+gap))/width,bottom/height,panel_width/width,panel_height/height])
  fig.canvas.draw()
  for ax in axs:
   box=ax.get_window_extent();assert box.width/box.height>1.25
  assert legend.get_window_extent().y0>max(ax.get_tightbbox(fig.canvas.get_renderer()).y1 for ax in axs),stem
  style_proof[stem]=dict(target_order=[list(k)for k in keys],legend_order='row-major',
      legend_target_order=[list(keys[i])for i in legend_order],metric_colors=dict(zip(plotted_metrics,metric_palettes)),
      palette_space='Separate OKLab ramps for accuracy and MSE; green shades for navigation',
      method_style=method_style if compare else {},method_colors_share_target_ramp=False,
      static_line_style='solid',online_marker='hollow diamond',legend_bounds=legend.get_window_extent().bounds,
      figure_width_inches=width)
  save(fig,stem,obs)
 for block,stem in [('mg_parameter','mg_parameter_details'),('mg_pairs','mg_pair_details'),('mg_high_order','mg_higher_order_details'),('kd','kd_icl_details'),('c2d_parameter','c2d_parameter_icl'),('c2d_composition','c2d_composition_prediction'),('pointmass','pointmass_icl'),('reacher','reacher_icl')]:triptych(block,stem)
 # Main fixed-setting macro: same target weights at every K, no pooled error bars.
 fig,ax=plt.subplots(figsize=(7,2.5),layout='constrained');axis(ax);obs=[]
 for m,n,c in [('accuracy','Successor accuracy',PURPLE)]+ARMS:
  vals=[]
  for k in KS:
   rr=[r for r in selected('mg_parameter')if int(r['K'])==k];assert len(rr)==13
   value=statistics.mean(float(r[m+'_mean'])for r in rr);vals.append(value*100);obs.append(dict(setting='13-target macro',test_rule='all',context_condition='correct',K=k,metric=m,value=value,n_targets=13))
  ax.plot(range(10),vals,color=c,marker='o',ms=3,lw=1.6,label=n)
 ax.legend(ncol=4,loc='outside upper center'if False else'lower right',frameon=False);save(fig,'mg_prediction_control',obs)
 # Current parameter-context correspondence controls, distinct from historical ten-pair table.
 fig,axs=plt.subplots(1,2,figsize=(7,2.6),layout='constrained');obs=[]
 for condition,n,c in [('correct','Complete records',BLUE),('action_cyclic_shift','Action assignments shifted',ORANGE),('successor_cyclic_shift','Successor images shifted',PURPLE)]:
  yy=[]
  for k in KS:
   rr=[r for r in tables['context_relations']if r['context_condition']==condition and int(r['K'])==k];assert len(rr)==13
   value=statistics.mean(float(r['accuracy_mean'])for r in rr);yy.append(value*100);obs.append(dict(setting='13-target macro',test_rule='all',context_condition=condition,K=k,metric='accuracy',value=value,n_targets=13))
  axis(axs[0],'Successor accuracy (%)');axs[0].plot(range(10),yy,color=c,lw=1.7,marker='o',ms=3,label=n)
 rr=[r for r in tables['context_relations']if r['K']=='256'];targets=sorted({r['test_rule']for r in rr});base={r['test_rule']:float(r['accuracy_mean'])*100 for r in rr if r['context_condition']=='correct'}
 for cond,n,c,off in [('action_cyclic_shift','Action shifted',ORANGE,-.12),('successor_cyclic_shift','Successor shifted',PURPLE,.12)]:
  vals=[float(next(r for r in rr if r['test_rule']==t and r['context_condition']==cond)['accuracy_mean'])*100-base[t]for t in targets];axs[1].scatter(vals,np.arange(13)+off,color=c,s=16,label=n)
 axs[1].set_yticks(range(13),[label(t)for t in targets]);axs[1].invert_yaxis();axs[1].axvline(0,color='#80909a',lw=.7);axs[1].set_xlabel('Accuracy change vs complete records (pp)');axs[1].grid(axis='x',alpha=.15);axs[0].legend(frameon=False,fontsize=6.8);save(fig,'context_relations_current',obs)
 # Online comparison: pair static/online by exact target, K and seed, then average differences.
 online=[]
 for block in BLOCKS:
  if block=='context_relations':continue
  rr=tables[block];hasall={r['setting']for r in rr if r['test_rule']=='all'}
  for k0 in sorted({key(r)for r in rr if r['context_condition']=='online'}):
   for k in [0,64,256]:
    a=next(r for r in rr if key(r)==k0 and r['K']==str(k)and r['context_condition']=='correct');b=next(r for r in rr if key(r)==k0 and r['K']==str(k)and r['context_condition']=='online')
    assert json.loads(a['WM_SHA_by_seed'])==json.loads(b['WM_SHA_by_seed']),(block,k0,'WM identities differ')
    for m,n,c in ARMS:
     av=json.loads(a.get(m+'_per_seed')or'{}');bv=json.loads(b.get(m+'_per_seed')or'{}')
     if not bv:continue
     assert av.keys()==bv.keys(),(block,k0,m,'seed coverage differs')
     diffs=[float(bv[s])-float(av[s])for s in av]
     online.append(dict(block=block,setting=k0[0],test_rule=k0[1],K=k,metric=m,static=statistics.mean(map(float,av.values())),online=statistics.mean(map(float,bv.values())),delta=statistics.mean(diffs),n=len(diffs),episode_budget=a['episode_budget']))
 with (out/'data/online_paired.csv').open('w',newline='')as f:w=csv.DictWriter(f,fieldnames=list(online[0]));w.writeheader();w.writerows(online)
 aggregate_settings={(block,r['setting'])for block in BLOCKS for r in tables[block]if r['test_rule']=='all'}
 rows=sorted({(r['block'],r['setting'],r['test_rule'])for r in online if not((r['block'],r['setting'])in aggregate_settings and r['test_rule']!='all')},key=lambda x:(BLOCKS.index(x[0]),x[1],x[2]));matrix=np.full((len(rows),9),np.nan)
 for r in online:
  rowkey=(r['block'],r['setting'],r['test_rule'])
  if rowkey in rows:matrix[rows.index(rowkey),3*[a[0]for a in ARMS].index(r['metric'])+[0,64,256].index(r['K'])]=r['delta']*100
 for filename,records in [('navigation_method_curves',method_curves),('navigation_method_summary',method_summaries),('navigation_all_settings',method_details)]:
  fields=list(dict.fromkeys(k for row in records for k in row))
  with (out/'data'/(filename+'.csv')).open('w',newline='')as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
 # Numerical companion for all curves; input/output identity manifest.
 fields=list(dict.fromkeys(k for r in plotted for k in r))
 with (out/'data/plotted_observations.csv').open('w',newline='')as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(plotted)
 manifest={'schema':'paper-current-icl-and-completion-v1','renderer_sha256':sha(Path(__file__)),'inputs':inputs,'aggregation_checks':checks,'figures':figs,'no_training_or_selection_changes':True,'online_pairing':'exact target/K/WM SHA/seed sets, paired mean SR difference','online_rows':len(online),'online_display_rows':len(rows),'online_target_rule_groups':len({(r['block'],r['setting'],r['test_rule'])for r in online}),'online_targets':len(rows),'navigation_method_comparison':'All targets equally weighted within each block;three common training seeds across measured arms;continuous blocks have Scalar-CEM only;online uses same seed set;SD across seed macro means;no target-based model selection'}
 manifest['visual_style']=style_proof
 (out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'output':str(out),'figures':len(figs),'aggregation_checks':checks,'online_targets':len(rows),'navigation_method_comparison':'All targets equally weighted within each block;three common training seeds across measured arms;continuous blocks have Scalar-CEM only;online uses same seed set;SD across seed macro means;no target-based model selection'}))
if __name__=='__main__':main()
