"""Source-selected public-transition nearest-neighbor diagnostic on frozen WMs."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from world_model_icl.adaptation import nearest_public_transition_prediction
from world_model_icl.checkpoint import load_world_model
from world_model_icl.compute import configure_execution,configure_module_execution
from world_model_icl.data import load_config,load_dataset,file_sha256,experiment_data_spec
from world_model_icl.paths import project_root,ensure_writable_output
from world_model_icl.execution import atomic_json
from world_model_icl.environment import (ContinuousLayout,DMControlEnvironment,
 public_environment_from_spec,public_rule_from_name,public_states,public_render,
 public_observation_state,public_state_id)
from world_model_icl.cli.evaluate_prediction import nearest_state_indices


@torch.inference_mode()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for flag in ['config','registration','output']:p.add_argument('--'+flag,type=Path,required=True)
 p.add_argument('--study-id',default='transition_retrieval_review_20261109');p.add_argument('--case',required=True);p.add_argument('--phase',choices=['source','smoke','target'],required=True)
 p.add_argument('--selection',type=Path);p.add_argument('--environment-limit',type=int,default=0);p.add_argument('--device',default='cuda:0')
 args=p.parse_args();output=ensure_writable_output(args.output)
 if output.exists():raise FileExistsError(output)
 registry=load_config(project_root()/'src/world_model_icl/configs/strict_mechanism_grid.json')
 policy=registry['icl_followup'][args.study_id]
 if file_sha256(args.registration)!=policy['registration_sha256']:raise ValueError('unregistered retrieval diagnostic')
 study=json.loads(args.registration.read_text());case=next(c for c in study['cases']if c['case']==args.case)
 if str(args.config)!=case['config']or file_sha256(args.config)!=case['config_sha256']:raise ValueError('case config changed')
 if file_sha256(Path(case['world_model']))!=case['world_model_sha256']:raise ValueError('frozen WM changed')
 config=load_config(args.config);device=torch.device(args.device);ex=case['execution']
 # Scaling references use their registered convolution layout/runtime. Legacy
 # contiguous ICL references retain the original execution path exactly.
 if ex['convolution_memory_format']=='channels_last':configure_execution(config)
 torch.backends.cuda.matmul.allow_tf32=ex['allow_tf32_matmul'];torch.backends.cudnn.allow_tf32=ex['allow_tf32_cudnn'];torch.backends.cudnn.benchmark=ex['cudnn_benchmark'];torch.use_deterministic_algorithms(ex['deterministic_algorithms'])
 torch.backends.cuda.enable_flash_sdp(ex['flash_attention_enabled']);torch.backends.cuda.enable_mem_efficient_sdp(ex['memory_efficient_attention_enabled'])
 model,mm=load_world_model(Path(case['world_model']),device);model.eval().requires_grad_(False)
 if ex['convolution_memory_format']=='channels_last':configure_module_execution(model,config)
 if mm['seed']!=case['seed']:raise ValueError('WM seed changed')
 source=args.phase=='source';split='validation'if source else'final';data_path=Path(case['source_data']if source else case['target_data']);arrays,manifest=load_dataset(data_path,split)
 expected=case['source_data_sha256']if source else case['target_data_sha256']
 if manifest['dataset_sha256']!=expected:raise ValueError('public bank changed')
 references={}
 if not source:
  for item in case['references']:
   path=Path(item['path'])
   if file_sha256(path)!=item['sha256']:raise ValueError('original prediction reference changed')
   d=json.loads(path.read_text())
   if d['world_model_sha256']!=case['world_model_sha256']or d['evaluation_data_sha256']!=expected:raise ValueError('reference model/data scope differs')
   for row in d['rows']:
    key=row['environment_index'],row['input_context_records']
    if key in references and references[key]!=row:raise ValueError('conflicting reference rows')
    references[key]=row
 selection=None
 if args.phase=='target':
  if args.selection is None:raise ValueError('source-only selection required')
  selection=json.loads(args.selection.read_text())
  source_case=next(c for c in study['cases']if c['family']==case['family']and c['seed']==study['source_selection_seed'])
  if selection['world_model_sha256']!=source_case['world_model_sha256']or selection['evaluator_sha256']!=file_sha256(Path(__file__)):raise ValueError('source selection producer identity differs')
  if any(v not in study['candidates']for v in selection['selected_by_K'].values()):raise ValueError('unregistered source candidate')
  if (selection['phase']!='source'or selection['family']!=case['family']or selection['source_data_sha256']!=case['source_data_sha256']or not selection['full_source_coverage']or selection['seed']!=study['source_selection_seed']or selection['registration_sha256']!=file_sha256(args.registration)):raise ValueError('source selection scope differs')
 if source and case['seed']!=study['source_selection_seed']:raise ValueError('only fixed source-selection seed admitted')
 ks=study['context_counts'];candidates=study['candidates'];rows=[];max_reference_error=0.;total=len(arrays['query_action']);end=min(total,args.environment_limit)if args.environment_limit else total
 if not 0<end<=total:raise ValueError('invalid environment coverage')
 rules=manifest['rules'];seeds=manifest['logical_map_seeds']
 for env in range(end):
  qcount=study['source_queries_per_environment']if source else arrays['query_action'].shape[1]
  def tensor(field,slice_):return torch.from_numpy(np.asarray(arrays[field][env,slice_])).to(device)
  query=tensor('query_current',slice(0,qcount));action=tensor('query_action',slice(0,qcount));successor=tensor('query_successor',slice(0,qcount))
  z=model.encode(query);target=model.encode(successor);qa=model.action_embedding(action)
  current=tensor('context_current',slice(None));ca=tensor('context_action',slice(None));after=tensor('context_successor',slice(None));before_z=model.encode(current);after_z=model.encode(after);ca_z=model.action_embedding(ca)
  empty=model.encode_context(current[None,:0],ca[None,:0],after[None,:0]);prior=model.predict_latent(z,action,empty)
  if not source:
   spec=experiment_data_spec(config,case['family']);grid=public_environment_from_spec(int(seeds[env//len(rules)]),spec)
   if isinstance(grid,DMControlEnvironment):raise ValueError('native mosaic metric needs its separately controlled evaluator')
   continuous=isinstance(grid,ContinuousLayout);rule=public_rule_from_name(str(rules[env%len(rules)]),grid)
   states=[public_observation_state(im,grid)for im in successor.cpu().numpy()]if continuous else public_states(grid,rule)
   images=successor if continuous else torch.from_numpy(np.stack([public_render(grid,s)for s in states])).to(device)
   code=model.encode(images);ids=np.asarray([public_state_id(s,grid)for s in states]);truth=np.asarray([public_state_id(public_observation_state(im,grid),grid)for im in successor.cpu().numpy()]);mode=case['distance_compute_mode']
  for k in ks:
   if k==0:options=[dict(action_weight=0.,transfer='prior_K0')]
   elif source:options=candidates
   elif args.phase=='smoke':options=[study['smoke_candidate']]
   else:options=[selection['selected_by_K'][str(k)]]
   if not source:
    tokens=model.encode_context(current[None,:k],ca[None,:k],after[None,:k]);wm=model.predict_latent(z,action,tokens);mse=float((wm-target).square().mean(1).sum());ref=references[env,k];error=abs(mse-ref['target_latent_squared_error']);max_reference_error=max(max_reference_error,error)
    if not math.isclose(mse,ref['target_latent_squared_error'],rel_tol=1e-5,abs_tol=1e-6):raise ValueError(f'original MSE parity failed:{env}/{k}/{mse}/{ref["target_latent_squared_error"]}')
    wm_correct=int((ids[nearest_state_indices(wm,code,mode).cpu().numpy()]==truth).sum())
    if wm_correct!=ref['correct']:raise ValueError('original canonical state retrieval count differs')
   for candidate in options:
    pred=prior if k==0 else nearest_public_transition_prediction(z,qa,before_z[:k],ca_z[:k],after_z[:k],**candidate)
    row=dict(environment_index=env,map_seed=int(seeds[env//len(rules)]),rule=str(rules[env%len(rules)]),K=k,queries=qcount,candidate=candidate,latent_squared_error=float((pred-target).square().mean(1).sum()))
    if not source:row.update(correct=int((ids[nearest_state_indices(pred,code,mode).cpu().numpy()]==truth).sum()),WM_correct=wm_correct,WM_latent_squared_error=mse)
    rows.append(row)
  if env%16==0:print(json.dumps(dict(environment=env,end=end,phase=args.phase)),flush=True)
 selected={}
 if source:
  for k in ks:
   if k==0:continue
   scores=[]
   for index,candidate in enumerate(candidates):
    rr=[r for r in rows if r['K']==k and r['candidate']==candidate];scores.append((sum(r['latent_squared_error']for r in rr)/sum(r['queries']for r in rr),index))
   selected[str(k)]=candidates[min(scores)[1]]
 atomic_json(output,dict(classification=study.get('classification','Retrospective named public-transition retrieval baseline;not new final or official SOTA reproduction'),phase=args.phase,family=case['family'],case=case['case'],seed=case['seed'],world_model_sha256=case['world_model_sha256'],source_data_sha256=case['source_data_sha256'],evaluation_data_sha256=expected,registration_sha256=file_sha256(args.registration),selection_sha256=file_sha256(args.selection)if args.selection else None,source_selection_WM_sha256=selection['world_model_sha256']if selection else None,evaluator_sha256=file_sha256(Path(__file__)),full_source_coverage=source and end==total and not args.environment_limit,environment_count=end,source_distinct_maps=len(seeds)if source else None,source_rules=len(rules)if source else None,source_queries_per_environment=qcount if source else None,selected_by_K=selected,rows=rows,maximum_original_MSE_error=max_reference_error,weight_updates=0,learner_geometry_inputs=0,main_WM_unchanged=True,all_public_context_records_candidates=True))

if __name__=='__main__':main()
