"""Frozen one-step state accuracy on the exact retained loss-query cohorts.

Public observations/actions/context are the only WM inputs. Canonical state
codebooks are privileged evaluator diagnostics, used only after prediction.
"""
from __future__ import annotations
import argparse,hashlib,json,shlex,time,gzip,os
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from world_model_icl.paths import project_root,ensure_writable_output
from world_model_icl.data import (load_config,load_dataset,file_sha256,experiment_data_spec,
    experiment_training_spec,manifest_matches_setting,evaluation_dataset_owner_matches,
    WithoutReplacementTransitionSampler)
from world_model_icl.checkpoint import load_world_model
from world_model_icl.compute import configure_execution,configure_module_execution,execution_metadata
from world_model_icl.environment import (public_environment_from_spec,public_rule_from_name,
    public_states,public_render,public_observation_state,public_state_id)
from world_model_icl.cli.evaluate_prediction import nearest_state_indices
from world_model_icl.execution import atomic_json
from world_model_icl.recorded_inputs import read_registration,validate_relocated_config

FIELDS=['query_current','query_action','query_successor','context_current','context_action','context_successor']
K_ALL=[0,1,2,4,8,16,32,64,128,256]

def fixed_records(case,arrays,wm,training,source,loss):
    """Recover identical stored train IDs or the canonical paired validation RNG."""
    if case['split']=='train':
        records=loss['training_probe']['batch_records']
        blocks=[b-a+1 for a,b in source['train_logical_map_seed_blocks']]
        sampler=WithoutReplacementTransitionSampler(arrays,64,4,len(source['source_rules']),wm['seed'],blocks,
            training['topology_tile_size'],training.get('query_tile_records'))
        initial=sampler.state_dict()
        for record in records:
            step=record['step_zero_based'];assert 0<=step<wm['steps']
            sampler.load_state_dict({**initial,'group_cursor':int(step)*sampler.task_groups})
            e,q,c=sampler.sample_indices()
            assert np.array_equal(e,record['query_environment'])and np.array_equal(q,record['query_index'])and np.array_equal(c,record['context_environment'])
        return records
    rng=np.random.default_rng(loss['seed']);records=[]
    for _ in range(loss['batches_per_K']):
        selected=rng.choice(len(arrays['query_action']),size=4,replace=False)
        records.append(dict(query_environment=np.repeat(selected,16).tolist(),
            query_index=rng.integers(arrays['query_action'].shape[1],size=64).tolist(),
            context_environment=selected.tolist()))
    return records

def public_batch(arrays,record,k,device):
    e=np.asarray(record['query_environment']);q=np.asarray(record['query_index']);c=np.asarray(record['context_environment'])
    assert len(e)==len(q)==64 and len(c)==4 and np.array_equal(e,np.repeat(c,16))
    return tuple(torch.from_numpy(np.array(arrays[f][e,q]if i<3 else arrays[f][c,:k],copy=True)).to(device)
                 for i,f in enumerate(FIELDS))

def decode_groups(prediction,contexts,decoder,mode):
    """Canonical nearest-state decoder; no label is passed into the WM."""
    assert len(prediction)==len(contexts)*16
    parts=[]
    for group,environment in enumerate(contexts):
        code,ids,_=decoder(int(environment))
        nearest=nearest_state_indices(prediction[group*16:(group+1)*16],code,mode)
        parts.extend(ids[nearest.cpu().numpy()].tolist())
    return parts

@torch.no_grad()
def measure(case,registration,device,smoke_batches=0,parity=False):
    assert file_sha256(Path(case['loss']))==case['loss_SHA']
    loss=json.loads(Path(case['loss']).read_text());assert loss['world_model_sha256']==case['WM_SHA']and loss['context_counts']==K_ALL
    assert not loss['test_weight_updates']and loss['paired_sigreg_across_k']and loss['batches_per_K']==128
    config=load_config(Path(case['config']))
    if registration.get('release_binding'):
        assert case['original_config_SHA']==loss['config_sha256']
        wm_identity=json.loads((Path(case['checkpoint']).parent/'manifest.json').read_text())
        validate_relocated_config(case['config'],config,wm_identity['experiment_id'],case['release_WM_setting_SHA'],case['release_config_SHA'])
        assert wm_identity['world_model_setting_sha256']==case['release_WM_setting_SHA']
    else:assert file_sha256(Path(case['config']))==loss['config_sha256']
    configure_execution(config);model,wm=load_world_model(Path(case['checkpoint']),device);configure_module_execution(model,config)
    model.eval().requires_grad_(False);versions=tuple(p._version for p in model.parameters())
    assert wm['checkpoint_sha256']==case['WM_SHA']and wm['seed']==2026092880
    arrays,manifest=load_dataset(Path(case['data']),case['split']);assert manifest['dataset_sha256']==loss['evaluation_data_sha256']
    source=experiment_data_spec(config,wm['experiment_id']);spec=experiment_data_spec(config,'ISOFLOP_B_DATA')
    assert manifest_matches_setting(wm,config,wm['experiment_id'],Path(case['config']))
    assert manifest_matches_setting(manifest,config,'ISOFLOP_B_DATA',Path(case['config']))and evaluation_dataset_owner_matches(config,'ISOFLOP_B_DATA',manifest)
    assert spec['benchmark']in ['mechanism_grid','keydoor']
    training=experiment_training_spec(config,wm['experiment_id'])
    assert training['batch_size']==64 and training['task_groups_per_batch']==4 and int(training.get('rollout_horizon',1))==int(training.get('query_sequence_horizon',1))==1
    assert training.get('validation_action_vocabulary_permutation','none')=='none'
    records=fixed_records(case,arrays,wm,training,source,loss);assert len(records)==128
    counts=K_ALL if not smoke_batches else[0,64,256];records=records[:smoke_batches]if smoke_batches else records
    rules=manifest['rules'];seeds=manifest['logical_map_seeds'];mode=config.get('evaluation',{}).get('nearest_state_distance_compute_mode','use_mm_for_euclid_dist_if_necessary')
    cache=OrderedDict();decodes=0
    def decoder(environment):
        nonlocal decodes
        if environment in cache:cache.move_to_end(environment);return cache[environment]
        seed=int(seeds[environment//len(rules)]);grid=public_environment_from_spec(seed,spec);rule=public_rule_from_name(str(rules[environment%len(rules)]),grid)
        states=public_states(grid,rule);images=np.stack([public_render(grid,s)for s in states])
        codes=model.encode(torch.from_numpy(images).to(device));ids=np.asarray([public_state_id(s,grid)for s in states],dtype=np.int64)
        result=(codes,ids,grid);cache[environment]=result;decodes+=1
        if len(cache)>96:cache.popitem(last=False)
        return result
    outputs={k:[]for k in counts};targets=[];currents=[];batch_mse={k:[]for k in counts};began=time.time()
    for b,record in enumerate(records):
        target=[];current=[]
        for group,e in enumerate(record['context_environment']):
            _,_,grid=decoder(e)
            ee=np.asarray(record['query_environment'][group*16:(group+1)*16]);qq=np.asarray(record['query_index'][group*16:(group+1)*16])
            for field,dest in [('query_successor',target),('query_current',current)]:
                dest.extend(int(public_state_id(public_observation_state(image,grid),grid))for image in arrays[field][ee,qq])
        targets.append(target);currents.append(current)
        for k in counts:
            batch=public_batch(arrays,record,k,device)
            query_latent=model.encode(batch[0]);tokens=model.encode_context(*batch[3:]);truth=model.encode(batch[2])
            prediction=model.predict_latent(query_latent,batch[1],tokens)
            value=float((prediction-truth).square().mean());batch_mse[k].append(value)
            ids=decode_groups(prediction,record['context_environment'],decoder,mode);outputs[k].append(ids)
            if parity and b==0:
                from world_model_icl.cli.train_world_model import build_sigreg,world_model_objective
                reference_training=dict(training);reference_training.pop('keydoor_auxiliary',None);reference_training.pop('mechanism_grid_position_auxiliary',None)
                sigreg=build_sigreg(reference_training,model.config.latent_dim).to(device)
                reference=world_model_objective(model,batch,sigreg,reference_training,None)
                assert np.isclose(value,float(reference['prediction']),rtol=2e-6,atol=2e-8),(value,float(reference['prediction']))
        if b%8==0 or b+1==len(records):print(json.dumps(dict(case=case['id'],batches=b+1,total=len(records),elapsed=time.time()-began)),flush=True)
    summary=[];target=np.asarray(targets);current=np.asarray(currents);changed=target!=current
    for k in counts:
        predicted=np.asarray(outputs[k]);correct=predicted==target;mse=float(np.mean(batch_mse[k]));old=next(v for v in loss['measured']['by_k']if v['k']==k)
        if not smoke_batches:assert np.isclose(mse,old['prediction'],rtol=2e-6,atol=2e-8),('Loss cohort/prediction mismatch',case['id'],k,mse,old['prediction'])
        summary.append(dict(K=k,queries=int(correct.size),correct=int(correct.sum()),accuracy=float(correct.mean()),prediction_MSE=mse,
            changed_queries=int(changed.sum()),changed_correct=int((correct&changed).sum())))
    assert versions==tuple(p._version for p in model.parameters())and not model.training
    return dict(schema='strict-minimum-paired-one-step-accuracy-v1',case=case['id'],classification='retrospective fixed loss-query cohort;not fresh final',
        smoke=bool(smoke_batches),environment=case['environment'],evaluation_split=case['split'],world_model_sha256=case['WM_SHA'],
        config_SHA=loss['config_sha256'],data_SHA=manifest['dataset_sha256'],parent_loss_SHA=case['loss_SHA'],parent_loss_path=case['loss'],
        executed_config_SHA=file_sha256(Path(case['config'])),world_model_setting_SHA=wm['world_model_setting_sha256'],
        parent_loss_config_SHA=loss['config_sha256'],configuration_relocated=bool(registration.get('release_binding')),
        K=counts,WM_seed=wm['seed'],evaluation_seed=loss['seed'],batches=len(records),batch_size=64,summary=summary,
        records=records,target_state_ids=targets,current_state_ids=currents,predicted_state_ids={str(k):v for k,v in outputs.items()},
        batch_prediction_MSE={str(k):v for k,v in batch_mse.items()},learner_inputs='public observation,action,all complete context transitions',
        evaluator_state_codebooks_never_learner_inputs=True,decoder='canonical nearest_state_indices;'+mode,
        parameter_versions_unchanged=True,test_weight_updates=False,canonical_objective_parity_checked=parity,
        existing_loss_MSE_parity=not bool(smoke_batches),codebooks_built=decodes,
        unique_environments=len({e for r in records for e in r['context_environment']}),
        elapsed_seconds=time.time()-began,execution=execution_metadata(device),command=__import__('sys').argv)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--case',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--smoke-batches',type=int,default=0);p.add_argument('--parity-check',action='store_true');a=p.parse_args()
    ensure_writable_output(a.output)
    if a.output.exists():raise FileExistsError(a.output)
    reg=read_registration(a.registration)
    if not reg.get('release_binding'):raise ValueError('Use a hash-bound release registration')
    result=measure(reg['cases'][a.case],reg,torch.device(a.device),a.smoke_batches,a.parity_check);result['registration_SHA']=file_sha256(a.registration);result['evaluator_SHA']=file_sha256(Path(__file__))
    atomic_json(a.output,result)
if __name__=='__main__':main()
