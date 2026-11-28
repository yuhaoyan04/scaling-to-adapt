"""Measure fixed public train/validation/dev cohorts on retained training-step states.

This CLI never updates a WM or selects checkpoints. It reuses the canonical
sampler, objective, model and isolated validation RNG in a separate GPU process.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from world_model_icl.compute import configure_execution,configure_module_execution,execution_metadata
from world_model_icl.data import (load_config,load_dataset,experiment_training_spec,
    experiment_data_spec,experiment_model_spec,WithoutReplacementTransitionSampler,
    sample_transition_batch,file_sha256)
from world_model_icl.model import GenericLatentWorldModel,GenericLatentWorldModelConfig
from world_model_icl.cli.train_world_model import build_sigreg,world_model_objective,validation_torch_random_stream
from world_model_icl.execution import atomic_json
from world_model_icl.paths import ensure_writable_output
from world_model_icl.recorded_inputs import read_registration,validate_relocated_config

FIELDS=['query_current','query_action','query_successor','context_current','context_action','context_successor']

def context_prefix(batch,k,device):
    """All K complete public records, without filtering or auxiliary inputs."""
    return tuple(torch.from_numpy(np.array(value if i<3 else value[:,:k],copy=True)).to(device)
                 for i,value in enumerate(batch))

@torch.inference_mode()
def measure(model,training,cohorts,device,seed,counts):
    model.eval().requires_grad_(False)
    sigreg=build_sigreg(training,model.config.latent_dim).to(device)
    policy=dict(training,validation_torch_rng='isolated_deterministic')
    result={}
    for split,arrays in cohorts.items():
        result[split]=[]
        for k in counts:
            values=[]
            with validation_torch_random_stream(seed,policy,device):
                for b in range(len(arrays[0])):
                    batch=context_prefix([a[b]for a in arrays],k,device)
                    objective=world_model_objective(model,batch,sigreg,training,None)
                    values.append({key:float(objective[key])for key in ['loss','prediction','sigreg']})
            result[split].append(dict(K=k,batches=len(values),
                **{key:float(np.mean([v[key]for v in values]))for key in values[0]}))
    return result

def prepare(registration,out):
    reg=read_registration(registration);out.mkdir(parents=True,exist_ok=False)
    first=reg['families'][0];config=load_config(Path(first['config']));training=experiment_training_spec(config,first['experiment_id']);source=experiment_data_spec(config,first['experiment_id'])
    metadata={}
    for split,path in reg['datasets'].items():
        arrays,manifest=load_dataset(Path(path),split);assert manifest['dataset_sha256']==reg['data_hashes'][split]
        rng=np.random.default_rng(reg['evaluation_seed']);records=[];batches=[]
        if split=='train':
            blocks=[b-a+1 for a,b in source['train_logical_map_seed_blocks']]
            sampler=WithoutReplacementTransitionSampler(arrays,training['batch_size'],training['task_groups_per_batch'],len(source['source_rules']),first['seed'],blocks,training['topology_tile_size'],training.get('query_tile_records'))
            baseline=sampler.state_dict();steps=sorted(rng.choice(reg['training_cohort_prefix_steps'],reg['batches'],replace=False).tolist())
            for step in steps:
                sampler.load_state_dict({**baseline,'group_cursor':step*sampler.task_groups})
                e,q,c=sampler.sample_indices();records.append(dict(training_step_zero_based=step,query_environment=e.tolist(),query_index=q.tolist(),context_environment=c.tolist()))
                sampler.load_state_dict({**baseline,'group_cursor':step*sampler.task_groups});batches.append(tuple(v.cpu().numpy()for v in sampler.sample(256,torch.device('cpu'))))
        else:
            for _ in range(reg['batches']):
                sampled=sample_transition_batch(arrays,training['batch_size'],256,rng,torch.device('cpu'),task_groups=training['task_groups_per_batch'],return_environment_indices=True,return_sample_indices=True)
                batch,e,q=sampled[:6],sampled[6],sampled[7];c=sampled[8]if len(sampled)>8 else e[::training['batch_size']//training['task_groups_per_batch']];records.append(dict(query_environment=e.tolist(),query_index=q.tolist(),context_environment=c.tolist()));batches.append(tuple(v.cpu().numpy()for v in batch))
        own=out/split;own.mkdir();files={}
        for i,field in enumerate(FIELDS):
            p=own/(field+'.npy');np.save(p,np.stack([b[i]for b in batches]));files[p.name]=dict(sha256=file_sha256(p),shape=list(np.load(p,mmap_mode='r').shape))
        atomic_json(own/'COHORT.json',dict(split=split,parent_data_sha256=manifest['dataset_sha256'],fixed_across_all_steps_and_models=True,batches=reg['batches'],records=records,files=files,public_inputs_only=True,learner_record=['observation','action','next_observation']))
        metadata[split]=dict(path=str(own),manifest_SHA=file_sha256(own/'COHORT.json'));del batches,arrays
    atomic_json(out/'COMPLETE.json',dict(passed=True,splits=metadata,registration_SHA=file_sha256(registration)))

def validate_snapshot_scope(raw,family,registration):
    """Names/seeds alone cannot distinguish the two regularization arms."""
    if raw.get('schema')=='world-model-training-step-observation-v1':
        manifest=Path(family['output'])/'manifest.json'
        assert file_sha256(manifest)==raw['endpoint_manifest_SHA']
        identity=json.loads(manifest.read_text())
        assert identity['checkpoint_sha256']==raw['endpoint_checkpoint_SHA']
    else:
        assert raw.get('schema')=='world-model-training-recovery-v1'
        identity=raw['identity']
    assert identity['experiment_id']==family['experiment_id']and identity['seed']==family['seed']
    assert identity['config_sha256']==family['config_SHA'],'Wrong regularization/configuration arm'
    assert identity['train_sha256']==registration['data_hashes']['train']
    assert identity['validation_sha256']==registration['data_hashes']['validation']
    assert int(raw['completed_steps'])in family['expected_steps']

def prior_measurement(reg,family,step,snapshot_SHA):
    key=family['id']+f'/step_{step:09d}.json'
    path=Path(reg['existing_measurement_root'])/key
    assert file_sha256(path)==reg['existing_measurement_SHA'][key],'Prior measurement bytes changed'
    prior=json.loads(path.read_text())
    assert prior['family']==family['id'] and prior['N']==family['N'] and prior['step']==step and prior['seed']==family['seed']
    assert prior['snapshot_SHA']==snapshot_SHA and prior['K']==reg['existing_K']
    assert prior['cohort_manifest_SHA']==reg['cohort_manifest_SHA']
    assert not prior['training_updates']and not prior['development_used_for_selection']
    return path,prior


def merge_context_measurements(prior,additional,counts,weight):
    """Retain measured values exactly;reject duplicate/missing or mismatched K."""
    import math
    assert set(prior)==set(additional)=={'train','validation','development'}
    result={}
    for split in prior:
        old={r['K']:r for r in prior[split]};new={r['K']:r for r in additional[split]}
        assert len(old)==len(prior[split])and len(new)==len(additional[split])
        assert not(set(old)&set(new)),'Overlapping context measurements'
        assert set(old)|set(new)==set(counts),'Missing context measurements'
        result[split]=[old.get(k,new.get(k))for k in counts]
        assert len({r['sigreg']for r in result[split]})==1,'SIGReg/query pairing changed'
        for r in result[split]:
            assert r['batches']==32
            assert all(math.isfinite(r[k])for k in ['loss','prediction','sigreg'])
            assert math.isclose(r['loss'],r['prediction']+weight*r['sigreg'],rel_tol=1e-6,abs_tol=2e-7)
    return result


def _progress_cohorts(reg):
    root=Path(reg['cohorts']);assert json.loads((root/'COMPLETE.json').read_text())['passed'];result={}
    for split in ['train','validation','development']:
        directory=root/split;manifest=json.loads((directory/'COHORT.json').read_text())
        assert file_sha256(directory/'COHORT.json')==reg['cohort_manifest_SHA'][split]
        for name,record in manifest['files'].items():assert file_sha256(directory/name)==record['sha256']
        result[split]=[np.load(directory/(field+'.npy'),mmap_mode='r')for field in FIELDS]
    return result


def parity_progress(registration,out,family_index,device):
    reg=read_registration(registration);f=reg['families'][family_index];config=load_config(Path(f['config']));configure_execution(config);device=torch.device(device);cohorts=_progress_cohorts(reg)
    if reg.get('release_binding'):validate_relocated_config(f['config'],config,f['experiment_id'],f['release_WM_setting_SHA'],f['release_config_SHA'])
    checkpoint=Path(f['capture'])/f"step_{f['endpoint_steps']:09d}.pt";state=torch.load(checkpoint,map_location='cpu',weights_only=False);validate_snapshot_scope(state,f,reg)
    source,prior=prior_measurement(reg,f,f['endpoint_steps'],file_sha256(checkpoint))
    model=GenericLatentWorldModel(GenericLatentWorldModelConfig(**experiment_model_spec(config,f['experiment_id']))).to(device);configure_module_execution(model,config);model.load_state_dict(state['model'])
    training=experiment_training_spec(config,f['experiment_id']);measured=measure(model,training,cohorts,device,reg['evaluation_seed'],reg['existing_K'])
    assert measured==prior['metrics'],'Existing K metric parity failed;do not release extension'
    atomic_json(out,dict(passed=True,family=f['id'],weight=training['sigreg_weight'],existing_K=reg['existing_K'],all27metrics_exact=True,prior_source=str(source),prior_SHA=file_sha256(source),snapshot_SHA=file_sha256(checkpoint),registration_SHA=file_sha256(registration),training_updates=False))


def evaluate_stream(registration,out,worker_index,workers,device):
    reg=read_registration(registration);config=load_config(Path(reg['families'][0]['config']));configure_execution(config);device=torch.device(device)
    cohort_root=Path(reg['cohorts']);proof=json.loads((cohort_root/'COMPLETE.json').read_text());assert proof['passed'];cohorts={}
    for split in ['train','validation','development']:
        p=cohort_root/split;j=json.loads((p/'COHORT.json').read_text())
        if reg.get('cohort_manifest_SHA'):assert file_sha256(p/'COHORT.json')==reg['cohort_manifest_SHA'][split]
        for n,v in j['files'].items():assert file_sha256(p/n)==v['sha256']
        cohorts[split]=[np.load(p/(f+'.npy'),mmap_mode='r')for f in FIELDS]
    out.mkdir(parents=True,exist_ok=False);models={};tasks=reg['families'];done=set();cache={};failed=False
    while True:
        progressed=False;all_finished=True
        for family in tasks:
            name=family['id'];directory=Path(family['capture']);complete=directory/'COMPLETE.json'
            if not complete.exists():all_finished=False
            snapshots=[p for p in sorted(directory.glob('step_*.pt'))if family['expected_steps'].index(int(p.stem.split('_')[1]))%workers==worker_index]
            for checkpoint in snapshots:
                key=name+'/'+checkpoint.name
                if key in done:continue
                reused=False
                for reuse_root in reg.get('reuse_measurement_roots',[]):
                    prior=Path(reuse_root)/name/(checkpoint.stem+'.json')
                    if not prior.exists():continue
                    observed=json.loads(prior.read_text())
                    if observed['snapshot_SHA']!=file_sha256(checkpoint):raise ValueError('reusedsnapshotbyteschanged')
                    assert observed['cohort_manifest_SHA']=={split:file_sha256(cohort_root/split/'COHORT.json')for split in cohorts}
                    target=out/name/(checkpoint.stem+'.json');target.parent.mkdir(parents=True,exist_ok=True)
                    import shutil
                    shutil.copy2(prior,target);assert file_sha256(target)==file_sha256(prior)
                    done.add(key);progressed=True;reused=True;break
                if reused:break
                raw=torch.load(checkpoint,map_location='cpu',weights_only=False)
                validate_snapshot_scope(raw,family,reg)
                step=int(raw['completed_steps'])
                assert step>=reg['training_cohort_prefix_steps']
                if name not in models:
                    c=load_config(Path(family['config']));training=experiment_training_spec(c,family['experiment_id']);model=GenericLatentWorldModel(GenericLatentWorldModelConfig(**experiment_model_spec(c,family['experiment_id']))).to(device);configure_module_execution(model,c);models[name]=(model,training)
                    if reg.get('release_binding'):validate_relocated_config(family['config'],c,family['experiment_id'],family['release_WM_setting_SHA'],family['release_config_SHA'])
                model,training=models[name];model.load_state_dict(raw['model']);versions=tuple(v._version for v in model.parameters());extra_metadata={}
                if reg.get('additional_K'):
                    source,prior=prior_measurement(reg,family,step,file_sha256(checkpoint))
                    assert prior['objective']=='latent prediction MSE + '+str(training['sigreg_weight'])+' SIGReg'
                    additional=measure(model,training,cohorts,device,reg['evaluation_seed'],reg['additional_K'])
                    metrics=merge_context_measurements(prior['metrics'],additional,reg['K'],training['sigreg_weight'])
                    extra_metadata=dict(reused_context_counts=reg['existing_K'],newly_measured_context_counts=reg['additional_K'],prior_measurement=str(source),prior_measurement_SHA=file_sha256(source))
                else:metrics=measure(model,training,cohorts,device,reg['evaluation_seed'],reg['K'])
                assert versions==tuple(v._version for v in model.parameters())
                target=out/name/(checkpoint.stem+'.json');atomic_json(target,dict(schema='fixed-cohort-training-step-loss-v1',family=name,N=family['N'],step=step,K=reg['K'],seed=family['seed'],snapshot=str(checkpoint),snapshot_SHA=file_sha256(checkpoint),cohort_manifest_SHA={s:file_sha256(cohort_root/s/'COHORT.json')for s in cohorts},metrics=metrics,**extra_metadata,objective='latent prediction MSE + '+str(training['sigreg_weight'])+' SIGReg',sigreg_weight=training['sigreg_weight'],training_updates=False,development_used_for_selection=False,evaluator_SHA=file_sha256(Path(__file__)),command=sys.argv,execution=execution_metadata(device)))
                done.add(key);progressed=True
                atomic_json(out/'PROGRESS.json',dict(worker=worker_index,completed_snapshots=len(done),latest_family=name,latest_step=step,time=time.time()))
                break
        if all_finished:
            expected=sum(sum(i%workers==worker_index for i,_ in enumerate(json.loads((Path(f['capture'])/'COMPLETE.json').read_text())['steps']))for f in tasks)
            if len(done)==expected:break
        if (Path(reg['plan_directory'])/'CAPTURE_FAILURE.json').exists():raise RuntimeError('Capture failure retained;stream held')
        if not progressed:time.sleep(.5)
    atomic_json(out/'COMPLETE.json',dict(passed=True,worker=worker_index,snapshots=len(done),families=[f['id']for f in tasks],registration_SHA=file_sha256(registration)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--prepare',action='store_true');p.add_argument('--parity-family-index',type=int);p.add_argument('--worker-index',type=int,default=0);p.add_argument('--workers',type=int,default=2);p.add_argument('--device',default='cpu');a=p.parse_args();ensure_writable_output(a.output)
    if a.prepare:prepare(a.registration,a.output)
    elif a.parity_family_index is not None:parity_progress(a.registration,a.output,a.parity_family_index,a.device)
    else:evaluate_stream(a.registration,a.output,a.worker_index,a.workers,a.device)
if __name__=='__main__':main()
