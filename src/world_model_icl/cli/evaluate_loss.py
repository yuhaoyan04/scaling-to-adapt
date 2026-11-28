"""Measure a frozen WM objective;explicitly distinguish the base and auxiliary totals."""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from contextlib import contextmanager,nullcontext

import torch

from world_model_icl.checkpoint import load_world_model
from world_model_icl.compute import configure_execution, configure_module_execution, execution_metadata
from world_model_icl.data import (evaluation_dataset_owner_matches, experiment_data_spec,
    experiment_training_spec, file_sha256, load_config, load_dataset, manifest_matches_setting,
    source_training_query_subset, WithoutReplacementTransitionSampler)
from world_model_icl.cli.train_world_model import build_sigreg, build_training_auxiliary,validate, validation_torch_random_stream, world_model_objective
from world_model_icl.execution import atomic_json
from world_model_icl.paths import ensure_writable_output, project_root


def consumed_batch_replay(arrays, training, source_spec, wm, policy, batches):
    """Replay exact public minibatches from the completed canonical SGD prefix.

    Step IDs are chosen independently of losses. Sampler state is random-access
    only for its registered sequential, non-repeated mode. Metadata never enters
    the learner; all K complete context records remain ordinary attention inputs.
    """
    import hashlib
    import numpy as np

    benchmark=source_spec.get('benchmark')
    kd_registered=(benchmark=='keydoor' and policy.get('benchmark')=='keydoor'
        and bool(training.get('keydoor_auxiliary')) and policy.get('complete_saved_auxiliary_required') is True)
    if (not (benchmark=='mechanism_grid' or kd_registered)
            or training.get('query_sampling') != 'topology_interleaved_without_replacement'
            or training.get('query_batch_order', 'sequential') != 'sequential'
            or training.get('source_query_reuse')
            or int(training.get('rollout_horizon', 1)) != 1
            or (training.get('keydoor_auxiliary') and not kd_registered)
            or training.get('mechanism_grid_position_auxiliary')
            or policy.get('sampler') != 'canonical_consumed_batches_v1'
            or policy.get('prefix_steps') != 'checkpoint_endpoint'
            or not 1 <= batches <= int(wm['steps'])
            or int(wm['steps'])*int(training['batch_size']) > arrays['query_action'].size):
        raise ValueError('consumed-batch replay requires a complete one-step MG training prefix')
    blocks = [high-low+1 for low, high in source_spec['train_logical_map_seed_blocks']]
    sampler = WithoutReplacementTransitionSampler(
        arrays, training['batch_size'], training['task_groups_per_batch'],
        len(source_spec['source_rules']), int(wm['seed']), blocks,
        training['topology_tile_size'], training.get('query_tile_records'),
    )
    window = policy.get('terminal_window_steps')
    if window is not None and (type(window) is not int or not batches <= window <= int(wm['steps'])):
        raise ValueError('terminal replay window must contain all selected consumed batches')
    first_step = 0 if window is None else int(wm['steps']) - window
    rng = np.random.default_rng(policy['evaluation_seed'])
    steps = (rng.choice(int(wm['steps'])-first_step, size=batches, replace=False)+first_step).tolist()
    baseline = sampler.state_dict()
    digest = hashlib.sha256()
    records = []
    for step in steps:
        sampler.load_state_dict({**baseline, 'group_cursor': int(step)*sampler.task_groups})
        environment, query, selected = sampler.sample_indices()
        record = dict(step_zero_based=int(step), query_environment=environment.tolist(),
                      query_index=query.tolist(), context_environment=selected.tolist())
        records.append(record)
        for field in ['query_current','query_action','query_successor',
                      'context_current','context_action','context_successor']:
            value = (arrays[field][environment, query] if field.startswith('query_')
                     else arrays[field][selected])
            value = np.ascontiguousarray(value)
            digest.update(field.encode());digest.update(str((value.shape,value.dtype.str)).encode())
            digest.update(value.tobytes())
    replay = dict(sampler=sampler, baseline=baseline, step_indices=steps)
    proof = dict(sampler='canonical_consumed_batches_v1', prefix_steps=int(wm['steps']),
        selected_batches=batches, sampled_without_replacement=True,
        terminal_window_steps=window, window_first_step_zero_based=first_step,
        public_cohort_sha256=digest.hexdigest(), batch_records=records,
        distinct_training_environments=len({e for r in records for e in r['context_environment']}),
        model_mode='eval;dropout disabled;frozen weights',
        scope='exact original training minibatch grouping sampled across the consumed prefix',
        not_original_terminal_training_loss=True, not_unseen_split_evidence=True)
    return replay, proof


def consumed_training_probe(arrays, training, source_spec, wm, policy):
    """A fixed public cohort drawn only from this WM's consumed query prefix.

    This is an eval-mode training-set measurement, not the recorded online
    training loss or an unseen-split evaluation. Complete context prefixes and
    the registered objective remain unchanged.
    """
    import hashlib
    import numpy as np

    prefix = policy['prefix_steps']
    if (type(prefix) is not int or prefix < 1 or prefix > int(wm['steps'])
            or source_spec.get('benchmark') != 'mechanism_grid'
            or training.get('query_batch_order', 'sequential') != 'sequential'
            or int(training.get('rollout_horizon', 1)) != 1
            or training.get('keydoor_auxiliary')
            or training.get('mechanism_grid_position_auxiliary')):
        raise ValueError('training probe requires a consumed one-step MG prefix')
    subset, proof = source_training_query_subset(
        arrays, training, source_spec, int(wm['seed']), prefix,
        {key: policy[key] for key in ['max_topologies', 'queries_per_environment', 'seed']},
    )
    environments = np.asarray(sorted(subset), dtype=np.int64)
    if len(environments) < int(training['task_groups_per_batch']):
        raise ValueError('training probe has too few complete task groups')
    queries = np.stack([subset[int(index)] for index in environments])
    selected = {}
    digest = hashlib.sha256()
    for field in ['query_current', 'query_action', 'query_successor',
                  'context_current', 'context_action', 'context_successor']:
        value = (arrays[field][environments[:, None], queries]
                 if field.startswith('query_') else arrays[field][environments])
        selected[field] = value
        digest.update(field.encode())
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return selected, {**proof, 'public_cohort_sha256': digest.hexdigest(),
        'environment_query_indices': {str(k): list(map(int, v)) for k, v in subset.items()},
        'model_mode': 'eval;dropout disabled;frozen weights',
        'scope': 'previously consumed training queries with controlled public context prefixes',
        'not_original_terminal_training_loss': True, 'not_unseen_split_evidence': True}


@contextmanager
def frozen_public_encoding_cache(model, arrays):
    """Memoize only frozen public RGB encodings and independent record tokens.

    A full context may be encoded once,but only the requested unfiltered prefix
    reaches attention. Every cache lookup binds the actual RGB/action bytes.
    This cache is process-local and cannot be used with trainable weights.
    """
    import hashlib
    import numpy as np

    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('public encoding cache requires an entirely frozen eval-mode WM')
    versions=tuple(p._version for p in model.parameters())
    original_encode=model.encode;original_context=model.encode_context
    image_cache={};context_cache={};first_records={}
    stats=dict(encoder_hits=0,encoder_misses=0,context_hits=0,context_environments_encoded=0)
    fields=['context_current','context_action','context_successor']
    def digest(values):
        h=hashlib.sha256()
        for value in values:
            value=np.ascontiguousarray(value)
            h.update(str((value.shape,value.dtype.str)).encode());h.update(value.tobytes())
        return h.digest()
    def unchanged():
        if model.training or any(p.requires_grad for p in model.parameters())or versions!=tuple(p._version for p in model.parameters()):
            raise ValueError('frozen public cache cannot survive parameter/mode changes')
    for index in range(len(arrays['context_action'])):
        key=digest([arrays[field][index,:1]for field in fields])
        first_records.setdefault(key,[]).append(index)
    def encode(observation):
        unchanged();key=digest([observation.detach().cpu().numpy()])
        if key not in image_cache:
            image_cache[key]=original_encode(observation);stats['encoder_misses']+=1
        else:stats['encoder_hits']+=1
        return image_cache[key]
    def context(current,action,successor):
        unchanged();count=current.shape[1]
        if not count:return original_context(current,action,successor)
        tensors=[current,action,successor];public=[t.detach().cpu().numpy()for t in tensors];results=[]
        for group in range(current.shape[0]):
            values=[a[group]for a in public];key=digest(values)
            if key not in context_cache:
                first=digest([a[:1]for a in values]);candidates=first_records.get(first,[])
                matches=[i for i in candidates if all(np.array_equal(arrays[field][i,:count],value)
                    for field,value in zip(fields,values))]
                if not matches:raise ValueError('public context bytes do not belong to the bound data')
                environment=matches[0]
                full=[torch.from_numpy(np.array(arrays[field][environment:environment+1],copy=True)).to(current.device)
                      for field in fields]
                tokens=original_context(*full)
                # The canonical token encoder operates on each complete
                # transition independently;query-conditioned attention stays
                # outside this cache and reads only all K supplied records.
                for k in range(1,len(arrays['context_action'][environment])+1):
                    if k not in {1,2,4,8,16,32,64,128,256,count}:continue
                    context_cache[digest([arrays[field][environment,:k]for field in fields])]=tokens[:,:k]
                stats['context_environments_encoded']+=1
            else:stats['context_hits']+=1
            results.append(context_cache[key])
        return torch.cat(results,dim=0)
    model.encode=encode;model.encode_context=context
    try:yield stats
    finally:model.encode=original_encode;model.encode_context=original_context


def representation_statistics(target, prediction, current):
    """Scale-aware diagnostics,without treating a low self-learned MSE as accuracy."""
    target=target.detach().double().cpu();prediction=prediction.detach().double().cpu();current=current.detach().double().cpu()
    centered=target-target.mean(0);cov=centered.T@centered/len(target)
    spectrum=torch.linalg.eigvalsh(cov).clamp_min(0);trace=spectrum.sum()
    probabilities=spectrum/trace.clamp_min(1e-30)
    effective_rank=torch.exp(-(probabilities*probabilities.clamp_min(1e-30).log()).sum()) if trace>0 else torch.tensor(0.)
    variance=centered.square().mean();mse=(prediction-target).square().mean()
    return dict(target_variance=float(variance),target_mean_squared=float(target.mean(0).square().mean()),
        target_effective_rank=float(effective_rank),latent_dimensions=target.shape[1],
        target_mean_dimension_std=float(cov.diag().clamp_min(0).sqrt().mean()),
        prediction_variance=float((prediction-prediction.mean(0)).square().mean()),
        MSE=float(mse),mean_latent_baseline_MSE=float(variance),
        identity_baseline_MSE=float((current-target).square().mean()),
        variance_normalized_MSE=None if variance<=1e-30 else float(mse/variance),
        leading_eigenvalue_fraction=None if trace<=1e-30 else float(spectrum[-1]/trace))


@torch.inference_mode()
def audit_public_prediction(model, arrays, device, *, context_counts, rules):
    """Exhaustive paired RGB-only diagnostic against a no-motion predictor.

    The identity baseline predicts enc(o_t),not a simulator state. All K
    complete context records enter the unchanged model. No simulator replay,
    state decoder,goal,distance head or planner is involved.
    """
    import numpy as np
    model.eval().requires_grad_(False)
    if not context_counts or context_counts[0]!=0:
        raise ValueError('public prediction audit requires the K0 reference')
    rows=[]
    for index in range(len(arrays['query_action'])):
        current=model.encode(torch.from_numpy(np.array(arrays['query_current'][index],copy=True)).to(device))
        target=model.encode(torch.from_numpy(np.array(arrays['query_successor'][index],copy=True)).to(device))
        action=torch.from_numpy(np.array(arrays['query_action'][index],copy=True)).to(device)
        identity=(current.double()-target.double()).square().mean(-1)
        variance=(target.double()-target.double().mean(0)).square().mean()
        reference=None
        for k in context_counts:
            records=[torch.from_numpy(np.array(arrays[name][index:index+1,:k],copy=True)).to(device)
                     for name in ['context_current','context_action','context_successor']]
            tokens=model.encode_context(*records)
            prediction=model.predict_latent(current,action,tokens)
            errors=(prediction.double()-target.double()).square().mean(-1)
            if reference is None:reference=errors.clone()
            mse=float(errors.mean());persist=float(identity.mean());zero=float(reference.mean())
            rows.append(dict(environment_index=index,rule=rules[index%len(rules)],K=k,queries=len(errors),
                prediction_MSE=mse,identity_baseline_MSE=persist,target_within_environment_variance=float(variance),
                prediction_skill=None if persist<=1e-30 else 1-mse/persist,
                ICL_error_reduction=None if zero<=1e-30 else 1-mse/zero,
                query_squared_errors=errors.tolist(),identity_squared_errors=identity.tolist()))
    return dict(rows=rows,paired_queries_across_K=True,exhaustive_public_queries=True,
        weights_updated=False,baseline='identity:predict enc(current public RGB)',
        prediction_skill='1 - sum prediction squared error / sum identity squared error;negative values retained',
        ICL_error_reduction='1 - sum prediction squared error at K / sum prediction squared error at K0',
        target_variance='within each environment,over all original query-successor image latents',
        caveat='latent-space diagnostics,not physical-coordinate accuracy or navigation success')


@torch.inference_mode()
def audit_representation(model, arrays, device, *, seed, batches_per_k, context_counts=None):
    from world_model_icl.data import sample_transition_batch
    import numpy as np
    rows=[];reference=None
    counts=[0,64,256]if context_counts is None else list(context_counts)
    if not counts or len(set(counts))!=len(counts)or any(type(k)is not int or not 0<=k<=256 for k in counts):raise ValueError('invalid representation-audit context counts')
    for k in counts:
        rng=np.random.default_rng(seed);targets=[];predictions=[];currents=[];within=[];predicted_within=[]
        for _ in range(batches_per_k):
            current,action,successor,cc,ca,cs=sample_transition_batch(arrays,64,k,rng,device,task_groups=4)
            z=model.encode(current);target=model.encode(successor);tokens=model.encode_context(cc,ca,cs)
            prediction=model.predict_latent(z,action,tokens)
            targets.append(target.cpu());predictions.append(prediction.cpu());currents.append(z.cpu())
            groups=target.reshape(4,16,-1);pg=prediction.reshape(4,16,-1)
            within.append((groups-groups.mean(1,keepdim=True)).reshape(64,-1).cpu())
            predicted_within.append((pg-pg.mean(1,keepdim=True)).reshape(64,-1).cpu())
        target=torch.cat(targets);prediction=torch.cat(predictions);current=torch.cat(currents)
        if reference is not None and not torch.equal(target,reference):raise ValueError('audit K query pairing changed')
        reference=target
        row=representation_statistics(target,prediction,current)
        row.update(K=k,queries=len(target),within_group_target_variance=float(torch.cat(within).double().square().mean()),
            within_group_prediction_variance=float(torch.cat(predicted_within).double().square().mean()))
        rows.append(row)
    return dict(rows=rows,paired_queries_across_K=True,weights_updated=False,
        note='Retrospective fixed-query representation diagnostic,not a replacement for original test loss;global variance includes map differences;within-group variance uses16queries from the same map/rule')


@torch.inference_mode()
def evaluate(model, arrays, training, device, *, seed, batches_per_k, objective_scope='registered',auxiliary=None,
             query_segments=1,paired_sigreg_across_k=False,consumed_replay=None):
    """Reuse exactly the canonical objective and ordinary public-RGB sampler."""
    if objective_scope not in {'registered','base'}:raise ValueError('unsupported objective scope')
    if int(training.get('rollout_horizon',1))<1:raise ValueError('positive registered objective horizon required')
    if objective_scope=='base'and auxiliary is not None:raise ValueError('base scope must exclude auxiliary')
    if objective_scope=='registered'and(training.get('keydoor_auxiliary')or training.get('mechanism_grid_position_auxiliary'))and auxiliary is None:
        raise ValueError('registered auxiliary total requires the matching saved training decoder;use explicit base scope only for MSE+SIGReg')
    if batches_per_k < 1:
        raise ValueError('positive evaluation batch count required')
    frozen = dict(training, validation_batches_per_k=batches_per_k,
                  validation_context_count_sampling='registered',
                  validation_query_pairing='identical_across_k',
                  validation_torch_rng='isolated_deterministic')
    sigreg = build_sigreg(frozen, model.config.latent_dim).to(device)
    if consumed_replay is not None:
        import numpy as np
        if (not paired_sigreg_across_k or (auxiliary is not None and not training.get('keydoor_auxiliary')) or objective_scope!='registered'
                or query_segments!=1 or int(training.get('rollout_horizon',1))!=1
                or len(consumed_replay['step_indices'])!=batches_per_k):
            raise ValueError('consumed replay requires a paired frozen one-step objective')
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('consumed replay requires an entirely frozen eval-mode WM')
        sampler=consumed_replay['sampler'];rows=[]
        for count in frozen['context_counts']:
            values=[]
            with validation_torch_random_stream(seed,frozen,device):
                for step in consumed_replay['step_indices']:
                    sampler.load_state_dict({**consumed_replay['baseline'],
                                             'group_cursor':int(step)*sampler.task_groups})
                    batch=sampler.sample(int(count),device)
                    result=world_model_objective(model,batch,sigreg,frozen,auxiliary)
                    values.append({k:float(result[k])for k in ['loss','prediction','sigreg']})
            rows.append(dict(k=int(count),batches=batches_per_k,
                **{k:float(np.mean([v[k]for v in values]))for k in ['loss','prediction','sigreg']}))
        return dict(mean_loss=float(np.mean([r['loss']for r in rows])),
                    mean_prediction_mse=float(np.mean([r['prediction']for r in rows])),
                    mean_sigreg=float(np.mean([r['sigreg']for r in rows])),by_k=rows)
    if paired_sigreg_across_k:
        # Evaluation-only variance reduction:use identical query draws and
        # regularizer projections at each K. Never change legacy arithmetic.
        rows=[]
        for count in frozen['context_counts']:
            setting=dict(frozen,context_counts=[count])
            with validation_torch_random_stream(seed,setting,device):
                rows.extend(validate(model,sigreg,auxiliary,arrays,setting,device,seed,query_segments)['by_k'])
        return dict(mean_loss=sum(r['loss'] for r in rows)/len(rows),
                    mean_prediction_mse=sum(r['prediction'] for r in rows)/len(rows),
                    mean_sigreg=sum(r['sigreg'] for r in rows)/len(rows),by_k=rows)
    with validation_torch_random_stream(seed,frozen,device):
        if query_segments==1:
            return validate(model,sigreg,auxiliary,arrays,frozen,device,seed)
        return validate(model,sigreg,auxiliary,arrays,frozen,device,seed,query_segments)


def training_probe_is_registered(registration: Path, ledger: dict) -> bool:
    """Match this scope exactly while ignoring unrelated ledger record schemas."""
    registration=registration.resolve()
    digest=file_sha256(registration)
    return any(row.get('path') is not None
               and Path(row['path']).resolve()==registration
               and row.get('new_sha256')==digest
               for row in ledger.get('scoped_study_registrations',[]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--world-model',type=Path,required=True)
    parser.add_argument('--training-auxiliary',type=Path,
                        help='Exact saved training decoder;otherwise resolve the WM manifest entry')
    parser.add_argument('--target-experiment-id',required=True)
    parser.add_argument('--evaluation-data',type=Path,required=True)
    parser.add_argument('--evaluation-split',choices=['train','validation','development','final'],required=True)
    parser.add_argument('--training-probe-registration',type=Path,
                        help='Hash-registered retrospective consumed-query training-loss cohort')
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--batches-per-k',type=int,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--representation-audit',action='store_true')
    parser.add_argument('--public-prediction-audit',action='store_true',
                        help='Exhaustive native RGB-only prediction and identity-baseline diagnostic')
    parser.add_argument('--objective-scope',choices=['registered','base'],default='registered')
    parser.add_argument('--context-counts',type=int,nargs='+')
    parser.add_argument('--rule-names',nargs='+',help='Evaluate complete environments for these rules;never filter context records')
    parser.add_argument('--paired-sigreg-across-k',action='store_true')
    parser.add_argument('--cache-frozen-public-encodings',action='store_true')
    args=parser.parse_args()
    if (args.evaluation_split=='train') != (args.training_probe_registration is not None):
        raise ValueError('training split requires its own training-probe registration')
    if args.training_probe_registration is not None and (
            args.rule_names is not None or args.representation_audit or args.public_prediction_audit
            or args.training_auxiliary is not None or args.objective_scope!='registered'
            or not args.paired_sigreg_across_k):
        raise ValueError('training probe requires the unchanged paired registered objective')
    ensure_writable_output(args.output)
    if args.output.exists():raise FileExistsError(args.output)
    config=load_config(args.config)
    if not args.public_prediction_audit or args.target_experiment_id.startswith('ISOFLOP_'):
        configure_execution(config)
    device=torch.device(args.device)
    model,wm=load_world_model(args.world_model,device)
    # Original non-IsoFLOP prediction used contiguous convolutions. Preserve
    # that producer's forward numerics for this optional read-only audit;
    # ordinary loss measurement retains its existing execution policy.
    if not args.public_prediction_audit or args.target_experiment_id.startswith('ISOFLOP_'):
        configure_module_execution(model,config)
    arrays,manifest=load_dataset(args.evaluation_data,args.evaluation_split)
    source=wm['experiment_id'];spec=experiment_data_spec(config,args.target_experiment_id)
    if (spec.get('benchmark')not in {'mechanism_grid','keydoor','continuous_2d','dm_control'}
            or not manifest_matches_setting(wm,config,source,args.config)
            or not manifest_matches_setting(manifest,config,args.target_experiment_id,args.config)
            or not evaluation_dataset_owner_matches(config,args.target_experiment_id,manifest)):
        raise ValueError('frozen WM or evaluation public-data setting differs')
    training=experiment_training_spec(config,source)
    probe_proof=None;consumed_replay=None
    if args.training_probe_registration is not None:
        registration=args.training_probe_registration.resolve()
        from world_model_icl.recorded_inputs import read_registration
        policy=read_registration(registration)
        if not policy.get('release_binding'):
            raise ValueError('Use a hash-bound release consumed-query registration')
        allowed=any(row['world_model_setting_sha256']==wm['world_model_setting_sha256']
                    and row['seed']==wm['seed']
                    and Path(row['checkpoint']).resolve()==args.world_model.resolve()
                    for row in policy['allowed_models'])
        if (policy.get('schema')!='seen-training-query-loss-v1' or not allowed
                or wm['train_sha256']!=policy['parent_dataset_sha256']
                or file_sha256(args.evaluation_data)!=policy['parent_dataset_sha256']
                or args.context_counts!=policy['context_counts']
                or args.seed!=policy['evaluation_seed']
                or args.batches_per_k not in policy['allowed_batches_per_K']):
            raise ValueError('training probe model/data/context scope differs')
        if policy.get('sampler')=='canonical_consumed_batches_v1':
            consumed_replay,probe_proof=consumed_batch_replay(
                arrays,training,experiment_data_spec(config,source),wm,policy,args.batches_per_k)
        else:
            arrays,probe_proof=consumed_training_probe(
                arrays,training,experiment_data_spec(config,source),wm,policy)
        probe_proof.update(registration_sha256=file_sha256(registration),
                           parent_dataset_sha256=policy['parent_dataset_sha256'],
                           prefix_steps=wm['steps']if consumed_replay is not None else policy['prefix_steps'],
                           measurement_role='smoke'if args.batches_per_k==2 else'registered endpoint training-set evaluation')
        model.eval().requires_grad_(False)
        frozen_versions=tuple(p._version for p in model.parameters())
    selected_rules=manifest['rules']
    if args.rule_names is not None:
        import numpy as np
        if len(set(args.rule_names))!=len(args.rule_names)or not set(args.rule_names)<=set(manifest['rules']):
            raise ValueError('evaluation rule cohort differs from original dataset')
        selected_rules=args.rule_names
        indices=np.asarray([i for i in range(len(arrays['query_action']))
                            if manifest['rules'][i%len(manifest['rules'])]in selected_rules])
        arrays={name:value[indices] for name,value in arrays.items()}
    if args.context_counts is not None:
        counts=args.context_counts
        if counts!=sorted(set(counts))or not counts or counts[0]<0 or counts[-1]>arrays['context_action'].shape[1]:raise ValueError('invalid evaluation context counts')
        training=dict(training,context_counts=counts)
    if args.representation_audit and spec.get('benchmark')!='mechanism_grid':raise ValueError('representation audit is registered for MG only')
    if args.public_prediction_audit and (spec.get('benchmark')!='dm_control' or args.representation_audit
            or args.cache_frozen_public_encodings or args.training_auxiliary is not None):
        raise ValueError('public prediction audit requires native RGB-only evaluation without auxiliary/cache modes')
    auxiliary=None;auxiliary_path=None
    needs_auxiliary=bool(training.get('keydoor_auxiliary')or training.get('mechanism_grid_position_auxiliary'))
    if args.training_auxiliary is not None and(args.objective_scope!='registered'or args.representation_audit):
        raise ValueError('saved auxiliary is used only for the registered complete objective')
    if not(args.representation_audit or args.public_prediction_audit) and args.objective_scope=='registered'and needs_auxiliary:
        info=wm.get('training_auxiliary');auxiliary_path=args.training_auxiliary
        if auxiliary_path is None and info:
            filename=Path(info['filename'])
            if filename.name!=str(filename):raise ValueError('saved auxiliary filename escaped WM directory')
            auxiliary_path=args.world_model.parent/filename
        if auxiliary_path is not None:
            # The saved-decoder loader is needed only by auxiliary-inclusive
            # objective recovery. Public native diagnostics and historical
            # explicit base-only evaluations do not depend on that extension.
            from world_model_icl.checkpoint import load_training_auxiliary
            auxiliary=build_training_auxiliary(model,training,experiment_data_spec(config,source),device)
            auxiliary=load_training_auxiliary(auxiliary_path,args.world_model,wm,training,auxiliary)
    cache_stats=None
    if args.cache_frozen_public_encodings:
        if (spec.get('benchmark')not in {'continuous_2d','dm_control'} and probe_proof is None)or args.representation_audit:
            raise ValueError('public encoding memoization is scoped to frozen continuous objective evaluation')
        model.eval().requires_grad_(False)
    with frozen_public_encoding_cache(model,arrays)if args.cache_frozen_public_encodings else nullcontext()as cache_stats:
        measured=(audit_public_prediction(model,arrays,device,context_counts=training['context_counts'],rules=selected_rules)
              if args.public_prediction_audit else audit_representation(model,arrays,device,seed=args.seed,batches_per_k=args.batches_per_k,context_counts=args.context_counts)
              if args.representation_audit else evaluate(model,arrays,training,device,seed=args.seed,batches_per_k=args.batches_per_k,objective_scope=args.objective_scope,auxiliary=auxiliary,
                    query_segments=int(spec.get('query_random_start_segments',1)or 1),paired_sigreg_across_k=args.paired_sigreg_across_k,
                    consumed_replay=consumed_replay))
    if probe_proof is not None:
        if frozen_versions!=tuple(p._version for p in model.parameters()):
            raise ValueError('training-set measurement changed frozen WM parameters')
        probe_proof['parameter_versions_unchanged']=True
    atomic_json(args.output,dict(schema='frozen-WM-objective-loss-v1',
        classification=('retrospective eval-mode loss on consumed training queries;not original online training loss or unseen-split evidence'if probe_proof is not None else
            'retrospective exhaustive public-RGB prediction audit;no weight updates'if args.public_prediction_audit else
            'retrospective representation audit;no weight updates'if args.representation_audit else
            'fixed-seed Monte Carlo estimate on existing public evaluation arrays;not exhaustive query coverage;no weight updates'),
        evaluation_split=args.evaluation_split,objective=training['loss'],
        measured_objective=('one-step public-RGB latent prediction and identity baseline;not complete training loss'if args.public_prediction_audit else
            'representation statistics'if args.representation_audit else
            training['loss']if auxiliary is not None or int(training.get('rollout_horizon',1))>1 else 'next-latent MSE + '+str(training['sigreg_weight'])+' SIGReg'),
        objective_scope=args.objective_scope,auxiliary_CE_included=auxiliary is not None,
        auxiliary_CE_status=('matching saved training decoder measured'if auxiliary is not None else
            'original auxiliary excluded in explicit base scope or unavailable'if needs_auxiliary else'not part of registered objective'),
        training_auxiliary_sha256=None if auxiliary_path is None else file_sha256(auxiliary_path),
        seed=args.seed,batches_per_K=args.batches_per_k,batch_size=training['batch_size'],
        task_groups_per_batch=training['task_groups_per_batch'],
        evaluation_rules=selected_rules,evaluation_environments=len(arrays['query_action']),
        rollout_horizon=int(training.get('rollout_horizon',1)),
        paired_sigreg_across_k=args.paired_sigreg_across_k,
        frozen_public_encoding_cache=cache_stats,
        context_counts=training['context_counts'],sigreg_weight=training['sigreg_weight'],
        measured=measured,world_model_sha256=file_sha256(args.world_model),
        evaluation_data_sha256=file_sha256(args.evaluation_data),
        config_sha256=file_sha256(args.config),evaluator_sha256=file_sha256(Path(__file__)),
        command=shlex.join(sys.argv),execution=execution_metadata(device,model),
        state_codebook_or_oracle_used=False,test_weight_updates=False,
        all_complete_context_records_enter_ordinary_attention=True,
        **({'training_probe':probe_proof}if probe_proof is not None else{})))
    print(json.dumps(measured),flush=True)


if __name__=='__main__':main()
