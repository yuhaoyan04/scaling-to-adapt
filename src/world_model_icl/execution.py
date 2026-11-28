"""Shared execution helpers retained for the released evaluators.

Function bodies are unchanged relocations;obsolete study dispatchers are excluded.
"""
from __future__ import annotations


import argparse,fcntl,hashlib,json,os,subprocess,sys,time


from contextlib import ExitStack


from pathlib import Path


from world_model_icl.paths import project_root,ensure_writable_output


from world_model_icl.data import file_sha256


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def merge_navigation_shards(parts,offset,count):
    """Validate exact contiguous coverage and aggregate original-order rows."""
    from world_model_icl.metrics import navigation_summaries
    if not parts:raise ValueError('no navigation shards')
    varying={'rows','summary','online_prediction_summary','command','elapsed_seconds',
             'environment_offset','environment_limit','execution','evaluation_parallelism'}
    baseline={k:v for k,v in parts[0].items() if k not in varying}
    modes=[r['input_context_records'] for r in parts[0]['summary']]
    rows=[];next_offset=offset
    for part in parts:
        if {k:v for k,v in part.items() if k not in varying}!=baseline:
            raise ValueError('navigation shard scientific identities differ')
        if part['environment_offset']!=next_offset:raise ValueError('navigation shards overlap or leave a gap')
        end=next_offset+part['environment_limit']
        expected=[(i,k) for i in range(next_offset,end) for k in modes]
        actual=[(r['environment_index'],r['input_context_records']) for r in part['rows']]
        if actual!=expected:raise ValueError('navigation shard row coverage differs')
        rows.extend(part['rows']);next_offset=end
    if next_offset!=offset+count:raise ValueError('navigation shard coverage is incomplete')
    result=dict(parts[0]);result['rows']=rows;result['environment_offset']=offset;result['environment_limit']=count
    online_modes={k for k in modes if isinstance(k,str)}
    result['summary'],result['online_prediction_summary']=navigation_summaries(rows,modes,online_modes,bool(online_modes))
    result['execution']=dict(result['execution'])
    result['execution']['peak_host_rss_bytes']=sum(p['execution'].get('peak_host_rss_bytes',0) for p in parts)
    result['execution']['peak_host_rss_aggregation']='sum_worker_peaks_upper_bound'
    return result


def merge_prediction_shards(parts,offset,count):
    """Keep exact environment/K order before the canonical metric reduction."""
    from world_model_icl.metrics import prediction_summaries
    if not parts:raise ValueError('no prediction shards')
    varying={'rows','summary','command','elapsed_seconds','environment_offset','environment_limit',
             'execution','evaluation_parallelism','native_query_replay_cache'}
    baseline={k:v for k,v in parts[0].items() if k not in varying}
    modes=[row['input_context_records'] for row in parts[0]['summary']]
    rows=[];cache=[];next_offset=offset
    for part in parts:
        if {k:v for k,v in part.items() if k not in varying}!=baseline:
            raise ValueError('prediction shard scientific identities differ')
        if part['environment_offset']!=next_offset:raise ValueError('prediction shard overlap or gap')
        end=next_offset+part['environment_limit']
        expected=[(i,k) for i in range(next_offset,end) for k in modes]
        if [(row['environment_index'],row['input_context_records']) for row in part['rows']]!=expected:
            raise ValueError('prediction shard row coverage differs')
        rows.extend(part['rows']);cache.extend(part.get('native_query_replay_cache',[]));next_offset=end
    if next_offset!=offset+count:raise ValueError('prediction shard coverage is incomplete')
    result=dict(parts[0]);result.update(rows=rows,environment_offset=offset,environment_limit=count)
    result['summary']=prediction_summaries(rows,modes,result['distance_head_sha256'] is not None,
        result['distance_error_reference']['head_supervision'])
    if 'native_query_replay_cache' in result:result['native_query_replay_cache']=cache
    result['execution']=dict(result['execution'])
    result['execution']['peak_host_rss_bytes']=sum(p['execution'].get('peak_host_rss_bytes',0) for p in parts)
    result['execution']['peak_host_rss_aggregation']='sum_worker_peaks_upper_bound'
    return result


def dispatch_evaluation_shards(args,argv,config,*,mode='navigation'):
    """Execution-only parallelism inside a leased GPU job; scientific CLI unchanged.

    Independent per-environment RNG seeds make contiguous shards equivalent to
    the original loop. Every worker runs that same CLI, explicitly in serial mode.
    """
    from world_model_icl.paths import default_config
    import shlex
    if mode not in ['navigation','prediction']:raise ValueError('unsupported evaluation kind')
    policy_path=default_config();registry=json.loads(policy_path.read_text())
    policy=registry.get('scaling_followup',{}).get('evaluation_execution',{})
    requested=args.environment_workers
    workers=(int(policy.get(mode+'_workers_per_gpu',1)) if requested is None and args.device.startswith('cuda') else int(requested if requested is not None else 1))
    if workers<1:raise ValueError('environment workers must be positive')
    args.evaluation_parallelism={'workers':1,'requested_workers':workers,'policy_sha256':file_sha256(policy_path),
        'policy':policy,'classification':'execution-only environment partition;no task or model changes'}
    # Named adaptation baselines may have process-global optimizer RNG state.
    if (workers==1 or args.adaptation_method or getattr(args,'training_prefix_diagnostic',False)
            or getattr(args,'rollout_starts',0)):return False
    manifest_path=args.evaluation_data.with_suffix(args.evaluation_data.suffix+'.manifest.json')
    manifest=json.loads(manifest_path.read_text());total=int(manifest['environment_count'])
    if args.environment_offset<0 or args.environment_offset>=total or args.environment_limit<0:raise ValueError('invalid environment slice')
    stop=min(total,args.environment_offset+args.environment_limit) if args.environment_limit else total
    count=stop-args.environment_offset
    if requested is None:workers=min(workers,max(1,count//int(policy.get('minimum_environments_per_worker',32))))
    workers=min(workers,count)
    if workers==1:return False
    directory=ensure_writable_output(args.output.with_name(args.output.name+'.parts'))
    directory.mkdir(parents=True,exist_ok=False)
    # Retain the runner's GPU lease in children even if this dispatcher exits.
    leases=[]
    for descriptor in Path('/proc/self/fd').iterdir():
        try:
            target=descriptor.resolve()
            if target.parent==project_root()/'data/locks' and target.name.startswith('cuda_'):leases.append(int(descriptor.name))
        except FileNotFoundError:pass
    def command_for(offset,size,output):
        command=list(argv[1:])
        for flag in ['--environment-workers','--environment-offset','--environment-limit','--output']:
            while flag in command:
                start=command.index(flag);del command[start:start+2]
        return [sys.executable,'-m','world_model_icl.cli.evaluate_'+mode,*command,
                '--environment-workers','1','--environment-offset',str(offset),'--environment-limit',str(size),'--output',str(output)]
    running=[];records=[];started=time.monotonic();offset=args.environment_offset
    try:
        for index in range(workers):
            size=count//workers+int(index<count%workers);output=directory/f'shard_{index}.json';log=directory/f'shard_{index}.log'
            command=command_for(offset,size,output);handle=log.open('w')
            process=subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT,pass_fds=tuple(leases))
            running.append((process,handle,log));records.append({'offset':offset,'count':size,'output':str(output),'log':str(log),'command':command,'pid':process.pid});offset+=size
        atomic_json(directory/'dispatch.json',{'policy':args.evaluation_parallelism,'parent_command':list(argv),'shards':records})
        last=0
        while any(process.poll() is None for process,_,_ in running):
            if any(process.poll() not in (None,0) for process,_,_ in running):raise RuntimeError(mode+' shard failed;all shards and logs retained')
            if time.monotonic()-last>30:
                import re
                complete=0
                for _,_,log in running:
                    text=log.read_text()
                    if mode=='prediction':complete+=len(re.findall(r'"prediction_environment_completed":',text))
                    else:
                        progress=re.findall(r'"completed": (\d+), "total": (\d+)',text)
                        if progress:complete+=int(progress[-1][0])
                print(json.dumps({'completed':complete,'total':count,'environment_workers':workers}),flush=True);last=time.monotonic()
            time.sleep(.5)
        if any(process.returncode for process,_,_ in running):raise RuntimeError(mode+' shard failed;outputs retained')
        parts=[json.loads(Path(r['output']).read_text()) for r in records]
        merge=merge_navigation_shards if mode=='navigation' else merge_prediction_shards
        result=merge(parts,args.environment_offset,count)
        for record in records:record['sha256']=file_sha256(Path(record['output']))
        result['command']=shlex.join(argv);result['elapsed_seconds']=time.monotonic()-started
        result['evaluation_parallelism']={**args.evaluation_parallelism,'workers':workers,'shards':records,
            'dispatcher_sha256':file_sha256(Path(__file__))}
        atomic_json(args.output,result);print(json.dumps(result['summary']),flush=True)
        return True
    finally:
        for process,handle,_ in running:
            if process.poll() is None:process.terminate()
        for process,handle,_ in running:
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            handle.close()


dispatch_navigation_shards=dispatch_evaluation_shards
