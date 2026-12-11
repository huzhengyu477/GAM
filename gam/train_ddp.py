#!/usr/bin/env python3
"""Eight-GPU V9 training with four logical batches shared by rank pairs.

Each update contains four logical batches of up to 16 examples (global batch 64).
Long logical batches can be split physically without changing loss normalization.
All K settings use the same global sampler. Empty final ranks execute zero-weight work.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, json, logging, math, os, random, signal, time
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer
from train import EpochBatchSampler, BatchDispatchLoader, make_optimizer, make_scheduler
from multigpu_common import criterion_output, weighted_loss
from paired_batches import PairedLogicalCollator
from pooler_diagnostics import record_initial_state, record_gradients
from vtg.config import load_config
from vtg.loss import HungarianIntervalCriterion
from vtg.model import Qwen35MomentGrounder
from vtg.unpooled_cached import UnpooledSpatialCacheDataset, UnpooledSpatialCacheCollator
from vtg.utils import seed_everything, atomic_torch_save, _tensors_to_cpu
from vtg.membudget import CgroupMemory
from resume_contract import training_contract, validate_resume, state_digest
from epoch_tail_sync import wait_for_last_microbatch


def write_json(path, value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)); tmp.replace(path)


class RankBatches:
    def __init__(self, global_batches, rank, logical_size=16, rank_groups=None):
        self.global_batches=global_batches; self.rank=rank; self.logical_size=logical_size; self.rank_groups=rank_groups
    def __iter__(self):
        for batch_index,indices in enumerate(self.global_batches):
            local=(self.rank_groups[batch_index][self.rank] if self.rank_groups is not None else indices[self.rank*self.logical_size:(self.rank+1)*self.logical_size])
            yield local if local else [indices[0]]
    def __len__(self): return len(self.global_batches)


def slice_batch(batch, start, end):
    special={'spatial_video_tokens','spatial_video_steps','spatial_video_lengths','spatial_video_index','spatial_pad_steps','spatial_pad_tokens'}
    out={k:v[start:end] for k,v in batch.items() if k not in special}
    # Preserve logical-batch video padding and therefore Qwen query positions.
    # Shrinking T when physically splitting a batch would change RoPE positions.
    out['spatial_pad_steps']=int(batch.get('spatial_pad_steps',batch['spatial_video_steps'].max().item()))
    if 'spatial_pad_tokens' in batch:out['spatial_pad_tokens']=int(batch['spatial_pad_tokens'])
    old=batch['spatial_video_index'][start:end].tolist()
    slots=list(dict.fromkeys(old)); mapping={v:i for i,v in enumerate(slots)}
    out['spatial_video_index']=torch.tensor([mapping[v] for v in old],dtype=torch.long)
    out['spatial_video_tokens']=[batch['spatial_video_tokens'][s] for s in slots]
    for k in ('spatial_video_steps','spatial_video_lengths'): out[k]=batch[k][slots]
    return out


class TrainingObjective(torch.nn.Module):
    def __init__(self, model, criterion):
        super().__init__(); self.model=model; self.criterion=criterion
    def forward(self,batch,logical_samples,logical_positives,scale):
        loss=criterion_output(self.model,self.criterion,batch,next(self.model.parameters()).device)
        total=weighted_loss(loss,batch,logical_samples,logical_positives)*scale
        # Diagnostics use exactly the same positive/all-sample denominators as
        # the objective. Detaching makes logging unable to change gradients.
        positive=sum(int(t.numel()>0) for t in batch['targets'])
        factors=[positive/max(logical_positives,1)]*3+[len(batch['targets'])/max(logical_samples,1)]
        raw=[loss.start_loss,loss.end_loss,loss.membership_loss,loss.presence_loss]
        weighted=[loss.start_contrib,loss.end_contrib,loss.membership_contrib,loss.presence_contrib]
        values=torch.stack([v.detach().double()*f*scale for values in (raw,weighted) for v,f in zip(values,factors)])
        return total,values


def local_rng(device):
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(device)}


def restore_rng(state,device):
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state(state['cuda'],device)


def build_v9_updates(records,logical,world,epochs,seed):
    """Exactly group the original shuffled logical batches into accumulated updates.

    A partial logical batch may occur on ANY rank/update, so retain its boundary.
    """
    sampler=EpochBatchSampler(len(records),logical,True,False,seed,
        lengths=[float(r.get('video_duration',0.0)) for r in records],group_by_length=True)
    batches=[];groups=[];ends=[]
    for epoch in range(epochs):
        sampler.set_epoch(epoch);logical_batches=list(sampler)
        assert sorted(i for b in logical_batches for _,i in b)==list(range(len(records)))
        for start in range(0,len(logical_batches),world):
            packed=logical_batches[start:start+world]
            packed=packed+[[] for _ in range(world-len(packed))]
            groups.append(packed);batches.append([item for rank_batch in packed for item in rank_batch])
        ends.append(len(batches))
    return batches,groups,ends


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    p.add_argument('--microbatch',type=int,default=16)
    p.add_argument('--cuda-memory-fraction',type=float,default=.8)
    p.add_argument('--host-guard-gib',type=float,default=512)
    p.add_argument('--token-budget',type=int,default=32000,help='Maximum B*(T*K+text); physical batches only')
    p.add_argument('--max-sequence',type=int,default=600000)
    p.add_argument('--max-steps',type=int);p.add_argument('--resume');p.add_argument('--stress',action='store_true')
    p.add_argument('--v9-update-order',action='store_true')
    p.add_argument('--schedule-epochs',type=int)
    p.add_argument('--allow-training-plan-change',action='store_true')
    p.add_argument('--output');p.add_argument('--group-by-object',action='store_true');p.add_argument('--stress-activation',action='store_true');a=p.parse_args()
    if a.allow_training_plan_change:raise ValueError('Exp14 recovery cannot change the training plan')
    rank=int(os.environ.get('RANK','0')); world=int(os.environ.get('WORLD_SIZE','1')); local=int(os.environ.get('LOCAL_RANK','0'))
    if world!=8: raise ValueError('This experiment requires torchrun --nproc_per_node=8')
    reference_world=4
    pair_index=rank//2
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if not 0<a.cuda_memory_fraction<=1 or a.host_guard_gib<=0:raise ValueError('Invalid resource limit')
    torch.cuda.set_per_process_memory_fraction(a.cuda_memory_fraction,device);torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    dist.init_process_group('nccl',timeout=timedelta(minutes=30),device_id=device)
    # A partial update can leave some ranks with eight long microbatches and
    # others with only one dummy. Keep that compute wait off the NCCL stream.
    tail_control_group=dist.new_group(backend='gloo',timeout=timedelta(hours=2))
    c=load_config(a.config)
    if a.token_budget < 1 or a.microbatch < 1:
        raise ValueError('Physical microbatch and token budget must be positive')
    if c.training.max_batch_tokens is not None:
        a.token_budget=min(a.token_budget,c.training.max_batch_tokens)
    epochs=int(c.training.epochs)
    if epochs < 1 or epochs != c.training.epochs: raise ValueError('Diagnostic requires whole epochs')
    if c.training.gradient_accumulation_steps!=1 or c.data.num_workers!=0:
        raise ValueError('Use logical batch_size with automatic physical splitting, and num_workers=0')
    if c.training.initialize_from is not None:raise ValueError('Use --resume for V11 checkpoints; weights-only initialization is not enabled')
    logical=int(c.training.batch_size); global_batch=logical*reference_world
    if logical!=16:raise ValueError('Preserve four logical batches of 16; each pair processes one')
    if c.loss.assignment_strategy!='fixed_anchor_one_to_many' or not c.loss.anchor_force_match:
        raise ValueError('Loss reweighting requires the V9 forced fixed-anchor matching recipe')
    seed_everything(c.training.seed)
    out=Path(a.output or c.training.output_dir);out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO if rank==0 else logging.WARNING,format=f'%(asctime)s rank={rank} %(message)s',handlers=[logging.FileHandler(out/f'rank{rank}.log'),logging.StreamHandler()])
    if rank==0:
        write_json(out/'resolved_config.json',c.to_dict());write_json(out/'execution.json',vars(a)|{'world_size':world,'global_batch_size':global_batch,'reference_world_size':reference_world,'samples_per_rank':8,'preserve_logical_padding':True,'seed':c.training.seed,'broadcast_mask':os.environ.get('VTG_BROADCAST_MASK','0'),'efficient_sdpa':os.environ.get('VTG_EFFICIENT_SDPA','0'),'evict_read_cache':os.environ.get('VTG_CACHE_EVICT_AFTER_READ','0')})
    tok=AutoTokenizer.from_pretrained(c.model.pretrained_path,local_files_only=True)
    dataset=UnpooledSpatialCacheDataset(c.data.train_annotations,c.data,c.model.pretrained_path,len(tok),c.model.num_slots,True)
    dataset._tokenizer=tok
    lengths=dataset.temporal_lengths()
    post=c.model.spatial_pooler_position=='post_backbone'
    visual_costs=[int(dataset._map_T[row])*int(dataset._map_S[row]) for row in dataset._rows] if post else [t*c.model.spatial_pooler_num_queries for t in lengths]
    # Real cache T is the authoritative cost, duration can be inconsistent with the cache.
    sampling_lengths=lengths
    if a.group_by_object:
        keys=[(lengths[i],bytes(dataset._map_object_id[int(row)])) for i,row in enumerate(dataset._rows)]
        codes={key:i for i,key in enumerate(sorted(set(keys)))}
        sampling_lengths=[codes[key] for key in keys]
        del keys,codes
    sampler=EpochBatchSampler(len(dataset),global_batch,True,False,c.training.seed,lengths=sampling_lengths,group_by_length=True)
    batches=[]; epoch_ends=[]; rank_groups=None
    for epoch_index in range(epochs):
        sampler.set_epoch(epoch_index)
        epoch_batches=list(sampler)
        if c.training.incomplete_batch_last:
            epoch_batches.sort(key=lambda batch:len(batch)<global_batch)
        assert sorted(i for batch in epoch_batches for _,i in batch)==list(range(len(dataset)))
        batches.extend(epoch_batches);epoch_ends.append(len(batches))
    if a.stress: batches=sorted(batches,key=lambda b:max(visual_costs[i] for _,i in b),reverse=True)
    if a.stress_activation:
        def activation_cost(batch):
            seq=max(visual_costs[i] for _,i in batch)+c.data.max_query_tokens+c.model.num_slots
            capacity=max(1,min(logical,a.microbatch,a.token_budget//seq))
            return (2**int(math.log2(capacity)))*seq
        batches=sorted(batches,key=activation_cost,reverse=True)
    if a.v9_update_order:
        if a.stress or a.stress_activation or a.group_by_object:
            raise ValueError('V9 update order is incompatible with cost/object sorting')
        batches,rank_groups,epoch_ends=build_v9_updates(dataset.records,logical,reference_world,epochs,c.training.seed)
    planned=len(batches); stop=min(planned,a.max_steps or planned)
    model=Qwen35MomentGrounder(c.model)
    if c.training.spatial_query_init_seed is not None:
        from screening_initialization import initialize_queries,initialization_fingerprint
        bank_hash=initialize_queries(model,c.training.spatial_query_init_seed)
        if rank==0:write_json(out/'initialization.json',initialization_fingerprint(model,bank_hash))
    if rank==0:record_initial_state(model,out)
    model=model.to(device).train()
    schedule_epochs=a.schedule_epochs or epochs
    if schedule_epochs < epochs: raise ValueError('LR horizon must cover requested epochs')
    schedule_steps=(planned//epochs)*schedule_epochs
    order_sha=hashlib.sha256('\n'.join(str(dataset.records[i]['sample_id']) for b in batches for _,i in b).encode()).hexdigest()
    contract=training_contract(c.to_dict(),c.data.train_annotations,order_sha,world,schedule_steps)
    if rank==0:write_json(out/'training_contract.json',contract)
    opt=make_optimizer(model,c); scheduler=make_scheduler(opt,schedule_steps,c.training)
    first=0;elapsed_before=0.;previous_peaks=[0.]*world
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=False,mmap=True)
        validate_resume(ck,contract,a.resume,out)
        if ck['config']['model']!=c.to_dict()['model'] or ck['world_size']!=world: raise ValueError('Resume model/world-size mismatch')
        changed=(ck['sampler_stress']!=a.stress or ck.get('sampler_group_by_object',False)!=a.group_by_object or ck.get('sampler_stress_activation',False)!=a.stress_activation or ck.get('v9_update_order',False)!=a.v9_update_order or ck.get('schedule_steps',ck.get('step'))!=schedule_steps)
        if changed and not a.allow_training_plan_change: raise ValueError('Resume training plan mismatch; explicit switch required')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
        first=int(ck['step']);elapsed_before=float(ck.get('training_elapsed_seconds',0.));restore_rng(ck['rank_rng_states'][rank],device)
        previous_peaks=ck.get('gpu_peak_allocated_gib',[0.]*world)
        assert torch.equal(torch.get_rng_state(),ck['rank_rng_states'][rank]['cpu'])
        assert torch.equal(torch.cuda.get_rng_state(device),ck['rank_rng_states'][rank]['cuda'])
        if rank==0:
            restored={}
            for name,current in [('model',model.state_dict()),('optimizer',opt.state_dict()),('scheduler',scheduler.state_dict())]:
                before=state_digest(ck[name]);after=state_digest(current)
                assert before==after,f'Restored {name} state differs'
                restored[name]=after
            write_json(out/f'recovery_verified_step{first}.json',{'status':'PASSED','step':first,'states_identical':restored,'contract_sha256':contract['sha256']})
        if a.allow_training_plan_change:
            # Keep model, optimizer moments and update index; align the next update
            # with the five-epoch curve, rather than the previous exhausted curve.
            rates=[base*fn(first) for base,fn in zip(scheduler.base_lrs,scheduler.lr_lambdas)]
            for group,rate in zip(opt.param_groups,rates):group['lr']=rate
            scheduler._last_lr=rates
            if rank==0:write_json(out/'continuation_plan.json',{'source':a.resume,'completed_source_epochs':ck['epoch'],
                'first_update_index':first,'old_scheduler_last_lr':ck['scheduler']['_last_lr'],
                'new_first_update_lr':rates,'schedule_steps':schedule_steps,'v9_update_order':a.v9_update_order,
                'note':'Deliberate continuation after 2 completed epochs; not a from-scratch causal ablation.'})
        del ck
    objective=TrainingObjective(model,HungarianIntervalCriterion(c.loss).to(device))
    ddp=DDP(objective,device_ids=[local],output_device=local,broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True,bucket_cap_mb=32)
    collator=UnpooledSpatialCacheCollator(tok.pad_token_id,c.model.num_slots,c.data.spatial_cache_root,read_threads=c.data.spatial_cache_read_threads)
    collator=PairedLogicalCollator(collator,rank%2)
    loader=BatchDispatchLoader(dataset,collator,RankBatches(batches[first:stop],pair_index,logical,None if rank_groups is None else rank_groups[first:stop]),0,1,c.training.seed,
        max_inflight_bytes=int(c.data.spatial_cache_prefetch_gib*2**30),max_inflight_batches=c.data.spatial_cache_prefetch_batches)
    memory=CgroupMemory();base_events=memory.sample().get('events',{});interrupted=[False]
    for sig in (signal.SIGTERM,signal.SIGINT): signal.signal(sig,lambda *_:interrupted.__setitem__(0,True))
    start=time.monotonic();last_log=start;window_examples=0;window_loss=0;window_steps=0;observed_peak=list(previous_peaks)
    last_checkpoint=[start]
    # Save all ranks' RNG state, but write model and optimizer only once, atomically.
    def checkpoint(step,name):
        states=[None]*world if rank==0 else None
        dist.gather_object(local_rng(device),states,dst=0)
        if rank==0:
            data={'model':_tensors_to_cpu(model.state_dict()),'optimizer':_tensors_to_cpu(opt.state_dict()),'scheduler':scheduler.state_dict(),
                  'step':step,'epoch':sum(len(b) for b in batches[:step])/len(dataset),'config':c.to_dict(),'world_size':world,'reference_world_size':reference_world,
                  'rank_rng_states':states,'v9_update_order':a.v9_update_order,'schedule_steps':schedule_steps,'sampler_stress':a.stress,'sampler_stress_activation':a.stress_activation,'sampler_group_by_object':a.group_by_object,'examples_seen':sum(len(b) for b in batches[:step]),
                  'spatial_pooler_num_queries':c.model.spatial_pooler_num_queries,'spatial_pooler_config':model.spatial_pooler.config_dict()}
            data['training_contract']=contract
            data['training_elapsed_seconds']=elapsed_before+time.monotonic()-start
            data['gpu_peak_allocated_gib']=observed_peak
            path=out/name;atomic_torch_save(data,path)
            temp=out/'.checkpoint_last.tmp';temp.unlink(missing_ok=True);temp.symlink_to(path.name);temp.replace(out/'checkpoint_last.pt')
        dist.barrier()
        last_checkpoint[0]=time.monotonic()
    if rank==0:
        write_json(out/'data_audit.json',{'records':len(dataset),'planned_steps':planned,'sum_epoch_samples':sum(map(len,batches)),
             'sample_id_sha256':hashlib.sha256('\n'.join(str(dataset.records[i]['sample_id']) for b in batches for _,i in b).encode()).hexdigest(),
             'sampler':f'global{global_batch}; four logical{logical} groups, each shared by two ranks preserving padding/denominators; inactive ranks use zero-weight dummy',
             'group_by_object':a.group_by_object,'v9_update_order':a.v9_update_order,'resumed_from_step':first,'executed_examples':sum(map(len,batches[first:stop])),'executed_sample_id_sha256':hashlib.sha256('\n'.join(str(dataset.records[i]['sample_id']) for b in batches[first:stop] for _,i in b).encode()).hexdigest(),'T_max':max(lengths),'K':c.model.spatial_pooler_num_queries,'max_sequence_upper_bound':max(visual_costs)+c.data.max_query_tokens+c.model.num_slots,'pooling_position':c.model.spatial_pooler_position,'visual_tokens_max':max(visual_costs),'untruncated_visual_tokens_per_epoch':sum(visual_costs)})
    def verify_rank_weights(step):
        digest=hashlib.sha256()
        for name,parameter in model.named_parameters():
            if parameter.requires_grad:
                digest.update(name.encode())
                digest.update(parameter.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        hashes=[None]*world
        dist.all_gather_object(hashes,digest.hexdigest())
        if len(set(hashes))!=1:raise RuntimeError(f'Rank parameter divergence: {hashes}')
        if rank==0:
            with (out/'rank_sync_checks.jsonl').open('a') as f:
                f.write(json.dumps({'step':step,'sha256_by_rank':hashes,'all_identical':True})+'\n')
    verify_rank_weights(first)
    previous_end=time.monotonic()
    step=first
    try:
        for step,batch in enumerate(loader,first+1):
            tick=time.monotonic();data_wait=tick-previous_end;global_indices=batches[step-1]
            parent_n=(len(rank_groups[step-1][pair_index]) if rank_groups is not None else len(global_indices[pair_index*logical:(pair_index+1)*logical]))
            logical_n=batch.pop('_logical_samples')
            logical_positives=batch.pop('_logical_positives')
            local_n=batch.pop('_rank_examples')
            if not parent_n:local_n=0
            active=(sum(bool(g) for g in rank_groups[step-1]) if rank_groups is not None else math.ceil(len(global_indices)/logical))
            positives=logical_positives
            seq=(int(batch['spatial_pad_tokens']) if post else int(batch['spatial_pad_steps'])*c.model.spatial_pooler_num_queries)+batch['input_ids'].shape[1]
            if seq>a.max_sequence: raise RuntimeError(f'Sequence {seq} exceeds declared limit {a.max_sequence}')
            capacity=max(1,min(a.microbatch,a.token_budget//seq,logical))
            # Reuse a small set of FLA/Triton batch shapes; avoid recompiling for
            # dozens of lengths and give every full logical batch equal chunks.
            micro=2**int(math.log2(capacity)); n=len(batch['targets'])
            partial_update=len(global_indices)<global_batch
            def tail_event(stage,**fields):
                if partial_update:
                    with (out/f'epoch_tail_rank{rank}.jsonl').open('a') as handle:
                        handle.write(json.dumps({'step':step,'rank':rank,'stage':stage,
                            'unix_time':time.time(),'local_samples':local_n,'physical_samples':n,
                            'microbatch':micro,'sequence':seq,**fields})+'\n')
            tail_event('update_start')
            opt.zero_grad(set_to_none=True);loss_value=0.
            component_values=torch.zeros(8,device=device,dtype=torch.float64)
            for j in range(0,n,micro):
                chunk=slice_batch(batch,j,min(j+micro,n));last=j+micro>=n
                if partial_update and last:
                    tail_event('waiting_before_last_microbatch',microbatch_start=j)
                    wait_for_last_microbatch(tail_control_group,device)
                    tail_event('last_microbatch_ready',microbatch_start=j)
                with contextlib.nullcontext() if last else ddp.no_sync():
                    loss,components=ddp(chunk,logical_n,positives,(world/active) if local_n else 0.)
                    if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss at step {step}')
                    loss.backward();loss_value+=float(loss.detach())/world
                    component_values+=components/world
                tail_event('microbatch_complete',microbatch_start=j,synchronized=last)
                del chunk,loss,components
            if rank==0 and (step<=3 or step%c.training.log_every==0 or step==stop):
                record_gradients(model.spatial_pooler,out,step)
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),c.training.max_grad_norm)
            if not torch.isfinite(grad): raise RuntimeError(f'Nonfinite gradient at step {step}')
            opt.step();scheduler.step();opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            tail_event('optimizer_update_complete')
            update_seconds=time.monotonic()-tick
            sample=memory.sample();current=sample.get('current_bytes',0);inactive=sample.get('inactive_file_bytes',0);limit=memory.limit_bytes or 768*2**30
            working=current-inactive
            unsafe=working>min(a.host_guard_gib*2**30,limit*.95) or sample.get('events',{}).get('oom_kill',0)>base_events.get('oom_kill',0)
            save_due = rank==0 and bool(c.training.checkpoint_max_seconds) and time.monotonic()-last_checkpoint[0]>=c.training.checkpoint_max_seconds
            stats=torch.tensor([loss_value,float(interrupted[0] or unsafe),float(save_due)],device=device,dtype=torch.float64);dist.all_reduce(stats)
            dist.all_reduce(component_values)
            if not torch.isclose(component_values[4:].sum(),stats[0],rtol=1e-5,atol=1e-6):
                raise RuntimeError('Logged loss contributions do not reconstruct the training objective')
            peak=torch.tensor([torch.cuda.max_memory_allocated(device)/2**30,data_wait,update_seconds,float(micro),float(seq)],device=device)
            peaks=[torch.empty_like(peak) for _ in range(world)];dist.all_gather(peaks,peak)
            observed_peak=[max(x,float(p[0].item())) for x,p in zip(observed_peak,peaks)]
            window_examples+=len(global_indices);window_loss+=float(stats[0]);window_steps+=1
            if rank==0:
                now=time.monotonic()
                status={'status':'training','step':step,'planned_steps':planned,'epoch':sum(len(b) for b in batches[:step])/len(dataset),
                        'elapsed_seconds':elapsed_before+now-start,'loss':float(stats[0]),'grad_norm':float(grad),'gpu_peak_allocated_gib':observed_peak,
                        'cgroup_current_gib':current/2**30,'cgroup_working_gib':working/2**30,
                        'rank_timing_and_shape':[p.tolist() for p in peaks],'updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
                status['loss_components']={name:dict(zip(('start','end','membership','presence'),component_values[offset:offset+4].tolist())) for name,offset in [('raw',0),('weighted',4)]}
                write_json(out/'status.json',status)
                if step<=3 or step%c.training.log_every==0 or step==stop:
                    row=status|{'window_loss':window_loss/window_steps,'examples_per_second':window_examples/(now-last_log),
                                'seconds_per_step':(now-last_log)/window_steps,'rank0_microbatch':micro,'rank0_sequence':seq,
                                'lr':{g['group_name']:g['lr'] for g in opt.param_groups}}
                    with (out/'train_log.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    logging.info('step %d/%d epoch %.4f loss %.5f %.2f examples/s peaks %s',step,planned,status['epoch'],row['window_loss'],row['examples_per_second'],observed_peak)
                    window_examples=0;window_loss=0.;window_steps=0;last_log=now
            if step==first+1:verify_rank_weights(step)
            if step in epoch_ends:
                verify_rank_weights(step)
                epoch_number=epoch_ends.index(step)+1
                checkpoint(step,f'checkpoint_epoch{epoch_number}.pt')
                if rank==0:
                    write_json(out/f'epoch{epoch_number}_summary.json',status|{'status':'epoch_complete','epoch_number':epoch_number})
            elif (step==first+1 or (c.training.checkpoint_every and step%c.training.checkpoint_every==0)
                  or stats[2]>0 or stats[1]>0):
                checkpoint(step,'checkpoint_recovery.pt')
            if stats[1]>0:
                if rank==0:write_json(out/'status.json',status|{'status':'stopped_safely','reason':'signal or cgroup working memory guard'})
                return
            previous_end=time.monotonic()
        verify_rank_weights(step)
        if step<planned:checkpoint(step,'checkpoint_smoke.pt')
        # Epoch checkpoints are written once at their respective boundaries.
        if rank==0:
            write_json(out/'training_summary.json',{'status':'complete' if step==planned else 'smoke_complete','step':step,'planned_steps':planned,
                'epoch':sum(len(b) for b in batches[:step])/len(dataset),'examples_seen':sum(len(b) for b in batches[:step]),
                'elapsed_seconds':elapsed_before+time.monotonic()-start,'executed_examples':sum(map(len,batches[first:step])),'resumed_from_step':first,'gpu_peak_allocated_gib':observed_peak,'loader':loader.loader_stats(),
                'cgroup_final':memory.sample()})
            write_json(out/'status.json',{'status':'complete' if step==planned else 'smoke_complete','step':step,'planned_steps':planned})
    finally:
        if loader.prefetcher:loader.prefetcher.close()
        dist.destroy_process_group()

if __name__=='__main__':main()
