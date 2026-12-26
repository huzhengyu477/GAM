#!/usr/bin/env python3
"""Single-node training launcher (1, 2, 4 or 8 GPUs).  Videos are decoded during training and encoded
by the frozen vision tower; no feature cache is used.

  check       read-only: annotations, sample index, manifest, local videos present
  train       training (the same command resumes with --auto-resume; --smoke-steps N for a short isolated run)
  eval        evaluate the saved epoch checkpoints on the evaluation sets of the manifest
  train-eval  both

    python scripts/train.py check --name any
    python scripts/train.py train --name gam_0p8b --gpus 8 --auto-resume

The manifest (default name ``train``) is built by scripts/prepare_data.py on first use: it checks every
video of the data folder and writes the local decode plans to <output_root>/manifests/<manifest>/.
Rerun scripts/prepare_data.py after adding videos.

The update is always four logical batches of 16 queries (64 queries); fewer GPUs run the same
update with more steps per GPU.  Outputs go to <output_root>/<name>/: runs/checkpoint_epoch{N}.pt,
runs/checkpoint_recovery.pt (rolling), runs/train_log.jsonl, runs/status.json, logs/training.log.
"""
from pathlib import Path
import argparse
import json
import os
import re
import socket
import sys
import time

import yaml

from _common import (CODE, CONFIGS, EVAL_SCOPES, REPO, check_scope, child_env, decode_threads, load_paths, localize_mapping,
                     ensure_manifest, manifest_dir, memory_sample, run_child, scope_files, write)

# Tokens (B * (visual + text)) per forward/backward pass by GPU memory in GiB.  The released run used
# 384,000 on 80 GiB H100 cards (peak 65 GiB).  Confirm with `train --smoke-steps N --smoke-order longest`
# on the target card before a full run.
DEFAULT_TOKEN_BUDGET = {80: 384000, 48: 216000, 40: 176000}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['check', 'train', 'eval', 'train-eval'])
    parser.add_argument('--paths', default=str(CONFIGS / 'paths.yaml'))
    parser.add_argument('--config', default=str(CONFIGS / 'model.yaml'))
    parser.add_argument('--manifest', default='train', help='manifest name; built on first use (scripts/prepare_data.py --name)')
    parser.add_argument('--name', required=True, help='experiment folder name under output_root')
    parser.add_argument('--gpus', type=int, help='1, 2, 4 or 8 (default: all visible)')
    parser.add_argument('--datasets', nargs='+', help='evaluation sets (default: every set of the manifest except train)')
    parser.add_argument('--eval-epochs', type=int, nargs='+')
    parser.add_argument('--eval-checkpoint', help='evaluate this checkpoint file instead of the epoch checkpoints')
    parser.add_argument('--eval-smoke-limit', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--k', type=int, help='number of spatial pooling queries (default: 16, configs/model.yaml)')
    parser.add_argument('--token-budget', type=int, help='B*(visual+text) tokens per forward/backward pass (default by GPU memory)')
    parser.add_argument('--eval-token-budget', type=int, default=640000)
    parser.add_argument('--cuda-memory-fraction', type=float, default=.95)
    parser.add_argument('--host-guard-gib', type=float, default=1300)
    parser.add_argument('--resume', help='exact recovery checkpoint within the same output run')
    parser.add_argument('--auto-resume', action='store_true', help='continue this run if it already has a checkpoint (preemptible jobs)')
    parser.add_argument('--smoke-steps', type=int)
    parser.add_argument('--smoke-order', choices=['normal', 'longest', 'activation'], default='normal')
    parser.add_argument('--decode-threads', type=int)
    parser.add_argument('--prefetch-gib', type=float, default=16.0)
    parser.add_argument('--vision-chunk-frames', type=int, default=64)
    parser.add_argument('--log-every', type=int)
    parser.add_argument('--checkpoint-seconds', type=float,
                        help='interval of the rolling recovery checkpoint in seconds (configs/model.yaml: 1800); a shorter one '
                             'limits the work lost by a job that can be preempted at any time. Fixed when a run starts.')
    parser.add_argument('--attention', choices=['sdpa', 'auto', 'fa3', 'fa2'],
                        help='training defaults to auto (H100: FA3, A100: FA2, fallback: SDPA). Evaluation defaults '
                             'to SDPA. An explicit choice applies to both stages.')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.name) or args.name in ('.', '..', 'manifests'):
        parser.error('Use a simple experiment name without path separators')
    if args.smoke_steps is not None and (args.smoke_steps <= 0 or args.mode not in ('train', 'train-eval')):
        parser.error('--smoke-steps is positive and only valid with train')
    if args.smoke_order != 'normal' and not args.smoke_steps:
        parser.error('Stress ordering is only allowed in isolated smoke runs')
    paths = load_paths(args.paths)
    manifests = ensure_manifest(args.paths, paths, args.manifest, ['train'])
    if args.mode in ('eval', 'train-eval') and (args.datasets or not any(
            p.name != 'train.objects.jsonl' for p in manifests.glob('*.objects.jsonl'))):
        ensure_manifest(args.paths, paths, args.manifest, args.datasets or EVAL_SCOPES)
    folder = Path(paths['output_root']) / args.name
    train_ann, train_map, train_objects = scope_files(paths, manifests, 'train')
    available = sorted(p.name[:-len('.objects.jsonl')] for p in manifests.glob('*.objects.jsonl') if p.name != 'train.objects.jsonl')
    names = args.datasets or available
    eval_settings = yaml.safe_load((CONFIGS / 'evaluation.yaml').read_text())
    if args.mode in ('eval', 'train-eval') and not args.eval_smoke_limit:
        assert names, f'No evaluation set in manifest {args.manifest}; run scripts/prepare_data.py for the evaluation sets'
        assert set(names) <= set(eval_settings['datasets']), f'Evaluation sets must be declared in configs/evaluation.yaml: {names}'
    specs = {}
    if args.mode != 'train':
        for name in names:
            annotations, mapping, objects = scope_files(paths, manifests, name)
            specs[name] = {'annotations': annotations, 'mapping': mapping, 'online_objects': objects}
    checked = {'train': check_scope(train_ann, train_map, train_objects, args.mode == 'check')}
    for name, spec in specs.items():
        checked[name] = check_scope(spec['annotations'], spec['mapping'], spec['online_objects'], args.mode == 'check')
    if args.mode == 'check':
        print(json.dumps({'passed': True, 'data': checked, 'note': 'Read-only check; no model loaded, no GPU used.'}, indent=2))
        return

    import torch
    gpus = args.gpus or torch.cuda.device_count()
    assert gpus in (1, 2, 4, 8), f'Use 1, 2, 4 or 8 GPUs (visible: {torch.cuda.device_count()})'
    assert torch.cuda.device_count() >= gpus, 'Fewer visible GPUs than requested'
    gpu_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    owner_id = None
    if args.mode in ('train', 'train-eval') and args.auto_resume:
        # One job per run folder; a job with more GPUs takes the run over cleanly (gam/run_ownership.py).
        from run_ownership import claim
        owner_id = os.environ.get('GAM_JOB_ID') or f'{socket.gethostname()}-{os.getpid()}'
        if claim(folder / 'runs', owner_id, gpus, log=lambda m: print(f'[ownership] {m}', flush=True)) == 'yield':
            print(f'Nothing to do for this job: {folder} is being trained by a job with at least {gpus} GPUs.', flush=True)
            return
    resuming = bool(args.resume)
    if args.auto_resume and not args.resume and (folder / 'runs/checkpoint_last.pt').exists():
        args.resume = str((folder / 'runs/checkpoint_last.pt').resolve())
        resuming = True
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.mode == 'eval' or resuming:
        cfg = yaml.safe_load((folder / 'config/train.yaml').read_text())
    if args.epochs is not None:
        cfg['training']['epochs'] = args.epochs
    if args.k is not None:
        cfg['model']['spatial_pooler_num_queries'] = args.k
    if args.checkpoint_seconds is not None and not resuming:
        assert args.checkpoint_seconds >= 60, 'checkpoint interval below one minute'
        cfg['training']['checkpoint_max_seconds'] = float(args.checkpoint_seconds)
    token_budget = args.token_budget
    if token_budget is None:
        token_budget = next((v for g, v in sorted(DEFAULT_TOKEN_BUDGET.items(), reverse=True) if gpu_gib >= g * .93), None)
        assert token_budget, f'No default token budget for a {gpu_gib:.0f} GiB GPU; pass --token-budget'
    if resuming and (folder / 'config/launch.json').exists():
        recorded = json.loads((folder / 'config/launch.json').read_text())['token_budget']
        assert args.token_budget in (None, recorded), 'A resumed run keeps its token budget'
        token_budget = recorded
    assert cfg['training']['batch_size'] == 16 and cfg['training']['gradient_accumulation_steps'] == 1, \
        'The recipe is four logical batches of 16 (64 queries per update)'
    assert cfg['training']['epochs'] >= 1 and int(cfg['training']['epochs']) == cfg['training']['epochs']
    model_config = json.loads((Path(paths['pretrained_model']) / 'config.json').read_text())
    assert model_config['text_config']['hidden_size'] == 1024, 'This code targets Qwen3.5-0.8B'
    if args.smoke_steps:
        assert args.smoke_steps < ((checked['train']['records'] + 63) // 64) * int(cfg['training']['epochs']), \
            'Smoke steps must stop before the full training plan completes'
    if args.mode != 'eval' and not resuming:
        folder.mkdir(parents=True, exist_ok=bool(args.auto_resume))
    for name in ['config', 'reports', 'runs', 'results', 'logs']:
        (folder / name).mkdir(exist_ok=True)
    # vtg.config validates a feature-cache root; videos are decoded online and no cache is ever read.
    stub = folder / 'config/online_stub_cache'
    (stub / '_manifests').mkdir(parents=True, exist_ok=True)
    cfg['model']['pretrained_path'] = paths['pretrained_model']
    cfg['data']['dataset_root'] = paths['data_root']
    cfg['data']['train_annotations'] = train_ann
    cfg['data']['spatial_cache_root'] = str(stub)
    cfg['data']['spatial_cache_mapping_train'] = localize_mapping(train_ann, train_map, folder / 'config/mappings/train', checked['train'])
    manifest = {}
    for name, spec in specs.items():
        manifest[name] = dict(spec, mapping=localize_mapping(spec['annotations'], spec['mapping'],
                                                             folder / 'config/mappings' / name, checked[name]))
    first = next(iter(manifest.values()), {'annotations': train_ann, 'mapping': cfg['data']['spatial_cache_mapping_train']})
    cfg['data']['val_annotations'] = first['annotations']
    cfg['data']['spatial_cache_mapping_val'] = first['mapping']
    cfg['training']['max_batch_tokens'] = token_budget  # recorded in the config and the resume contract
    memory = memory_sample()
    guard = min(args.host_guard_gib, memory['limit_gib'] * .95)
    prefetch_gib = max(2., min(args.prefetch_gib, memory['limit_gib'] * .25 / gpus, (guard - memory['host_working_gib'] - 64) / gpus))
    threads = decode_threads(args.decode_threads, gpus)
    cfg['training']['output_dir'] = str(folder / 'runs')
    cfg['experiment_name'] = args.name
    config = folder / 'config' / ('eval.yaml' if args.mode == 'eval' else 'train.yaml')
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    write(folder / 'config/evaluation_manifest.json', manifest)
    if args.mode != 'eval':
        write(folder / 'config/launch.json', {'token_budget': token_budget, 'gpus': gpus, 'gpu_gib': gpu_gib, 'manifest': args.manifest,
                                              'decode_threads': threads, 'prefetch_gib': prefetch_gib, 'argv': sys.argv})
    from vtg.config import load_config
    load_config(config)
    write(folder / 'reports/data_checked.json', checked)
    env = child_env()
    launch = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc_per_node={gpus}']
    common = ['--config', str(config), '--cuda-memory-fraction', str(args.cuda_memory_fraction),
              '--decode-threads', str(threads), '--vision-chunk-frames', str(args.vision_chunk_frames)]
    eval_attention = args.attention or 'sdpa'
    if args.mode in ['train', 'train-eval']:
        from vtg.flash_backend import training_attention
        attention = training_attention(args.attention, range(gpus), download=True)
        if args.attention == 'auto':
            eval_attention = attention  # Reuse the job-wide choice, including an SDPA fallback.
        command = launch + [str(CODE / 'train_online.py'), *common, '--attention', attention,
                            '--online-objects', train_objects, '--microbatch', '16',
                            '--token-budget', str(token_budget), '--host-guard-gib', str(guard), '--group-by-object',
                            '--prefetch-gib', str(prefetch_gib)]
        if args.resume:
            command += ['--resume', str(Path(args.resume).resolve())]
        if owner_id:
            command += ['--owner-id', owner_id]
        if args.smoke_steps:
            command += ['--max-steps', str(args.smoke_steps)]
        if args.smoke_order == 'longest':
            command += ['--stress']
        if args.smoke_order == 'activation':
            command += ['--stress-activation']
        if args.log_every:
            command += ['--log-every', str(args.log_every)]
        run_child(command, folder, 'training', env, guard)
        state = json.loads((folder / 'runs/status.json').read_text())
        if state.get('status') == 'stopped_safely' and str(state.get('reason', '')).startswith('handed over'):
            write(folder / 'status.json', {'stage': 'handed_over', 'step': state.get('step'), 'reason': state['reason']})
            print(f"Run {state['reason']} after step {state.get('step')}; this job is done.", flush=True)
            return
        summary = json.loads((folder / 'runs/training_summary.json').read_text())
        assert summary['status'] == ('smoke_complete' if args.smoke_steps else 'complete'), summary
        if args.smoke_steps and args.mode == 'train':
            write(folder / 'status.json', {'stage': 'smoke_complete', 'steps': summary['step']})
            return
    if args.mode in ['eval', 'train-eval']:
        if args.eval_checkpoint or args.smoke_steps:
            checkpoint = (Path(args.eval_checkpoint).expanduser().resolve() if args.eval_checkpoint
                          else folder / 'runs/checkpoint_smoke.pt')
            jobs = [('custom', checkpoint)]
        else:
            jobs = [(f'epoch{e}', folder / f'runs/checkpoint_epoch{e}.pt')
                    for e in (args.eval_epochs or range(1, int(cfg['training']['epochs']) + 1))]
        for tag, checkpoint in jobs:
            assert checkpoint.is_file(), checkpoint
            output = folder / f'results/{tag}'
            command = launch + [str(CODE / 'evaluate_online.py'), *common, '--attention', eval_attention,
                                '--checkpoint', str(checkpoint), '--output', str(output),
                                '--data-manifest', str(folder / 'config/evaluation_manifest.json'), '--microbatch', '16',
                                '--token-budget', str(args.eval_token_budget), '--datasets', *names]
            if args.eval_smoke_limit:
                command += ['--smoke-limit', str(args.eval_smoke_limit)]
            run_child(command, folder, f'eval_{tag}', env, guard)
            if not args.eval_smoke_limit:
                run_child([sys.executable, str(REPO / 'scripts/score.py'), '--input', str(output), '--datasets', *names],
                          folder, f'score_{tag}', env, guard)
                run_child([sys.executable, str(REPO / 'scripts/score_paper.py'), '--run', str(folder), '--results', str(output)],
                          folder, f'score_paper_{tag}', env, guard)
    write(folder / 'status.json', {'stage': 'complete', 'mode': args.mode, 'completed_at': time.time()})
    print(f'Finished: {folder}', flush=True)


if __name__ == '__main__':
    main()
