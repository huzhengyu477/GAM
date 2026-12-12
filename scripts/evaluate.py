#!/usr/bin/env python3
"""Evaluate one checkpoint on the evaluation sets, on 1, 2, 4 or 8 GPUs, and score it.

The manifest of the evaluation sets (default name ``eval``) is built by scripts/prepare_data.py on
first use; rerun scripts/prepare_data.py --name eval after adding videos.  Runs
gam/evaluate_online.py, then scripts/score.py (the fixed nms_score02 report) and
scripts/score_paper.py (the paper protocol: linear_weight_loo and nms_score02).

    python scripts/evaluate.py --name epoch3 --checkpoint checkpoints/checkpoint_epoch3.pt
    python scripts/evaluate.py --name quick --checkpoint ... --datasets omtg_bench st_evidence_gen

Output: <output_root>/<name>/results/
    <dataset>/frame_predictions.jsonl   32 predicted intervals with scores per query
    report_metrics.{json,csv}           scripts/score.py
    paper_protocol_metrics.{json,csv}   scripts/score_paper.py (the numbers of the paper tables)
"""
from pathlib import Path
import argparse
import json
import re
import sys

import yaml

from _common import (CODE, CONFIGS, EVAL_SCOPES, REPO, check_scope, child_env, decode_threads, load_paths, localize_mapping,
                     ensure_manifest, manifest_dir, memory_sample, run_child, scope_files, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--paths', default=str(CONFIGS / 'paths.yaml'))
    parser.add_argument('--config', default=str(CONFIGS / 'model.yaml'))
    parser.add_argument('--manifest', default='eval', help='manifest name (scripts/prepare_data.py --name)')
    parser.add_argument('--name', required=True, help='result folder name under output_root')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--gpus', type=int, help='1, 2, 4 or 8 (default: all visible)')
    parser.add_argument('--datasets', nargs='+', help='default: every evaluation set of the manifest')
    parser.add_argument('--smoke-limit', type=int, help='only the first N queries per dataset; no scoring')
    parser.add_argument('--eval-token-budget', type=int, default=640000,
                        help='B*(visual+text) tokens per forward pass; 640,000 peaks at about 41 GiB per GPU')
    parser.add_argument('--cuda-memory-fraction', type=float, default=.95)
    parser.add_argument('--host-guard-gib', type=float, default=1300)
    parser.add_argument('--decode-threads', type=int)
    parser.add_argument('--prefetch-gib', type=float, default=32.0,
                        help='host RAM per GPU process for decoded frames waiting for the GPU')
    parser.add_argument('--prefetch-batches', type=int, default=4)
    parser.add_argument('--vision-chunk-frames', type=int, default=64)
    parser.add_argument('--attention', default='sdpa', choices=['sdpa', 'auto', 'fa3', 'fa2'])
    parser.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='passed through to gam/evaluate_online.py')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.name) or args.name in ('.', '..', 'manifests'):
        parser.error('Use a simple result name without path separators')
    checkpoint = Path(args.checkpoint).resolve()
    assert checkpoint.is_file(), checkpoint
    paths = load_paths(args.paths)
    manifests = manifest_dir(paths, args.manifest)
    if args.datasets or not any(manifests.glob('*.objects.jsonl')):
        ensure_manifest(args.paths, paths, args.manifest, args.datasets or EVAL_SCOPES)
    folder = Path(paths['output_root']) / args.name
    available = sorted(p.name[:-len('.objects.jsonl')] for p in manifests.glob('*.objects.jsonl')
                       if p.name != 'train.objects.jsonl')
    names = args.datasets or available
    eval_settings = yaml.safe_load((CONFIGS / 'evaluation.yaml').read_text())
    assert names and set(names) <= set(available), \
        f'Not in manifest {args.manifest}: {sorted(set(names) - set(available))} (run scripts/prepare_data.py)'
    assert set(names) <= set(eval_settings['datasets']), f'Evaluation sets must be declared in configs/evaluation.yaml: {names}'
    specs, checked = {}, {}
    for name in names:
        annotations, mapping, objects = scope_files(paths, manifests, name)
        specs[name] = {'annotations': annotations, 'mapping': mapping, 'online_objects': objects}
        checked[name] = check_scope(annotations, mapping, objects, True)

    import torch
    gpus = args.gpus or torch.cuda.device_count()
    assert gpus in (1, 2, 4, 8), f'Use 1, 2, 4 or 8 GPUs (visible: {torch.cuda.device_count()})'
    assert torch.cuda.device_count() >= gpus, 'Fewer visible GPUs than requested'
    model_config = json.loads((Path(paths['pretrained_model']) / 'config.json').read_text())
    assert model_config['text_config']['hidden_size'] == 1024, 'This code targets Qwen3.5-0.8B'
    for sub in ['config', 'reports', 'results', 'logs']:
        (folder / sub).mkdir(parents=True, exist_ok=True)
    # vtg.config validates a feature-cache root; videos are decoded online and no cache is ever read.
    stub = folder / 'config/online_stub_cache'
    (stub / '_manifests').mkdir(parents=True, exist_ok=True)
    manifest = {name: dict(spec, mapping=localize_mapping(spec['annotations'], spec['mapping'],
                                                          folder / 'config/mappings' / name, checked[name]))
                for name, spec in specs.items()}
    first = next(iter(manifest.values()))
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg['model']['pretrained_path'] = paths['pretrained_model']
    cfg['data']['dataset_root'] = paths['data_root']
    cfg['data']['train_annotations'] = first['annotations']  # never read by the evaluator
    cfg['data']['spatial_cache_root'] = str(stub)
    cfg['data']['spatial_cache_mapping_train'] = first['mapping']
    cfg['data']['val_annotations'] = first['annotations']
    cfg['data']['spatial_cache_mapping_val'] = first['mapping']
    cfg['training']['output_dir'] = str(folder / 'runs')
    cfg['experiment_name'] = args.name
    config = folder / 'config/eval.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    write(folder / 'config/evaluation_manifest.json', manifest)
    write(folder / 'config/launch_eval.json', {'checkpoint': str(checkpoint), 'gpus': gpus, 'manifest': args.manifest,
                                               'eval_token_budget': args.eval_token_budget, 'argv': sys.argv})
    from vtg.config import load_config
    load_config(config)
    write(folder / 'reports/data_checked.json', checked)
    guard = min(args.host_guard_gib, memory_sample()['limit_gib'] * .95)
    env = child_env()
    output = folder / ('results_smoke' if args.smoke_limit else 'results')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc_per_node={gpus}',
               str(CODE / 'evaluate_online.py'), '--config', str(config), '--cuda-memory-fraction', str(args.cuda_memory_fraction),
               '--decode-threads', str(decode_threads(args.decode_threads, gpus)),
               '--vision-chunk-frames', str(args.vision_chunk_frames),
               '--attention', args.attention, '--checkpoint', str(checkpoint), '--output', str(output),
               '--data-manifest', str(folder / 'config/evaluation_manifest.json'), '--microbatch', '16',
               '--token-budget', str(args.eval_token_budget), '--datasets', *names,
               '--prefetch-gib', str(args.prefetch_gib), '--prefetch-batches', str(args.prefetch_batches)]
    command += args.extra
    if args.smoke_limit:
        command += ['--smoke-limit', str(args.smoke_limit)]
    run_child(command, folder, 'eval_smoke' if args.smoke_limit else 'eval', env, guard)
    if not args.smoke_limit:
        run_child([sys.executable, str(REPO / 'scripts/score.py'), '--input', str(output), '--datasets', *names],
                  folder, 'score', env, guard)
        run_child([sys.executable, str(REPO / 'scripts/score_paper.py'), '--run', str(folder)], folder, 'score_paper', env, guard)
        print((folder / 'logs/score_paper.log').read_text().rstrip().rsplit('\n\n', 1)[-1])
    write(folder / 'status.json', {'stage': 'complete', 'mode': 'eval', 'checkpoint': str(checkpoint)})
    print(f'Finished: {folder}', flush=True)


if __name__ == '__main__':
    main()
