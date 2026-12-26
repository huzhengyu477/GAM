"""Helpers shared by the launchers in this folder: paths, data checks, child processes."""
from pathlib import Path
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

import yaml

REPO = Path(__file__).resolve().parents[1]
CODE = REPO / 'gam'
CONFIGS = REPO / 'configs'
for _folder in (CODE / 'sampling', CODE):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

EVAL_SCOPES = ['activitynet', 'qvhighlights', 'longvale', 'coin', 'procobject', 'omtg_bench', 'soccer',
               'st_evidence_gen', 'eg_vqa']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def load_paths(path):
    """configs/paths.yaml: ``pretrained_model``, ``data_root`` and ``output_root``.
    A relative entry is resolved against the folder of the yaml file."""
    path = Path(path).resolve()
    assert path.is_file(), f'{path} not found: copy configs/paths.example.yaml to configs/paths.yaml and edit it'
    values = yaml.safe_load(path.read_text())
    for key in ['pretrained_model', 'data_root', 'output_root']:
        assert values.get(key), f'{path}: {key} is not set'
        p = Path(os.path.expandvars(os.path.expanduser(str(values[key]))))
        values[key] = str(p if p.is_absolute() else (path.parent / p).resolve())
    return values


def manifest_dir(paths, name):
    return Path(paths['output_root']) / 'manifests' / name


def ensure_manifest(paths_file, paths, name, scopes):
    """Build the manifest of the scopes it does not have yet (scripts/prepare_data.py); returns its folder."""
    folder = manifest_dir(paths, name)
    missing = [scope for scope in scopes if not (folder / f'{scope}.objects.jsonl').is_file()]
    if missing:
        print(f'Manifest {name}: preparing {missing} (scripts/prepare_data.py)', flush=True)
        subprocess.run([sys.executable, str(REPO / 'scripts' / 'prepare_data.py'), '--paths', str(paths_file),
                        '--name', name, '--scopes', *missing], check=True)
    return folder


def scope_files(paths, folder, scope):
    """Annotation, mapping and decode plans of one scope: the manifest's subset if it wrote one."""
    data = Path(paths['data_root'])
    objects = folder / f'{scope}.objects.jsonl'
    assert objects.is_file(), f'No manifest for {scope}: run scripts/prepare_data.py ({objects})'
    subset = folder / f'{scope}.annotations.jsonl'
    if subset.is_file():
        return str(subset), str(folder / f'{scope}.mapping'), str(objects)
    return str(data / 'annotations' / f'{scope}.jsonl'), str(data / 'mappings' / scope), str(objects)


def check_scope(annotations, mapping, objects, stat_videos):
    import numpy as np
    ids = [str(json.loads(line)['sample_id']) for line in open(annotations) if line.strip()]
    assert ids and len(ids) == len(set(ids)), 'Empty annotations or duplicate sample_id'
    side = json.loads(Path(mapping + '.json').read_text())
    digest = sha(annotations)
    if side.get('annotation_sha256'):
        assert digest == side['annotation_sha256'], f'Annotation checksum differs from mapping: {annotations}'
    with np.load(mapping + '.npz', allow_pickle=False) as x:
        row = {s.decode(): i for i, s in enumerate(x['sample_id'].tolist())}
        assert all(s in row for s in ids), 'Annotations have unmapped sample_id'
        object_ids = x['object_id']  # NpzFile decompresses on every access: read once
        needed = {object_ids[row[s]].decode() for s in ids}
    plans = {}
    for line in open(objects):
        record = json.loads(line)
        if record['object_id'] in needed:
            plans[record['object_id']] = record
    assert set(plans) == needed, f'{len(needed - set(plans))} mapped objects have no decode plan'
    if stat_videos:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(32) as pool:
            exists = list(pool.map(lambda r: os.path.exists(r['path']), plans.values()))
        missing = [r['path'] for r, ok in zip(plans.values(), exists) if not ok]
        assert not missing, f'{len(missing)} local videos missing, e.g. {missing[:3]}'
    tokens = [r['T'] * (r['resized_height'] // 32) * (r['resized_width'] // 32) for r in plans.values()]
    return {'records': len(ids), 'annotation_sha256': digest, 'source_mapping': mapping, 'objects': len(plans),
            'videos_checked': bool(stat_videos), 'visual_tokens_max': max(tokens),
            'modes': {m: sum(r.get('mode') == m for r in plans.values()) for m in ('exact', 'replanned')}}


def localize_mapping(annotations, mapping, destination, check):
    """Give the run its own copy of the small mapping side file; the index itself is linked."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = Path(mapping)
    side = json.loads(Path(str(source) + '.json').read_text())
    side.update(annotation_path=str(Path(annotations).resolve()), annotation_sha256=check['annotation_sha256'],
                num_records=check['records'], relocated_from=str(source))
    link = Path(str(destination) + '.npz')
    target = Path(str(source) + '.npz').resolve()
    if link.is_symlink():
        if link.resolve() != target:
            link.unlink()
            link.symlink_to(target)
    else:
        link.symlink_to(target)
    Path(str(destination) + '.json').write_text(json.dumps(side, indent=2) + '\n')
    return str(destination)


def memory_sample():
    from vtg.membudget import CgroupMemory
    memory = CgroupMemory()
    sample = memory.sample()
    if sample.get('current_bytes') is not None:
        current = sample['current_bytes']
        working = current - (sample.get('inactive_file_bytes') or 0)
        limit = memory.limit_bytes
    else:
        info = {k: int(v.split()[0]) * 1024 for k, v in
                (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())}
        limit = info['MemTotal']
        working = current = limit - info['MemAvailable']
    if not limit:
        limit = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemTotal:'))
    return {'timestamp': time.time(), 'host_current_gib': current / 2**30, 'host_working_gib': working / 2**30,
            'limit_gib': limit / 2**30, 'events': sample.get('events', {}), 'cgroup_version': memory.version}


def child_env():
    from huggingface_hub.constants import HF_HUB_CACHE

    env = os.environ.copy()
    # run_child starts in REPO. Keep the launcher's cache and kernel paths when called elsewhere.
    env['HF_HUB_CACHE'] = str(Path(HF_HUB_CACHE).expanduser().resolve())
    for key in ('VTG_FA2_KERNEL_DIR', 'VTG_FA3_KERNEL_DIR'):
        if env.get(key):
            env[key] = str(Path(env[key]).expanduser().resolve())
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', VTG_BROADCAST_MASK='1', VTG_EFFICIENT_SDPA='1',
               MAX_JOBS='4', TORCHINDUCTOR_COMPILE_THREADS='2', NCCL_DEBUG='WARN', NUMPY_MADVISE_HUGEPAGE='0')
    return env


def decode_threads(requested, gpus):
    from extractlib.common import cpu_capacity
    return requested or int(max(2, min(16, (cpu_capacity() - 2 * gpus) // gpus)))


def run_child(command, folder, stage, env, guard):
    """Run one stage in its own process group; log to <folder>/logs/<stage>.log; stop it if the host
    memory guard is reached or this launcher is interrupted."""
    log = folder / 'logs' / f'{stage}.log'
    log.parent.mkdir(exist_ok=True)
    print(f'{stage}: ' + ' '.join(map(str, command)), flush=True)
    child = None

    def stop():
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()

    def interrupted(sig, frame):
        stop()
        write(folder / 'status.json', {'stage': 'stopped', 'signal': sig})
        raise SystemExit(128 + sig)

    old = {sig: signal.signal(sig, interrupted) for sig in [signal.SIGTERM, signal.SIGINT]}
    before = memory_sample()['events']
    started = time.time()
    try:
        with log.open('a') as stream:
            child = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        write(folder / 'status.json', {'stage': stage, 'pid': child.pid, 'started_at': started, 'command': command})
        with (folder / 'logs' / f'{stage}_resources.jsonl').open('a') as samples:
            while child.poll() is None:
                row = memory_sample()
                try:
                    output = subprocess.check_output(
                        ['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu,power.draw',
                         '--format=csv,noheader,nounits'], text=True, timeout=5)
                    row['gpus'] = [line.strip() for line in output.splitlines()]
                except (OSError, subprocess.SubprocessError):
                    row['gpus'] = None
                samples.write(json.dumps(row) + '\n')
                samples.flush()
                write(folder / 'health.json', row)
                if row['host_working_gib'] > guard or row['events'].get('oom_kill', 0) > before.get('oom_kill', 0):
                    raise RuntimeError("Host-memory guard reached; stopping only this launcher's process group")
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if child.returncode:
            raise RuntimeError(f'{stage} failed ({child.returncode}); see {log}')
        write(folder / 'logs' / f'{stage}_complete.json',
              {'exit_code': 0, 'elapsed_seconds': time.time() - started, 'command': command})
    except BaseException as error:
        stop()
        if not isinstance(error, SystemExit):
            write(folder / 'status.json', {'stage': 'failed', 'error': repr(error), 'log': str(log)})
        raise
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
