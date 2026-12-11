"""Portable manifests, path translation, and bounded resource checks."""
from pathlib import Path
import hashlib,json,os,time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DIMS={'0p8b':1024}

def read_json(path):return json.loads(Path(path).read_text())
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp-{os.getpid()}')
    with tmp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    fsync_dir(path.parent)
def fsync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def local_path(value,base):
    path=Path(os.path.expandvars(os.path.expanduser(value)))
    return path if path.is_absolute() else (base/path).resolve()
def config(path):
    path=Path(path).resolve();c=read_json(path);base=path.parent
    c['models']={k:str(local_path(v,base)) for k,v in c['models'].items()}
    c['output_root']=str(local_path(c['output_root'],base))
    c['path_rewrites']=[{'from':r['from'].rstrip('/'),'to':str(local_path(r['to'],base)).rstrip('/')} for r in c.get('path_rewrites',[])]
    override_file=local_path(c['object_overrides'],base) if c.get('object_overrides') else None
    c['overrides']={k:str(local_path(v,override_file.parent)) for k,v in read_json(override_file).items()} if override_file else {}
    for k,v in dict(chunk_frames=64,raw_chunk_mib=128,decode_workers=2,max_inflight_chunks=2,decord_threads=1,
                    torch_threads=1,gpu_memory_fraction=.8,host_memory_gib=512,host_memory_fraction=.8,
                    min_free_disk_gib=20,verify_source_fingerprint=True).items():c.setdefault(k,v)
    assert c['chunk_frames']>=2 and c['chunk_frames']%2==0
    assert 1<=c['max_inflight_chunks']<=8 and 1<=c['decode_workers']<=8
    assert 0<c['gpu_memory_fraction']<=.95 and 0<c['host_memory_fraction']<1
    assert c['raw_chunk_mib']>0 and c['torch_threads']>=1 and c['decord_threads']>=1
    assert c['host_memory_gib']>0 and c['min_free_disk_gib']>=0
    return c
def resolve_media(row,c):
    oid=row['object_id'];raw=row['plan']['raw_realpath']
    if oid in c['overrides']:return str(Path(os.path.expandvars(os.path.expanduser(c['overrides'][oid]))).resolve())
    for rule in sorted(c['path_rewrites'],key=lambda x:len(x['from']),reverse=True):
        if raw==rule['from'] or raw.startswith(rule['from']+'/'):return rule['to']+raw[len(rule['from']):]
    return raw
def scopes(value):
    known=read_json(ROOT/'data/scopes.json')
    wanted=list(known) if value=='all' else value.split(',')
    if not wanted or set(wanted)-set(known):raise ValueError(f'Unknown scopes: {wanted}; choose from {list(known)}')
    return wanted
def objects(selected):
    needed=set()
    for scope in selected:
        with np.load(ROOT/f'data/mappings/{scope}.npz',allow_pickle=False) as m:needed.update(x.decode() for x in m['object_id'])
    rows=[]
    with (ROOT/'data/objects.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            if row['object_id'] in needed:rows.append(row)
    assert {r['object_id'] for r in rows}==needed
    assert len(rows)==len(needed)
    return rows
def feature_path(root,oid):return Path(root)/'objects'/oid[:2]/f'{oid}.safetensors'
def partition(rows,rank,world_size,limit=None):
    if not 0<=rank<world_size:raise ValueError('Invalid worker rank/world size')
    ordered=sorted(rows,key=lambda r:(-(r['plan']['cached_T']*r['plan']['S']),r['object_id']))
    if limit is not None:
        if limit<1:raise ValueError('limit must be positive')
        ordered=ordered[:limit]
    return ordered[rank::world_size]
def meta_path(root,oid):return Path(root)/'objects'/oid[:2]/f'{oid}.json'
def memory_state():
    cg=Path('/sys/fs/cgroup')
    if (cg/'memory.current').exists():
        stat=dict(x.split() for x in (cg/'memory.stat').read_text().splitlines());current=int((cg/'memory.current').read_text())
        lim=(cg/'memory.max').read_text().strip();limit=None if lim=='max' else int(lim)
        return {'current_bytes':current,'working_bytes':current-int(stat.get('inactive_file',0)),'limit_bytes':limit}
    import psutil
    m=psutil.virtual_memory();return {'current_bytes':m.used,'working_bytes':m.used,'limit_bytes':m.total}
def guard(c,output=None):
    m=memory_state();threshold=c['host_memory_gib']*2**30
    if m['limit_bytes']:threshold=min(threshold,m['limit_bytes']*c['host_memory_fraction'])
    if m['working_bytes']>threshold:raise RuntimeError(f'Host working memory guard exceeded: {m}')
    if output:
        import shutil
        if shutil.disk_usage(output).free<c['min_free_disk_gib']*2**30:raise RuntimeError('Free disk space guard exceeded')
    return m
def cpu_capacity():
    count=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count()
    f=Path('/sys/fs/cgroup/cpu.max')
    if f.exists():
        quota,period=f.read_text().split()
        if quota!='max':count=min(count,int(quota)/int(period))
    return count
def source_fingerprint(path):
    size=Path(path).stat().st_size;h=hashlib.sha256()
    with Path(path).open('rb') as f:
        h.update(f.read(262144));f.seek(max(0,size-262144));h.update(f.read(262144))
    h.update(str(size).encode());return h.hexdigest()
