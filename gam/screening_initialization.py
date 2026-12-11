"""Use prefixes of one query bank across K, without changing other initial weights."""
import hashlib
import torch

def initialize_queries(model,seed):
    pool=model.spatial_pooler
    if pool is None or not 1<=pool.num_queries<=64:raise ValueError('Screening query bank supports K in 1..64')
    generator=torch.Generator(device='cpu').manual_seed(seed)
    from pathlib import Path
    import numpy as np
    bank=torch.from_numpy(np.load(Path(__file__).resolve().parents[1]/'assets/query_bank.npy',allow_pickle=False))
    if bank.shape!=(64,pool.dim):raise ValueError('This package expects the 0.8B query-bank dimension')
    if seed!=20260720:
        bank=torch.empty_like(bank).normal_(std=model.config.spatial_pooler_query_init_std,generator=generator)
    with torch.no_grad():pool.queries.copy_(bank[:pool.num_queries].to(pool.queries))
    return hashlib.sha256(bank.numpy().tobytes()).hexdigest()

def initialization_fingerprint(model,bank_sha256):
    common=hashlib.sha256();count=0
    for name,tensor in model.state_dict().items():
        if name=='spatial_pooler.queries':continue
        common.update(name.encode());common.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes());count+=tensor.numel()
    prefix=model.spatial_pooler.queries[:4].detach().cpu().contiguous()
    return {'common_state_sha256':common.hexdigest(),'common_state_numel':count,'query_bank_sha256':bank_sha256,
            'query_prefix4_sha256':hashlib.sha256(prefix.numpy().tobytes()).hexdigest(),
            'K':model.spatial_pooler.num_queries,'shared_weights_include_pretrained_backbone_and_new_heads':True}
