"""Finish uneven local accumulation before entering synchronized backward."""
from datetime import timedelta
import torch
import torch.distributed as dist


def wait_for_last_microbatch(group, device, timeout_seconds=7200):
    if dist.get_backend(group) != 'gloo':
        raise ValueError('Epoch-tail coordination must use a CPU Gloo group')
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    dist.monitored_barrier(group=group, timeout=timedelta(seconds=timeout_seconds),
                           wait_all_ranks=True)
