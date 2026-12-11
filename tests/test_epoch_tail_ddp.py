"""Eight-rank uneven accumulation must equal the original logical objective."""
import contextlib
import copy
import json
import math
from pathlib import Path
import sys
import time
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'gam'))
from epoch_tail_sync import wait_for_last_microbatch


class Objective(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(3, 1, dtype=torch.float64)
        self.unused = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))

    def forward(self, x, y, denominator, scale):
        return (self.layer(x).flatten() - y).square().sum() / denominator * scale


def worker(rank, rendezvous, result):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + rendezvous,
                            rank=rank, world_size=8, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(41)
        model = Objective()
        reference = copy.deepcopy(model)
        ddp = DDP(model, find_unused_parameters=True, broadcast_buffers=False)
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        ref_opt = torch.optim.AdamW(reference.parameters(), lr=.001)
        cases = []
        for total in (23, 64, 1):
            x = torch.arange(total * 3, dtype=torch.float64).reshape(total, 3) / 100
            y = torch.sin(x.sum(1))
            groups = math.ceil(total / 16)
            start = (rank // 2) * 16
            end = min(total, start + 16)
            parent_n = max(0, end - start)
            if parent_n:
                split = math.ceil(parent_n / 2)
                a = start + (rank % 2) * split
                b = min(end, a + split)
                ids = list(range(a, b))
            else:
                ids = []
            real_n = len(ids)
            ids = ids or [0]
            opt.zero_grad(set_to_none=True)
            ref_opt.zero_grad(set_to_none=True)
            ready_at = released_at = None
            for j, i in enumerate(ids):
                last = j == len(ids) - 1
                if total < 64 and last:
                    ready_at = time.monotonic()
                    wait_for_last_microbatch(dist.group.WORLD, 'cpu', 60)
                    released_at = time.monotonic()
                with contextlib.nullcontext() if last else ddp.no_sync():
                    loss = ddp(x[i:i+1], y[i:i+1], max(parent_n, 1),
                               8 / groups if real_n else 0.)
                    loss.backward()
                if rank == 0:
                    time.sleep(.005)
            ref_loss = sum(reference(x[a:a+16], y[a:a+16], min(16, total-a),
                                     1 / groups) for a in range(0, total, 16))
            ref_loss.backward()
            for actual, expected in zip(model.parameters(), reference.parameters()):
                if expected.grad is None:
                    assert actual.grad is None
                else:
                    torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-12, atol=1e-12)
            opt.step()
            ref_opt.step()
            for actual, expected in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
            events = [None] * 8
            dist.all_gather_object(events, (ready_at, released_at, real_n))
            assert sum(event[2] for event in events) == total
            if total < 64:
                assert min(e[1] for e in events) >= max(e[0] for e in events)
            cases.append(total)
        if rank == 0:
            Path(result).write_text(json.dumps({'status': 'PASSED', 'world_size': 8,
                'samples_per_update': cases, 'gradients_and_adamw_match_serial_reference': True,
                'last_microbatch_waits_for_all_ranks': True}) + '\n')
    finally:
        dist.destroy_process_group()


def test_uneven_tail_and_following_update(tmp_path):
    result = tmp_path / 'result.json'
    mp.spawn(worker, args=(str(tmp_path / 'rendezvous'), str(result)), nprocs=8, join=True)
    assert json.loads(result.read_text())['status'] == 'PASSED'
