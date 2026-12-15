"""Real CPU/Gloo all-to-all MoE reference with reversible assignment identity.

Run on one host, 2 or 4 processes. Tests variable receive counts, empty ranks,
empty experts, local-only routes, skew and changing routes. Measures correctness,
not GPU networking throughput. Both directions exchange actual tensors.
"""
import argparse
import datetime
import json
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from model import swiglu
from moe import make_weights, token_reference


def exchange(tensor, send_counts, recv_counts):
    out = torch.empty((sum(recv_counts), *tensor.shape[1:]), dtype=tensor.dtype)
    dist.all_to_all_single(out, tensor.contiguous(),
                          output_split_sizes=recv_counts, input_split_sizes=send_counts)
    return out


def run_case(rank, world, name):
    e, d, f, k = 2 * world, 4, 6, 2
    lengths = [3, 2, 0, 4][:world]
    t = 0 if name == 'empty' else lengths[rank]
    rng = torch.Generator().manual_seed(710 + rank)
    x = torch.randn(t, d, generator=rng, dtype=torch.float64)
    q = torch.arange(t * k)
    if name == 'skew':
        ids = (q % k).view(t, k)
    elif name == 'local':
        ids = (2 * rank + q % k).view(t, k)
    else:
        shift = 1 if name == 'changed' else 0
        ids = ((2 * (q // k) + rank + 3 * (q % k) + shift) % e).view(t, k)
    weights = torch.tensor([.7, .3], dtype=torch.float64).expand(t, k)
    gate, up, down = make_weights(e, d, f)
    dest = ids.flatten() // 2
    permutation = torch.argsort(dest, stable=True)
    send_counts = torch.bincount(dest, minlength=world)
    recv_counts = torch.empty_like(send_counts)
    # Every rank exchanges exactly one integer with every peer.
    dist.all_to_all_single(recv_counts, send_counts)
    send, recv = send_counts.tolist(), recv_counts.tolist()
    packed_x = x[permutation // k]
    metadata = torch.stack((torch.full_like(permutation, rank), permutation,
                            ids.flatten()[permutation]), dim=1)
    recv_x = exchange(packed_x, send, recv)
    recv_meta = exchange(metadata, send, recv)
    assert bool(torch.all(recv_meta[:, 2] // 2 == rank))
    computed = torch.empty_like(recv_x)
    local_expert_rows = []
    # Keep output in receive order, even though expert calculation groups rows.
    for expert in (2 * rank, 2 * rank + 1):
        rows = torch.where(recv_meta[:, 2] == expert)[0]
        computed[rows] = swiglu(recv_x[rows], gate[expert], up[expert], down[expert])
        local_expert_rows.append(rows.numel())
    returned = exchange(computed, recv, send)
    returned_meta = exchange(recv_meta, recv, send)
    assert torch.equal(returned_meta, metadata)
    assignment_result = torch.empty((t * k, d), dtype=x.dtype)
    assignment_result[permutation] = returned
    y = (assignment_result.view(t, k, d) * weights[:, :, None]).sum(1)
    reference = token_reference(x, ids, weights, gate, up, down)
    torch.testing.assert_close(y, reference, rtol=1e-12, atol=1e-12)
    # A shared expert is computed at the origin and added exactly once.
    shared = make_weights(1, d, f, seed=31)
    shared_y = swiglu(x, *(a[0] for a in shared))
    torch.testing.assert_close(y + shared_y, reference + shared_y,
                               rtol=1e-12, atol=1e-12)
    # Count unique (token, destination) pairs for a destination-deduplicated model.
    remote_unique = len({(int(qq // k), int(dest[qq])) for qq in q if int(dest[qq]) != rank})
    local = dict(rank=rank, tokens=t, send=send, recv=recv,
                 local_expert_rows=local_expert_rows, identity_roundtrip=True,
                 remote_assignments=sum(send)-send[rank], remote_unique_token_destinations=remote_unique,
                 max_abs_error=(y-reference).abs().max().item() if t else 0.0)
    reports = [None] * world
    dist.all_gather_object(reports, local)
    matrix = [r['send'] for r in reports]
    assert all(reports[d]['recv'][s] == matrix[s][d] for s in range(world) for d in range(world))
    assert sum(map(sum, matrix)) == k * sum(r['tokens'] for r in reports)
    remote = sum(r['remote_assignments'] for r in reports)
    unique = sum(r['remote_unique_token_destinations'] for r in reports)
    return dict(name=name, ranks=reports, counts_matrix=matrix,
                assignment_conservation=True, remote_assignments=remote,
                remote_unique_token_destinations=unique,
                activation_payload_bytes_fp64_dispatch_and_return=2*remote*d*8,
                hypothetical_bf16_payload_bytes_dispatch_and_return=2*remote*d*2,
                deduplicated_dispatch_bf16_bytes=unique*d*2,
                max_abs_error=max(r['max_abs_error'] for r in reports))


def worker(rank, world, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=Path(rendezvous).as_uri(),
                            rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=90))
    try:
        cases = [run_case(rank, world, name) for name in ('mixed', 'skew', 'local', 'empty', 'changed')]
        if rank == 0:
            report = dict(torch=torch.__version__, device='cpu', backend='gloo', world_size=world,
                          dtype='float64', hidden_width=4, num_experts=2*world, top_k=2,
                          cases=cases, actual_collectives='all_to_all_single with variable row splits',
                          scope='single-host CPU processes; no NCCL, NVLink/RDMA or GPU timing')
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({c['name']: dict(counts=c['counts_matrix'], error=c['max_abs_error']) for c in cases}, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--world-size', type=int, choices=(2, 4), default=4)
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'runs/irregular/expert_parallel.json')
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix='moe-gloo-') as tmp:
        mp.spawn(worker, args=(args.world_size, str(Path(tmp)/'rendezvous'), str(args.output.resolve())),
                 nprocs=args.world_size, join=True)
