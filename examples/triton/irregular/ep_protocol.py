"""Enumerate a two-generation receive-slot protocol and check EP cost formulas.

Pure CPU model: events describe *remote visibility*, not submission of DMA/RDMA.
No hardware memory model or GPU/network performance is simulated.
"""
import argparse
import json
import itertools
from pathlib import Path


def explore(mode):
    producer = []
    consumer = []
    for generation in range(2):
        actions = ("signal", "w0", "w1") if mode == "early_signal" else ("w0", "w1", "signal")
        producer.extend((a, generation) for a in actions)
        consumer.extend((a, generation) for a in ("wait", "r0", "r1", "credit"))
    counts = {"safe_completed": 0, "bad_read_prefixes": 0, "blocked": 0}
    witness = None

    def walk(pi, ci, payload, signal, credit, trace):
        nonlocal witness
        if pi == len(producer) and ci == len(consumer):
            counts["safe_completed"] += 1
            return
        progressed = False
        if pi < len(producer):
            action, g = producer[pi]
            # No word of the next generation may overwrite a live slot.
            allowed = mode == "no_credit" or g == 0 or credit >= g
            if allowed:
                progressed = True
                words = list(payload)
                ready = signal
                if action.startswith("w"):
                    words[int(action[1])] = g + 1
                else:
                    ready = g + 1
                walk(pi + 1, ci, tuple(words), ready, credit, trace + [f"P{g}:{action}"])
        if ci < len(consumer):
            action, g = consumer[ci]
            threshold = 1 if mode == "stale_flag" else g + 1
            if action != "wait" or signal >= threshold:
                progressed = True
                step = f"C{g}:{action}"
                if action.startswith("r"):
                    value = payload[int(action[1])]
                    step += f"={value} (expected {g + 1})"
                    if value != g + 1:
                        counts["bad_read_prefixes"] += 1
                        if witness is None:
                            witness = trace + [step]
                        return
                walk(pi, ci + 1, payload, signal, g + 1 if action == "credit" else credit, trace + [step])
        if not progressed:
            counts["blocked"] += 1

    walk(0, 0, (0, 0), 0, 0, [])
    return {**counts, "first_bad_trace": witness}


def costs():
    cases = []
    for P in (2, 4, 8):
        for k in (1, 2, 4):
            if k > P:
                continue
            T, D, b = 16, 128, 2
            # Distinct experts, one expert per rank, balanced cyclic assignments.
            C = [[0] * P for _ in range(P)]
            for src in range(P):
                for t in range(T):
                    for slot in range(k):
                        C[src][(src + t + slot) % P] += 1
            sends = [2 * D * b * (sum(row) - row[r]) for r, row in enumerate(C)]
            a2a = 2 * T * k * (P - 1) * D * b // P
            assert sends == [a2a] * P
            # Ring AG / RS each send (P-1) original shards per rank.
            ag = rs = sum(T * D * b for _ in range(P - 1))
            assert a2a / (ag + rs) == k / P
            cases.append({"P": P, "T_local": T, "k": k, "D": D, "bytes_per_element": b,
                          "a2a_dispatch_return_sent_each_rank": a2a,
                          "allgather_reducescatter_sent_each_rank": ag + rs,
                          "replicated_input_ring_allreduce_sent_each_rank": ag + rs,
                          "sharded_input_allgather_allreduce_sent_each_rank": 2 * ag + rs})
    # Timing units are arbitrary model units, not measured milliseconds.
    chunk_model = []
    for chunks in (1, 2, 4, 8, 16, 32, 128):
        comm, compute = 8 / chunks + 0.2, 24 / chunks
        comm_end = compute_end = 0.0
        for _ in range(chunks):
            comm_end += comm
            compute_end = max(comm_end, compute_end) + compute
        formula = comm + compute + (chunks - 1) * max(comm, compute)
        assert abs(formula - compute_end) < 1e-10
        chunk_model.append({"chunks": chunks, "comm_each": comm, "compute_each": compute, "makespan": compute_end})
    saved_path = Path(__file__).resolve().parents[1] / "results/irregular/expert_parallel.json"
    saved = json.loads(saved_path.read_text())
    # Read the saved four-rank CPU routing case; do not run a collective here.
    entries = saved["cases"]
    skew = next(row for row in entries if row["name"] == "skew")
    assignments = skew["remote_assignments"]
    unique = skew["remote_unique_token_destinations"]
    assert (assignments, unique) == (12, 6)
    return {"balanced_routes": cases, "skew_bf16_dispatch": {"remote_assignments": assignments,
            "remote_unique_token_destinations": unique, "before_bytes": assignments * 4 * 2,
            "after_bytes": unique * 4 * 2}, "ideal_chunk_model": chunk_model}


def capacity_and_tiles():
    checks = 0
    P, Tmax, experts, alignment = 2, 2, 4, 4
    local = experts // P
    for k in (1, 2, 3):
        options = list(itertools.combinations(range(experts), k))
        for routes in itertools.product(options, repeat=P * Tmax):
            for rank in range(P):
                counts = [sum(e in choices for choices in routes) for e in range(rank * local, (rank + 1) * local)]
                unique = sum(any(rank * local <= e < (rank + 1) * local for e in choices) for choices in routes)
                raw = P * Tmax * min(k, local) + (alignment - 1) * local
                capacity = (raw + alignment - 1) // alignment * alignment
                actual_padded = sum((c + alignment - 1) // alignment * alignment for c in counts)
                assert unique <= P * Tmax and actual_padded <= capacity
                checks += 1
    ranges = []
    M, per_rank, block = 384, 96, 64
    for start in range(0, M, block):
        formula = list(range(start // per_rank, (min(start + block, M) - 1) // per_rank + 1))
        by_row = sorted({row // per_rank for row in range(start, min(start + block, M))})
        assert formula == by_row
        ranges.append({"start": start, "ranks": formula})
    return {"capacity_checks": checks, "tile_rank_ranges": ranges}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "runs/irregular/ep_protocol.json")
    args = p.parse_args()
    modes = {mode: explore(mode) for mode in ("ordered", "early_signal", "no_credit", "stale_flag")}
    assert modes["ordered"]["safe_completed"] > 0
    assert modes["ordered"]["bad_read_prefixes"] == modes["ordered"]["blocked"] == 0
    for mode in ("early_signal", "no_credit", "stale_flag"):
        assert modes[mode]["bad_read_prefixes"] > 0
    report = {"kind": "CPU event interleaving and traffic algebra; no GPU/network timing", "protocol": modes,
              "costs": costs(), "capacity_and_tiles": capacity_and_tiles()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"PASS: ordered protocol; 3 faulty variants rejected; traffic and chunk-model identities -> {args.output}")


if __name__ == "__main__":
    main()
