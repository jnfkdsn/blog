"""Separate from timing. Observe valid KV after every write and before sampling."""

from unittest.mock import patch
from factorial import Policy, make, fine, ids, close, save, torch, orders
from trace_engine import Attention, Model, compare


def main():
    engine, info = make(True, fine)
    p = Policy(engine)
    attn, project = Attention.forward, Model.compute_logits

    def inspect(self, layer, query, key, value, kv_cache, attn_metadata, *a, **kw):
        m = attn_metadata
        out = attn(self, layer, query, key, value, kv_cache, m, *a, **kw)
        n = int(m.seq_lens.item())
        table = m.block_table[0, : (n + 15) // 16].long()
        if not capture["kv"]:
            capture["page_id"] = int(table[0])
        capture["kv"].append(kv_cache[:, table].flatten(1, 2)[:, :n].clone())
        return out

    def head(self, x, *a, **kw):
        result = project(self, x, *a, **kw)
        capture.update(hidden=x.clone(), logits=result.clone())
        return result

    def once(i):
        capture.clear()
        capture["kv"] = []
        with (
            patch.object(Attention, "forward", inspect),
            patch.object(Model, "compute_logits", head),
        ):
            first, _, plan = p.step()
        assert len(first) == 1 and first[0].request_id == i and len(capture["kv"]) == 28
        capture["kv"] = torch.stack(capture["kv"])
        meta = dict(page=capture.pop("page_id"), hit=first[0].num_cached_tokens, plan=plan)
        return {k: v.cpu() for k, v in capture.items()}, list(first[0].outputs[0].token_ids), meta

    def detail(a, b):
        result = compare([a], [b])[0]
        values, cols = a["logits"][0].float().topk(3)
        result["top"] = list(zip(cols.tolist(), values.tolist()))
        for name, sl in [("page", slice(0, 16)), ("suffix", slice(16, None))]:
            delta = a["kv"][:, :, sl] != b["kv"][:, :, sl]
            result[name] = dict(
                by_layer=delta.flatten(1).sum(1).tolist(),
                by_position=delta.sum((0, 1, 3, 4)).tolist(),
            )
        return result

    def observe(n, client, policy, seed_length=32, pad=False, cancel=False):
        engine.reset_prefix_cache()
        p.request("00", "seed", ids(seed_length, 0), 1)
        seed, _, source = once("seed")
        if cancel:
            p.request("11", "aborted", ids(60, 7), 4)
            old, _, _ = p.step()
            assert not old[0].finished
            engine.abort_request(["aborted"])
            assert not engine.has_unfinished_requests()
        name = "new" if cancel else "X"
        p.request(policy, name, ids(n, client), 2)
        if pad:
            p.grid = [1, 64, 128, 256]
        a, y, first = once(name)
        b, z, second = once(name)
        assert y == z[:1] and a["kv"].shape[2] == n and b["kv"].shape[2] == n + 1
        assert torch.equal(a["kv"], b["kv"][:, :, :n])
        origin = dict(
            seed=source,
            page=first["page"],
            hit=first["hit"],
            changed=int((a["kv"][:, :, :16] != seed["kv"][:, :, :16]).sum()),
        )
        return [a, b], dict(origin=origin, plan=[first["plan"], second["plan"]], tokens=z)

    checks, failures, capture = {}, [], {}
    try:
        # Only the four fixed-input controls have an equal-continuation contract.
        controls = {"same": (60, 1), "cross": (44, 2), "all": (32, 0), "tail": (17, 3)}
        cases = {**controls, "client8": (60, 9)}
        for name, (n, client) in cases.items():
            group = checks[name] = {}
            for key in next(orders(0, 1)):
                pair, row = observe(n, client, key)
                if key == "00":
                    reference = pair
                if key == "11":
                    warm = pair
                row["difference"] = [detail(t, r) for t, r in zip(pair, reference)]
                group[key] = row
            if name in ("same", "cross", "client8"):
                for m, pad in [(28, False), (44, False), (60, False), (44, True)]:
                    pair, row = observe(n, client, "11", m, pad)
                    row["difference"] = [detail(t, r) for t, r in zip(pair, reference)]
                    row["vs_warm"] = compare(pair, warm)
                    group[f"seed{m}" + ("pad" if pad else "")] = row
            if name in controls:
                for key, row in group.items():
                    if row["tokens"] != group["00"]["tokens"]:
                        failures.append(f"{name}/{key} vs 00")
            if name == "cross":
                pair, row = observe(n, client, "11", cancel=True)
                row.update(difference=compare(pair, reference), vs_warm=compare(pair, warm))
                checks["cancel"] = row
                if row["tokens"] != group["11"]["tokens"]:
                    failures.append("cancel vs cross/11")
        save("state", dict(env=info, cases=cases, checks=checks, failures=failures))
        if failures:
            raise RuntimeError(f"Unexpected continuations saved in state.json: {failures}")
    finally:
        p.restore()
        close(engine)


if __name__ == "__main__":
    main()
