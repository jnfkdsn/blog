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
        return {k: v.cpu() for k, v in capture.items()}, list(first[0].outputs[0].token_ids), plan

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

    checks = {}
    capture = {}
    try:
        for name, n, client in [
            ("same", 60, 1),
            ("cross", 44, 2),
            ("all", 32, 0),
            ("tail", 17, 3),
            ("client8", 60, 9),
        ]:
            checks[name] = {}
            for key in next(orders(0, 1)):
                p.seed()
                p.request(key, "X", ids(n, client), 2)
                a, y, first = once("X")
                b, z, second = once("X")
                assert y == z[:1] and a["kv"].shape[2] == n and b["kv"].shape[2] == n + 1
                assert torch.equal(a["kv"], b["kv"][:, :, :n])
                if key == "00":
                    reference = [a, b]
                    tokens = z
                if name != "client8":
                    assert tokens == z
                checks[name][key] = dict(
                    plan=[first, second],
                    tokens=z,
                    difference=[detail(t, r) for t, r in zip([a, b], reference)],
                )
                if key == "11":
                    warm = [a, b]
            if name in ("same", "cross", "client8"):
                for m, pad in [(28, False), (44, False), (60, False), (44, True)]:
                    engine.reset_prefix_cache()
                    p.request("00", "seed", ids(m, 0), 1)
                    seed, _, _ = p.step()
                    assert seed[0].finished
                    p.request("11", "X", ids(n, client), 2)
                    if pad:
                        p.grid = [1, 64, 128, 256]
                    a, y, first = once("X")
                    b, z, second = once("X")
                    assert first[2] == n - 16 and y[0] == z[0]
                    checks[name]["seed" + str(m) + ("pad" if pad else "")] = dict(
                        plan=[first, second],
                        tokens=z,
                        difference=[detail(t, r) for t, r in zip([a, b], reference)],
                        vs_warm=compare([a, b], warm),
                    )
            if name == "cross":
                p.seed()
                p.request("11", "aborted", ids(60, 7), 4)
                old, _, _ = p.step()
                assert not old[0].finished
                engine.abort_request(["aborted"])
                assert not engine.has_unfinished_requests()
                p.request("11", "new", ids(n, client), 2)
                a, y, first = once("new")
                b, z, second = once("new")
                assert z == tokens
                checks["cancel"] = dict(
                    plan=[first, second],
                    tokens=z,
                    difference=compare([a, b], reference),
                    vs_warm=compare([a, b], warm),
                )
        save("state", dict(env=info, checks=checks))
    finally:
        p.restore()
        close(engine)


if __name__ == "__main__":
    main()
