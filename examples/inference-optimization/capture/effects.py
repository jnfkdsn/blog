"""One write contract, from a two-slot CPU test to a paged KV update."""
import torch
from torch import Tensor
from observe import Trace, save


@torch.library.custom_op("lesson::put", mutates_args={"pool"})
def put(pool: Tensor, page: Tensor, slot: Tensor, rows: Tensor) -> None:
    # pool [page, 2, offset, kv_head, width], rows [new, 2, kv_head, width].
    # The caller validates ranges and guarantees unique destinations.
    pool[page, :, slot] = rows


@put.register_fake
def put_fake(pool, page, slot, rows):
    return None


# Intentionally invalid: only for demonstrating a registration error.
@torch.library.custom_op("lesson::wrong", mutates_args=())
def wrong(pool: Tensor, page: Tensor, slot: Tensor, rows: Tensor) -> None:
    pool[page, :, slot] = rows


@wrong.register_fake
def wrong_fake(pool, page, slot, rows):
    return None


def dense_reference(q, table, loc, valid):
    # table is a view [page, offset, 2, kv_head, width].
    p, s = loc.unbind(-1)
    kv = table[p, s]                                  # [n, capacity, 2, hkv, d]
    # Even ignored V entries may contain NaN. Zero them BEFORE computing.
    kv = torch.where(valid[:, :, None, None, None], kv, 0.)
    k, v = kv.float().unbind(2)
    group = q.size(1) // k.size(2)
    k = k.repeat_interleave(group, dim=2)
    v = v.repeat_interleave(group, dim=2)
    scores = (q.float()[:, None] * k).sum(-1) / (q.size(-1) ** .5)
    probs = scores.masked_fill(~valid[:, :, None], -torch.inf).softmax(dim=1)
    return (probs[..., None] * v).sum(1).to(q.dtype).contiguous()


@torch.library.custom_op("lesson::read_pages", mutates_args=())
def read_pages(q: Tensor, table: Tensor, loc: Tensor, valid: Tensor) -> Tensor:
    return dense_reference(q, table, loc, valid)


@read_pages.register_fake
def fake_read(q, table, loc, valid):
    torch._check(q.dim() == 3)
    torch._check(q.size(0) == loc.size(0))
    torch._check(q.size(0) == valid.size(0))
    torch._check(q.size(-1) == table.size(-1))
    torch._check(q.size(1) % table.size(-2) == 0)
    return q.new_empty(q.shape)


def attention(pool, page, slot, rows, q, loc, valid):
    table = pool.transpose(1, 2)
    put(pool, page, slot, rows)
    return read_pages(q, table, loc, valid)


def check_schema(op, args):
    r = torch.library.opcheck(op, args, test_utils=("test_schema", "test_faketensor"),
                              raise_exception=False)
    return {k: str(v).splitlines()[0] for k, v in r.items()}


class Cell(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op
        self.register_buffer("pool", torch.arange(8.).reshape(1, 2, 4, 1, 1).clone())

    def forward(self, page, slot, rows):
        before = self.pool[0, 1, :, 0, 0]
        self.op(self.pool, page, slot, rows)
        return before[0].clone()


class Prune(Trace):
    """Deliberately apply one visible FX pass. Not the default torch.compile backend."""
    def backend(self, gm, examples):
        gm.graph.eliminate_dead_code()
        gm.graph.lint()
        gm.recompile()
        return super().backend(gm, examples)


def show(ep):
    return dict(code=ep.graph_module.code.strip(), signature=str(ep.graph_signature))


@torch.no_grad()
def main():
    # V starts as [4,5,6,7]. Write V[0]=11 and V[2]=31.
    args = torch.tensor([0, 0]), torch.tensor([0, 2]), torch.tensor(
        [[10., 11.], [30., 31.]]).reshape(2, 2, 1, 1)
    report = {}
    for name, op in (("put", put), ("wrong", wrong)):
        schema = str(getattr(torch.ops.lesson, name).default._schema)
        tests = check_schema(op, (Cell(op).pool, *args))
        eager = Cell(op)
        assert eager(*args).item() == 11 and eager.pool[0, 1, 2].item() == 31
        tr = Trace()
        mod = Cell(op)
        alias = mod.pool[0, 1, :, 0, 0]
        compiled = torch.compile(mod, backend=tr.backend, fullgraph=True, dynamic=False)
        value = compiled(*args).item()
        report[name] = dict(schema=schema, opcheck=tests, fx=tr.graphs,
                            current=value, later=alias[2].item())
        torch.compiler.reset()
        pruned = Prune()
        other = Cell(op)
        run = torch.compile(other, backend=pruned.backend, fullgraph=True, dynamic=False)
        current = run(*args).item()
        future = other.pool[0, 1, 2].item()
        report[name]["pruned"] = dict(fx=pruned.graphs, current=current, later=future)
        print(name, tests, "plain", value, alias[2].item(), "DCE", current, future)
        torch.compiler.reset()
    # Only the correctly declared operator has an interface we can rely on.
    assert report["put"]["current"] == 11 and report["put"]["later"] == 31
    assert report["put"]["pruned"]["later"] == 31
    assert report["put"]["opcheck"]["test_schema"] == "SUCCESS"
    assert report["wrong"]["opcheck"]["test_schema"] != "SUCCESS"
    ep = torch.export.export(Cell(put), args, strict=True)
    pure = ep.run_decompositions({})
    old = Cell(put).pool
    updated, answer = pure.graph_module(old, *args)
    assert torch.equal(old, Cell(put).pool) and answer.item() == 11
    caller = pure.module()
    watch = caller.pool
    returned = caller(*args)
    assert torch.equal(watch, updated) and torch.equal(updated, eager.pool)
    assert torch.equal(returned, answer)
    report["export"] = dict(raw=show(ep), functional=show(pure),
                            module=caller.code.strip(), old=old.flatten().tolist(),
                            new=updated.flatten().tolist(), now=answer.item(),
                            copied=watch.flatten().tolist())
    save("effects", report)


if __name__ == "__main__":
    main()
