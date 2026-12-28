"""GPU producer and consumer. Move a real projection or its decision to the host."""

import json
from statistics import median
from head import root, torch, fixture, timed, store, inputs


def profile(name, f):
    # CPU intervals and GPU copies overlap. Keep them separate.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as p:
        f()
        torch.cuda.synchronize()
    path = root / (name + ".trace")
    p.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]

    def label(e):
        if e["cat"] == "gpu_memcpy":
            return [e["name"], e["args"]["bytes"]]
        return [e["name"][:88], round(e["dur"], 2)]

    categories = {"gpu_memcpy", "kernel", "cuda_runtime", "cpu_op"}
    return [
        label(e)
        for e in sorted((t for t in events if t.get("cat") in categories), key=lambda e: e["ts"])
        if e["cat"] in ("gpu_memcpy", "kernel")
        or e["name"]
        in (
            "aten::mm",
            "aten::argmax",
            "aten::contiguous",
            "cudaStreamSynchronize",
            "cudaMemcpyAsync",
        )
    ]


def transition(x, w):
    ref = x.double() @ w.double().T
    a, c = sorted(ref[0].topk(2).indices.tolist())
    # Design a new two-candidate constraint. Only this experiment changes bias.
    bias = torch.full((1024,), -100.0, device=x.device)
    bias[a] = 10.0 - float(ref[0, a])
    bias[c] = 10.01 - float(ref[0, c])

    def top(v):
        y = v + bias

        def take(z):
            return dict(pair=z[0, [a, c]].tolist(), winner=int(z[0].argmax()))

        return dict(raw=take(y), rounded=take(y.bfloat16().float()))

    return dict(
        indices=[a, c],
        bias=bias[[a, c]].tolist(),
        reference=top(ref),
        gpu=top(x @ w.T),
        host=top((x.cpu() @ w.cpu().T).cuda()),
    )


def main():
    data = fixture()
    x, b = inputs(data, 4)
    w = data["w"].cuda()
    wh, bh = data["w"].contiguous(), b.cpu()
    producer = x.new_zeros(4, 4096)
    producer[:, ::2].copy_(x)
    view = producer[:, ::2]

    def gpu():
        return (view @ w.T + b).argmax(-1)

    def packed():
        return (view.contiguous() @ w.T + b).argmax(-1)

    def host():
        return view.contiguous().cpu() @ wh.T + bh

    def scores():
        return host().cuda().argmax(-1)

    def winners():
        return host().argmax(-1).cuda()

    def rounded():
        return host().bfloat16().cuda().argmax(-1)

    def raw():
        return host().cuda()

    def local():
        return view.contiguous() @ w.T + b

    def pack():
        return view.contiguous()

    def push():
        return view.contiguous().cpu()

    def diff(y, r):
        error = (y.double() - r).abs().amax(-1)
        p = r.softmax(-1)
        q = y.double().softmax(-1)
        return dict(
            max_error=error.tolist(),
            tv=((p - q).abs().sum(-1) * 0.5).tolist(),
            winners=[data["ids"][i] for i in y.argmax(-1).tolist()],
        )

    ref = x.double() @ w.double().T + b
    g = ref.topk(2).values
    h = host()
    z = local()
    assert torch.equal(view.contiguous().cpu(), data["x"])
    report = dict(
        stride=list(view.stride()),
        gap=(g[:, 0] - g[:, 1]).tolist(),
        cpu=diff(h.cuda(), ref),
        device_fp32=diff(z, ref),
        bf16=diff(h.bfloat16().cuda(), ref),
        before_bias=int(((view.contiguous() @ w.T).cpu() != view.contiguous().cpu() @ wh.T).sum()),
        after_bias=int((z.cpu() != h).sum()),
        stress=transition(x, w),
        threads=torch.get_num_threads(),
    )
    methods = dict(view=gpu, packed=packed, scores=scores, winners=winners, rounded=rounded)
    controls = dict(local=local, raw=raw, pack=pack, push=push)
    for f in methods.values():
        if not torch.equal(f(), ref.argmax(-1)):
            raise RuntimeError(f"winner mismatch for {f.__name__}")
    all_ops = {**methods, **controls}
    for f in all_ops.values():
        for _ in range(8):
            f()
    cases = list(all_ops)
    times = []
    for i in range(36):
        row = {}
        j = i % len(cases)
        for k in cases[j:] + cases[:j]:
            row[k] = timed(all_ops[k])[1] * 1000
        times.append(row)
    report.update(
        us=times,
        median_us={k: median(r[k] for r in times) for k in cases},
        traces={n: profile(n, f) for n, f in methods.items()},
    )
    store("crossing", report)


if __name__ == "__main__":
    main()
