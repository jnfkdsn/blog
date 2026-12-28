"""Reconstruct the same projection with the TensorRT 10.13 Python API."""

import sys
from head import root, torch, fixture, inputs, timed, store, verify

try:
    import tensorrt as trt
except ImportError:
    import tensorrt_bindings as trt

logger = trt.Logger(trt.Logger.WARNING)
path = root / "head.plan"


def require(ok, operation):
    if not ok:
        raise RuntimeError(f"TensorRT failed to {operation}")


def build():
    w = fixture()["w"].contiguous().numpy()
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    x = net.add_input("x", trt.float32, (-1, 2048))
    b = net.add_input("b", trt.float32, (-1, 1024))
    for t in [x, b]:
        t.set_dimension_name(0, "rows")
    weight = net.add_constant(w.shape, w).get_output(0)
    mm = net.add_matrix_multiply(x, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE)
    y = net.add_elementwise(mm.get_output(0), b, trt.ElementWiseOperation.SUM).get_output(0)
    y.name = "y"
    net.mark_output(y)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 128 * 1024**2)
    for rows in [(2, 4, 8), (6, 8, 12)]:
        p = builder.create_optimization_profile()
        for name, d in [("x", 2048), ("b", 1024)]:
            p.set_shape(name, *[(n, d) for n in rows])
        require(config.add_optimization_profile(p) >= 0, f"add profile {rows}")
    plan, ms = timed(lambda: builder.build_serialized_network(net, config))
    require(plan, "build engine")
    path.write_bytes(bytes(plan))
    store("plan", dict(version=trt.__version__, build_ms=ms, bytes=path.stat().st_size))


def run():
    runtime = trt.Runtime(logger)
    stream = torch.cuda.Stream()
    data = fixture()
    plan = path.read_bytes()
    engine, load = timed(lambda: runtime.deserialize_cuda_engine(plan))
    ctx, create = timed(engine.create_execution_context)
    profiles = [
        [list(d) for d in engine.get_tensor_profile_shape("x", i)]
        for i in range(engine.num_optimization_profiles)
    ]
    result = dict(
        load_ms=load,
        context_ms=create,
        profiles=profiles,
        context_bytes=engine.device_memory_size_v2,
        layers=engine.num_layers,
        constant_shape=list(engine.get_tensor_shape("y")),
        cases=[],
    )
    with torch.cuda.stream(stream):
        w = data["w"].cuda()
        for i, n in [(0, 4), (0, 7), (1, 7), (1, 12), (1, 13), (0, 1)]:
            x, b = inputs(data, n)
            require(
                ctx.set_optimization_profile_async(i, stream.cuda_stream), f"select profile {i}"
            )
            valid = profiles[i][0][0] <= n <= profiles[i][2][0]
            accepted = ctx.set_input_shape("x", tuple(x.shape))
            row = dict(profile=i, n=n, accepted=accepted, inside=valid)
            result["cases"].append(row)
            if not valid:  # no enqueue, even if a binding accepts the shape
                continue
            require(accepted, f"set x shape in profile {i} for {n} rows")
            require(ctx.set_input_shape("b", tuple(b.shape)), "set bias shape")
            missing = ctx.infer_shapes()
            require(not missing, f"infer shapes, missing {missing}")
            shape = tuple(ctx.get_tensor_shape("y"))
            require(shape == (n, 1024), f"resolve output shape, got {shape}")
            y = x.new_empty(shape)
            for name, t in (("x", x), ("b", b), ("y", y)):
                require(ctx.set_tensor_address(name, t.data_ptr()), f"bind {name}")
            ok, ms = timed(lambda: ctx.execute_async_v3(stream.cuda_stream))
            require(ok, "enqueue projection")
            row.update(ms=ms, shape=shape, **verify(y, x @ w.T + b, data["ids"]))
    store("context", result)


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1]]()
