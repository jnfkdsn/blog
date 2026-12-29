"""Process-local inspection of the actual graph. Never write to the installed package."""
import operator


def instrument(tag, out, data, conf):
    import torch
    from vllm.compilation import backends
    from vllm.compilation.passes.fusion.qk_norm_rope_fusion import QKNormRoPEFusionPass
    from vllm.config.compilation import CompilationConfig

    options = conf["compilation_config"]
    if tag in ("cut", "overload"):
        extra = {
            "cut": "vllm_ir::rotary_embedding",
            "overload": "vllm_ir::rotary_embedding.maybe_inplace",
        }[tag]
        options["splitting_ops"] = list(CompilationConfig._attention_ops) + [
            "vllm::unified_kv_cache_update", "vllm::unified_mla_kv_cache_update",
            extra,
        ]
    if tag == "bad":
        options["inductor_compile_config"] = {"vllm_book_no_such_option": True}
    split = backends.split_graph
    invoke = QKNormRoPEFusionPass.__call__
    data["passes"] = []

    def inspect(graph, splitting_ops):
        (out / "unsplit.fx").write_text(str(graph.graph))
        data["decisions"] = {
            str(n.target): [n.target.name(), backends.should_split(n, splitting_ops)]
            for n in graph.graph.nodes if "rotary_embedding.maybe_inplace" in str(n.target)
            or str(n.target) == "vllm_ir.rms_norm.default"}
        parent, items = split(graph, splitting_ops)
        data["parts"] = []
        for item in items:
            nodes = list(item.graph.graph.nodes)
            calls = [str(n.target) for n in nodes if n.op == "call_function"]
            data["parts"].append([item.graph_id, item.is_splitting_graph, [
                op for op in calls if "unified_" in op or "rotary_embedding" in op
            ]])
        return parent, items

    def apply(self, graph):
        i = len(data["passes"])
        (out / f"before-{i}.fx").write_text(str(graph))
        if tag == "heads":
            changes = []
            for node in graph.nodes:
                if node.target != torch.ops.aten.reshape.default:
                    continue
                x, shape = node.args
                if len(shape) != 3 or list(shape[1:]) != [-1, 128]:
                    continue
                assert x.target is operator.getitem and x.args[1] in (0, 1)
                source, branch = x.args
                assert source.target == torch.ops.aten.split_with_sizes.default
                assert list(source.args[1]) == [2048, 1024, 1024] and source.args[2] == -1
                assert len(node.users) == 1
                assert next(iter(node.users)).target == torch.ops.vllm_ir.rms_norm.default
                heads = source.args[1][branch] // 128
                node.args = (x, [shape[0], heads, 128])
                changes.append(heads)
            assert changes in ([16, 8], [])
            graph.lint()
            (out / f"edit-{i}.fx").write_text(str(graph))
        result = invoke(self, graph)
        data["passes"].append(self.matched_count)
        (out / f"after-{i}.fx").write_text(str(graph))
        return result

    backends.split_graph = inspect
    QKNormRoPEFusionPass.__call__ = apply


def diagnose(ex):
    import traceback
    log = "".join(traceback.format_exception(ex))
    print(log)
    assert "vllm_book_no_such_option" in log
    return [type(ex).__name__, [f.name for f in traceback.extract_tb(ex.__traceback__)]]
