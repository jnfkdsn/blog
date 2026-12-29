"""Compare the same 768-token boundary produced inside a chunk and at its end."""

from record import Observation, config, segment, EngineArgs, LLMEngine, Path, torch, vllm
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
import sys
import json


def compare(x, y):
    a, b = x.double(), y.double()
    assert a.isfinite().all() and b.isfinite().all()
    return [
        int((a != b).sum()),
        (a - b).abs().max().item(),
        ((a - b).norm() / a.norm()).item(),
    ]


class Boundary(Observation):
    def logits(self, func, *a, **kw):
        if self.uid in ("A", "B") and not self.req["steps"]:
            table = self.step["tables"]
            export = self.step["export"]
            history = {}
            for i, views in self.caches.items():
                group = i % 4
                if group == 3:
                    kv = views[0]
                    history[i] = [kv[table[3][0]].clone(), kv[table[3][1], :, :192].clone()]
                else:
                    page = export[group][1] if self.uid == "A" else table[group][1]
                    history[i] = [x[page].clone() for x in views]
            if self.uid == "A":
                self.a = history
            elif self.uid == "B":
                self.b = history
                self.data["AB"] = {
                    i: [compare(x, y) for x, y in zip(self.a[i], vs, strict=True)]
                    for i, vs in history.items()
                }
        return super().logits(func, *a, **kw)

    def compare_prefix(self):
        super().compare_prefix()
        sources = {}
        table = self.step["tables"]
        for i, vs in self.caches.items():
            if i % 4 == 3:
                live = [vs[0][table[3][0]], vs[0][table[3][1], :, :192]]
            else:
                live = [x[table[i % 4][1]] for x in vs]
            sources[i] = [
                all(torch.equal(x, y) for x, y in zip(live, h[i], strict=True))
                for h in [self.a, self.b]
            ]
        self.data["matches"] = sources


def main():
    assert vllm.__version__ == "0.36.0"
    model, root = map(Path, sys.argv[1:])
    path = root / "lineage"
    path.mkdir(exist_ok=False, parents=True)
    engine = LLMEngine.from_engine_args(EngineArgs(**config(model, True)))
    try:
        obs = Boundary(engine, path)
        obs.data["exports"] = []
        triton = QwenGatedDeltaNetAttention._forward_triton_prefill_with_checkpoints
        export = MambaPrefillCheckpointExporter.export

        def seen(layer, *a, **kw):
            obs.step["calls"] = obs.step.get("calls", 0) + 1
            return triton(layer, *a, **kw)

        def trace(obj, cp, *a, **kw):
            # Verify the physical checkpoint against the export inputs.
            result = export(obj, cp, *a, **kw)
            if obs.uid == "A":
                x = kw["raw_qkv"]
                offset = int(cp.checkpoint_offsets[0])
                page = int(cp.state_indices[0])
                window = kw["conv_state"][page].T
                state = kw["recurrent_state"][page]
                expected = kw["recurrent_checkpoint"][0]
                assert offset == 768 and torch.equal(window, x[offset - 3 : offset])
                assert torch.equal(state, expected)
                obs.data["exports"].append([page, offset, str(expected.dtype)])
            return result

        QwenGatedDeltaNetAttention._forward_triton_prefill_with_checkpoints = seen
        MambaPrefillCheckpointExporter.export = trace
        obs.run("A", segment(768, 0))
        assert len(obs.data["exports"]) == 18 and obs.req["steps"][0]["calls"] == 18
        obs.anchor = obs.a
        obs.evict("A")
        obs.run("B", segment(768, 1))
        assert obs.req["steps"][0]["span"] == [0, 768]
        obs.run("C", segment(768, 2))
        assert all(m[1 if i % 4 == 1 else 0] for i, m in obs.data["matches"].items())
        print("matches", obs.data["matches"])
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
