"""Keep a FULL output view through two steps. Compare it to a private copy."""
from pathlib import Path
import argparse
import json

from run import BASE, add, environment, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--root", type=Path, default=BASE / "runs/compile")
    args = parser.parse_args()
    root = args.root.resolve()
    assert (root / "cold/run.json").is_file()
    environment(root / "cache/cold")
    import torch
    from vllm import EngineArgs, LLMEngine
    from vllm.compilation.counter import compilation_counter as cc

    engine = LLMEngine.from_engine_args(EngineArgs(**options(args.model.resolve(), "cold")))
    try:
        assert cc.num_aot_artifacts_loaded == 1
        prompts = json.loads((BASE / "entry/prompts.json").read_text())
        manager = engine.engine_core.engine_core.model_executor.driver_worker.model_runner.cudagraph_manager
        replay = manager.run_fullgraph
        views = []
        records = {}

        def record(desc):
            out = replay(desc)
            assert out.shape == (1, 2048) and torch.isfinite(out).all()
            views.append((out, out.clone()))
            return out

        manager.run_fullgraph = record

        def inspect(label):
            view, private = views[0]
            records[label] = dict(changed=(view != private).sum().item(),
                                  max_abs=(view.float()-private.float()).abs().max().item())

        with torch.inference_mode():
            add(engine, "A", prompts["A"], 2)
            add(engine, "B", prompts["B"])
            engine.step()
            engine.step()
            inspect("after_pair1")
            add(engine, "D", prompts["D"], 2)
            engine.step()
            inspect("after_one0")
            engine.step()
            inspect("after_one1")
            assert len(views) == 2
            records["same_address"] = views[0][0].data_ptr() == views[1][0].data_ptr()
            records["first_view_now_equals_second_copy"] = torch.equal(views[0][0], views[1][1])
        print(records)
        (root / "output.json").write_text(json.dumps(records, indent=2) + "\n")
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
