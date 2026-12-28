"""Teacher-force the two competing IDs into A, leave B and C unchanged."""

from unittest.mock import patch
from runner import make, close, add, save, SamplingParams, torch, json, out
from trace_engine import prompt, Model, reply


def main():
    engine, info = make(False, [1, 2, 4, 8, 16, 32, 64])
    try:
        rows = json.loads((out / "crossing.json").read_text())
        stress = rows["stress"]["host"]
        allowed = list(range(1021)) + [6602, 26081, 12095]
        project = Model.compute_logits

        def snapshot(self, x, *a, **kw):
            logits = project(self, x, *a, **kw)
            saved.append(logits.clone())
            return logits

        records = []
        for k in ["raw", "rounded"]:
            target = allowed[stress[k]["winner"]]
            saved = []
            engine.add_request(
                "A",
                {"prompt_token_ids": prompt["A"]},
                SamplingParams(
                    temperature=0,
                    max_tokens=2,
                    ignore_eos=True,
                    detokenize=False,
                    allowed_token_ids=[target],
                ),
            )
            add(engine, "B", prompt["B"], 1)
            with patch.object(Model, "compute_logits", snapshot):
                first = reply(engine.step())
                assert first["A"] == [target]
                add(engine, "C", prompt["C"], 1)
                second = reply(engine.step())
            assert second["A"] == [target, target] and len(saved) == 2
            # compare *before* the persistent one-token mask on the second call
            if k == "raw":
                ref = saved
            assert torch.equal(ref[0], saved[0])
            assert torch.equal(ref[1][1], saved[1][1])
            p, q = [v[1].double().softmax(-1) for v in (ref, saved)]
            records.append(
                dict(
                    input=target,
                    first=first,
                    masked=second,
                    before_mask=saved[1].argmax(-1).tolist(),
                    tv=((p - q).abs().sum(-1) / 2).tolist(),
                )
            )
        save("follow", dict(env=info, rows=records))
    finally:
        close(engine)


if __name__ == "__main__":
    main()
