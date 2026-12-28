"""Additional raw observations for the independent deployment exercise."""

from runner import make, save, out, close, torch
from factorial import fine, Policy, ids


def main():
    engine, info = make(True, fine)
    p = Policy(engine)
    try:
        case = (48, 6)
        keys = ["00", "11"]
        for key in keys:
            p.fixed(key, case)
        records = []
        for i in range(8):
            records.append({k: p.fixed(k, case) for k in (keys if i % 2 == 0 else keys[::-1])})
        for key in keys:
            p.seed()
            p.request(key, "X", ids(*case), 2)
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                p.step()
                torch.cuda.synchronize()
            p.step()
            prof.export_chrome_trace(str(out / f"extra-{key}.trace"))
        save("holdout", dict(env=info, case=case, pairs=records))
    finally:
        p.restore()
        close(engine)


if __name__ == "__main__":
    main()
