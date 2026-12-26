import json, statistics, random
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent / 'runs'
ROOT.mkdir(exist_ok=True)

def save(name, **data):
    p = torch.cuda.get_device_properties(0)
    env = dict(gpu=p.name, sms=p.multi_processor_count, cc=[p.major, p.minor],
               torch=str(torch.__version__), cuda=torch.version.cuda)
    fn = ROOT / (name + '.json')
    fn.write_text(json.dumps(dict(environment=env, **data), indent=2, allow_nan=False)+'\n')
    print(fn)

def events(functions, repeat=25, rounds=9):
    """Values are microseconds per call in a warmed stream. Include submission gaps."""
    gen = random.Random(81)
    names = list(functions)
    result = {n: [] for n in names}
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for f in functions.values():
        f(3)
    b.record()
    b.synchronize()
    for _ in range(rounds):
        gen.shuffle(names)
        for n in names:
            a.record()
            functions[n](repeat)
            b.record()
            b.synchronize()
            result[n].append(round(a.elapsed_time(b)*1000/repeat,4))
    return result

def single(f):
    def loop(repeat):
        for _ in range(repeat):
            f()
    return loop

def med(rows):
    return {n: round(statistics.median(s),3) for n,s in rows.items()}
