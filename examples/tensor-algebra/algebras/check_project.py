"""Public cases for a reader's own module. No correlation implementation here."""
import argparse
from contextlib import contextmanager
import sys
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import torch


def tensor(x):
    return torch.tensor(x, dtype=torch.float64, device="cpu")


def cases():
    # Fixed, independently tabulated results. Inspect after making a prediction.
    x = tensor([[1, 2], [0, -1], [3, 1]])
    y = tensor([[2, -1, 0], [1, 3, 2], [-2, 0, 4]])
    delays = (1, 0, -1, 1, 4, -3)
    positive = [[1, 3, 2], [4, 6, 0]]
    zero = [[-4, -1, 12], [1, -5, 2]]
    negative = [[3, 9, 6], [-1, 4, 2]]
    none = [[0, 0, 0]]*2
    expected = tensor([positive, zero, negative, positive, none, none])
    z = torch.zeros_like(expected)
    z[0, 0, 1], z[3, 0, 1], z[1, 1, 2], z[2, 0, 0], z[4, 1, 0] = 1, 2, -1, 1, 5
    grad = tensor([[9, 0], [2, -2], [1, -4]])
    yield 'unequal', x, y, delays, expected, z, grad
    def view(t):
        v = torch.zeros((*t.shape, 2), dtype=t.dtype)[..., 1]
        v.copy_(t)
        return v
    yield 'strided', view(x), view(y), delays, expected, view(z), grad
    yield ('one-channel', tensor([[-1], [2]]), tensor([[3, 0], [1, -2]]),
           (0, -1, 1, 0), tensor([[[-1, -4]], [[6, 0]], [[-1, 2]], [[-1, -4]]]),
           tensor([[[0, 0]], [[1, 0]], [[0, 1]], [[1, 1]]]), tensor([[1], [2]]))
    for n, p, q, ds in [(3, 2, 3, ()), (0, 2, 3, (0, 1)), (2, 0, 1, (1,)),
                        (2, 3, 0, (-1, 0)), (2, 3, 2, (2, -2, 1000000, -1000000))]:
        x = torch.ones((n, p), dtype=torch.float64)
        y = torch.ones((n, q), dtype=x.dtype)
        expected = torch.zeros((len(ds), p, q), dtype=x.dtype)
        yield f'limits {n,p,q,ds}', x, y, ds, expected, torch.ones_like(expected), torch.zeros_like(x)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def layout(t):
    storage = t.untyped_storage()
    return (t.shape, t.stride(), t.storage_offset(), t.dtype, t.device, t.data_ptr(),
            storage.nbytes(), storage.data_ptr())


def invoke(fn, args, expected, tag):
    # Empty tensors can all report data_ptr() == 0. Keep the actual storage
    # alive and also snapshot its size, which can change in place.
    copies = [(t, t.clone(), layout(t), t.untyped_storage()) for t in args if torch.is_tensor(t)]
    got = fn(*args)
    for t, original, before, storage in copies:
        require(t.untyped_storage() is storage and layout(t) == before,
                f'{tag}: modified input layout or storage')
        require(torch.equal(t, original), f'{tag}: modified an input')
    require(torch.is_tensor(got), f'{tag}: return one tensor')
    require((got.shape, got.dtype, got.device) == (expected.shape, expected.dtype, expected.device),
            f'{tag}: expected {tuple(expected.shape)}, CPU float64')
    require(torch.isfinite(got).all().item(), f'{tag}: nonfinite answer')
    return got


def check(module):
    for name, x, y, ds, expected, z, grad in cases():
        for method in ['correlate', 'alternative']:
            tag = f'{name} {method}'
            got = invoke(getattr(module, method), (x, y, ds), expected, tag)
            require(torch.equal(got, expected), f'{tag}: forward values')
        got = invoke(module.pullback, (y, ds, z), grad, name)
        require(torch.equal(got, grad), f'{name}: pullback values')
        require((x*got).sum() == (z*expected).sum(), f'{name}: pairing')
        # Additional probes compare to the tabulated forward values, not to the submitted forward.
        probe = torch.arange(z.numel(), dtype=z.dtype).reshape(z.shape) % 7 - 3
        if name == 'strided':
            probe = probe.transpose(1, 2).contiguous().transpose(1, 2)
        other = invoke(module.pullback, (y, ds, probe), grad, name)
        require((x*other).sum() == (probe*expected).sum(), f'{name}: second pairing')
        print('ok', name)


@contextmanager
def load_module(path):
    name = '_tensor_project_submission'
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError('expected a Python file')
    module = module_from_spec(spec)
    missing = object()
    original = sys.modules.get(name, missing)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        if original is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


def audit():
    for name, x, y, ds, expected, z, grad in cases():
        require(expected.shape == (len(ds), x.shape[1], y.shape[1]), name)
        require(z.shape == expected.shape and grad.shape == x.shape, name)
        require((x*grad).sum() == (z*expected).sum(), name)
        if name == 'strided':
            require(all(not t.is_contiguous() for t in (x, y, z)), name)
    print('fixture shapes and fixed pairings OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument('file', type=Path, nargs='?')
    arg.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    audit()
    if args.file:
        if not args.file.is_file() or args.file.suffix != '.py':
            parser.error('expected an existing Python file')
        with load_module(args.file) as module:
            check(module)
