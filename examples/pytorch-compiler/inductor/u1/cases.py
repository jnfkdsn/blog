"""U1 cases: each one isolates a single lowering or scheduler fusion decision.

Each entry in ``CASES`` is ``(fn, make_args, min_bytes_fn, compile_options)``.
``min_bytes_fn`` defines a task-level input/output byte count (read every input
once, write every output once). Effective bandwidth is ``min_bytes / time``;
actual DRAM traffic depends on the implementation and cache behavior.
"""
import torch
import torch.nn.functional as F

N = 1 << 24                  # 64 MiB per fp32 vector
ROWS, COLS = 1 << 14, 1024   # 64 MiB matrix for row reductions
SIDE = 4096                  # 64 MiB 2D image / square matrix


def _vec(k):
    return tuple(torch.randn(N, device="cuda") for _ in range(k))


def _mat(extra: int = 0):
    x = torch.randn(ROWS, COLS, device="cuda")
    return (x, *[torch.randn(COLS, device="cuda") for _ in range(extra)])


def _square():
    return (torch.randn(SIDE, SIDE, device="cuda"),)


# --- 1. producer/consumer chain (inlined during lowering) --------------------
def chain(x, y, z):
    return torch.relu(x + y) * z


# --- 2. intermediate also returned (realized, then vertically fused) ---------
def observable(x, y, z):
    a = torch.relu(x + y)
    return a, a * z


# --- 3. reused intermediate: inline (<=4 reads) vs realize (>4 reads) --------
def reuse3(x1, x2, x3):
    a = x1 + x2 + x3                 # 3 buffer reads <= realize_reads_threshold (4)
    return a.sin(), a.view(ROWS, -1).sum(1)

def reuse4(x1, x2, x3, x4):
    a = x1 + x2 + x3 + x4       # 4 buffer reads <= realize_reads_threshold (4)                
    return a.sin(), a.view(ROWS, -1).sum(1)

def reuse5(x1, x2, x3, x4, x5):
    a = x1 + x2 + x3 + x4 + x5       # 5 buffer reads > realize_reads_threshold (4)
    return a.sin(), a.view(ROWS, -1).sum(1)


# --- 4. reduction + pointwise chains: Softmax and RMSNorm --------------------
def softmax_manual(x):
    m = x.amax(-1, keepdim=True)
    e = torch.exp(x - m)
    return e / e.sum(-1, keepdim=True)


def softmax_aten(x):
    return torch.softmax(x, -1)


def rmsnorm_manual(x, w):
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return x * r * w


def rmsnorm_aten(x, w):
    return F.rms_norm(x, (x.shape[-1],), w, 1e-6)


# --- 5. sibling reductions over orthogonal axes ------------------------------
def col_and_row_sums(x):
    return x.sum(0), x.sum(1)


# --- 6. index mismatch: invertible transpose vs multi-offset stencil ---------
def transpose_consumer(x):
    a = x.exp()
    return a, a.t().contiguous() + 1.0


def stencil_observable(x):
    """Consumer reads two shifted offsets of producer output: cannot fuse."""
    a = x.exp()
    return a, a[:-1] + a[1:]


# --- 7. slowdown counterexample: over-inlining heavy curve into 3x3 filter ---
def tone_then_box3x3(img):
    """Per-pixel nonlinear curve (1 buffer read, 18 OpCounterCSE ops < 30) + 3x3 box filter."""
    a = img
    for _ in range(5):
        a = torch.tanh(a * 1.1 + 0.05)
    return (
        a[:-2, :-2] + a[:-2, 1:-1] + a[:-2, 2:]
        + a[1:-1, :-2] + a[1:-1, 1:-1] + a[1:-1, 2:]
        + a[2:, :-2] + a[2:, 1:-1] + a[2:, 2:]
    ) * (1.0 / 9.0)


# --- 8. extern library call boundary -----------------------------------------
def linear_relu(x, w, b):
    return torch.relu(x @ w + b)


CASES = {
    "chain": (chain, lambda: _vec(3), lambda a, o: 4 * N * 4, None),
    "observable": (observable, lambda: _vec(3), lambda a, o: 5 * N * 4, None),
    "reuse3": (reuse3, lambda: _vec(3), lambda a, o: 4 * N * 4 + ROWS * 4, None),
    "reuse4": (reuse4, lambda: _vec(4), lambda a, o: 5 * N * 4 + ROWS * 4, None),
    "reuse5": (reuse5, lambda: _vec(5), lambda a, o: 6 * N * 4 + ROWS * 4, None),
    "softmax_manual": (softmax_manual, _mat, lambda a, o: 2 * ROWS * COLS * 4, None),
    "softmax_aten": (softmax_aten, _mat, lambda a, o: 2 * ROWS * COLS * 4, None),
    "rmsnorm_manual": (rmsnorm_manual, lambda: _mat(1),
                       lambda a, o: (2 * ROWS * COLS + COLS) * 4, None),
    "rmsnorm_aten": (rmsnorm_aten, lambda: _mat(1),
                     lambda a, o: (2 * ROWS * COLS + COLS) * 4, None),
    "col_and_row_sums": (col_and_row_sums, _mat,
                         lambda a, o: (ROWS * COLS + ROWS + COLS) * 4, None),
    "transpose_consumer": (transpose_consumer, _square,
                           lambda a, o: 3 * SIDE * SIDE * 4, None),
    # Fusion here is unlocked by the loop-reordering round, not by index
    # inversion: disabling only loop_index_inversion_in_fusion still gives 1 kernel.
    "transpose_no_reorder": (
        transpose_consumer,
        _square,
        lambda a, o: 3 * SIDE * SIDE * 4,
        {"loop_ordering_after_fusion": False},
    ),
    "stencil_observable": (stencil_observable, lambda: _vec(1),
                           lambda a, o: (3 * N - 1) * 4, None),
    "tone_box3x3_default": (tone_then_box3x3, _square,
                            lambda a, o: (SIDE * SIDE + (SIDE - 2) ** 2) * 4, None),
    "tone_box3x3_realized": (
        tone_then_box3x3,
        _square,
        lambda a, o: (SIDE * SIDE + (SIDE - 2) ** 2) * 4,
        {"realize_opcount_threshold": 8},
    ),
    "linear_relu": (
        linear_relu,
        lambda: (torch.randn(SIDE, SIDE, device="cuda"),
                 torch.randn(SIDE, SIDE, device="cuda"),
                 torch.randn(SIDE, device="cuda")),
        None,
        None,
    ),
}
